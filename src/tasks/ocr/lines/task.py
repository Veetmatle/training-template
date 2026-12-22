from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path

import torch
from torch.nn.functional import ctc_loss

from tasks.ocr.lines.charset import BLANK, Charset, ctc_frames_needed
from tasks.ocr.lines.config import OcrLinesConfig
from tasks.ocr.lines.data import Line, LineBatch, LineDataset, collate_lines
from tasks.ocr.lines.models.base import Recognizer
from tasks.ocr.lines.synthetic import Synthesizer
from tasks.ocr.lines.transforms import (
    MEAN,
    STD,
    WIDTH_STEP,
    LineTransform,
    resized_width,
    round_up_width,
)
from tasks.ocr.records import TranscribedRecord, image_size, transcription_problems
from tasks.ocr.text import CER_OBJECTIVE, Reading, ReadingEvaluator, normalize_text, score_text
from tasks.vision import unlabelled_records
from trainkit.contract import Loss, Prediction, Task
from trainkit.export import ONNX_FILE, export_onnx, write_metadata
from trainkit.records import Split
from trainkit.runtime import listed

EXAMPLE_WIDTH = 320


class OcrLinesTask(Task[Line, LineBatch, Recognizer]):
    objective = CER_OBJECTIVE

    def __init__(self, config: OcrLinesConfig) -> None:
        self.config = config
        self.charset = Charset(config.charset)

    def build_model(self) -> Recognizer:
        return self.config.model.build(self.charset, self.config.height)

    def records(self, split: Split) -> list[TranscribedRecord]:
        return [
            record.model_copy(update={"text": normalize_text(record.text)})
            for record in self.config.data.load(TranscribedRecord, split)
        ]

    def samples(self, split: Split) -> LineDataset:
        records = self.records(split)
        augment = self.config.augment if split is Split.TRAIN else 0.0
        transform = LineTransform(self.config.height, self.config.max_width, augment)
        dataset = LineDataset(records, self.config.data.root, transform)
        if split is not Split.TRAIN:
            return dataset
        if unknown := self.describe_unknown_characters(records):
            raise ValueError(
                f"training labels use characters outside the charset: {unknown}; "
                "add them to `charset` or fix the labels"
            )
        if narrow := self.describe_narrow_lines(zip(records, self.train_widths, strict=True)):
            raise ValueError(f"training data: {narrow}")
        synthetic = self.config.synthetic
        if synthetic is None:
            return dataset
        return replace(
            dataset,
            synthesizer=Synthesizer(synthetic.fonts, synthetic.corpus, self.charset),
            synthetic_widths=self.synthetic_widths(self.train_widths),
        )

    def synthetic_widths(self, real_widths: Sequence[int]) -> list[int]:
        if self.config.synthetic is None:
            return []
        share = self.config.synthetic.share
        count = round(len(real_widths) * share / (1 - share))
        ordered = sorted(real_widths)
        return [ordered[index * len(ordered) // count] for index in range(count)]

    def collate(self, samples: Sequence[Line]) -> LineBatch:
        return collate_lines(samples, self.charset, self.config.model.padded_width)

    def loss(self, model: Recognizer, batch: LineBatch) -> Loss:
        logits, lengths = model(batch.images, batch.widths)
        losses = ctc_loss(
            logits.float().log_softmax(dim=-1).transpose(0, 1),
            batch.targets,
            lengths,
            batch.target_lengths,
            blank=BLANK,
            reduction="none",
            zero_infinity=True,
        )
        fits = lengths >= lengths.new_tensor([ctc_frames_needed(text) for text in batch.texts])
        return Loss(
            (losses / batch.target_lengths.clamp(min=1))[fits].sum(),
            int(fits.sum()),
            {"narrow_per_line": (~fits).sum()},
        )

    def read(self, model: Recognizer, batch: LineBatch) -> list[str]:
        return self.charset.decode(*model(batch.images, batch.widths))

    def evaluator(self) -> ReadingEvaluator[Recognizer, LineBatch, Reading]:
        return ReadingEvaluator(self.read, score_text)

    def unlabelled(self, images: Sequence[Path]) -> LineDataset:
        transform = LineTransform(self.config.height, self.config.max_width, augment=0.0)
        records = unlabelled_records(TranscribedRecord, images, text="")
        return LineDataset(records, self.config.data.root, transform)

    def predict(self, model: Recognizer, batch: LineBatch) -> list[Prediction]:
        read = self.charset.read(*model(batch.images, batch.widths))
        return [Prediction({"text": text}, confidence) for text, confidence in read]

    def input_width(self, size: tuple[int, int]) -> int:
        width, height = size
        resized = resized_width(width, height, self.config.height, self.config.max_width)
        return round_up_width(resized)

    def input_widths(self, records: Sequence[TranscribedRecord]) -> list[int]:
        root = self.config.data.root
        return [self.input_width(image_size(root / record.image)) for record in records]

    @cached_property
    def train_widths(self) -> list[int]:
        return self.input_widths(self.records(Split.TRAIN))

    def lengths(self, split: Split) -> list[int]:
        if split is Split.TRAIN:
            return self.train_widths + self.synthetic_widths(self.train_widths)
        return self.input_widths(self.records(split))

    def describe_unknown_characters(self, records: Sequence[TranscribedRecord]) -> str:
        counts = Counter(
            character for record in records for character in self.charset.unknown(record.text)
        )
        return ", ".join(
            f"{character!r} (U+{ord(character):04X}) in {count} records"
            for character, count in counts.most_common()
        )

    def describe_narrow_lines(self, lines: Iterable[tuple[TranscribedRecord, int]]) -> str:
        stride = self.config.model.stride
        narrow = [
            repr(record.id)
            for record, width in lines
            if width // stride < ctc_frames_needed(record.text)
        ]
        if not narrow:
            return ""
        return (
            f"{len(narrow)} lines are too narrow for their text: {listed(narrow)}; CTC needs a "
            "frame per character and one between repeats: fix the crops or labels, or raise "
            "`max_width` if it shrinks them"
        )

    def problems(self, split: Split) -> Iterator[str]:
        records = self.records(split)
        if unknown := self.describe_unknown_characters(records):
            yield f"{split}: characters outside the charset: {unknown}"
        readable = yield from transcription_problems(records, self.config.data.root, split)
        sized = ((record, self.input_width(size)) for record, size in readable)
        if narrow := self.describe_narrow_lines(sized):
            yield f"{split}: {narrow}"

    def export(self, model: Recognizer, directory: Path) -> None:
        widths = torch.tensor([EXAMPLE_WIDTH, EXAMPLE_WIDTH // 2])
        images = torch.randn(len(widths), 3, self.config.height, EXAMPLE_WIDTH)
        export_onnx(
            model,
            (images, widths),
            directory / ONNX_FILE,
            input_names=("images", "widths"),
            output_names=("logits", "lengths"),
            dynamic_shapes=({0: "batch", 3: "width"}, {0: "batch"}),
        )
        description = {
            "charset": self.charset.characters,
            "blank": BLANK,
            "color": "RGB",
            "height": self.config.height,
            "max_width": self.config.max_width,
            "resize": "antialiased bilinear to `height`, same aspect ratio, up to `max_width`",
            "normalize": "(pixel / 255 - mean) / std",
            "mean": MEAN,
            "std": STD,
            "width_multiple": WIDTH_STEP,
            "min_padded_width": self.config.model.padded_width,
            "widths": "for each image, its resized width rounded up to `width_multiple`",
            "padding": "zeros on the right after normalizing, up to the largest of `widths` "
            "and `min_padded_width`",
            "decoding": "argmax over the first `lengths` steps of `logits`, merge repeats, "
            "drop `blank`, class i is charset[i - 1]",
        }
        write_metadata(directory, description)
