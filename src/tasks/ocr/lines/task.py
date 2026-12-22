from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn.functional import ctc_loss

from tasks.ocr.lines.charset import BLANK, Charset, ctc_frames_needed
from tasks.ocr.lines.config import LineRecord, OcrLinesConfig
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
from tasks.ocr.records import image_size, transcription_problems, unlabelled_records
from tasks.ocr.text import Reading, ReadingEvaluator, normalize_text, score_text
from trainkit.contract import Loss, Objective, Task
from trainkit.export import ONNX_FILE, export_onnx, write_metadata
from trainkit.records import Split

EXAMPLE_WIDTH = 320


class OcrLinesTask(Task[Line, LineBatch, Recognizer]):
    objective = Objective("cer", maximize=False, memorized=0.1)

    def __init__(self, config: OcrLinesConfig) -> None:
        self.config = config
        self.charset = Charset(config.charset)

    def build_model(self) -> Recognizer:
        return self.config.model.build(self.charset, self.config.height)

    def records(self, split: Split) -> list[LineRecord]:
        return [
            record.model_copy(update={"text": normalize_text(record.text)})
            for record in self.config.data.load(LineRecord, split)
        ]

    def samples(self, split: Split) -> LineDataset:
        records = self.records(split)
        augment = self.config.augment if split is Split.TRAIN else 0.0
        transform = LineTransform(self.config.height, self.config.max_width, augment)
        dataset = LineDataset(records, self.config.data.root, transform)
        if split is not Split.TRAIN:
            return dataset
        if unknown := self.unknown_characters(records):
            raise ValueError(
                f"training labels use characters outside the charset: {unknown}; "
                "add them to `charset` or fix the labels"
            )
        synthetic = self.config.synthetic
        if synthetic is None:
            return dataset
        return replace(
            dataset,
            synthesizer=Synthesizer(synthetic.fonts, synthetic.corpus, self.charset),
            synthetic_widths=self.synthetic_widths(self.input_widths(records)),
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
        return Loss((losses / batch.target_lengths.clamp(min=1)).sum(), len(batch.texts))

    def read(self, model: Recognizer, batch: LineBatch) -> list[str]:
        return self.charset.decode(*model(batch.images, batch.widths))

    def evaluator(self) -> ReadingEvaluator[Recognizer, LineBatch, Reading]:
        return ReadingEvaluator(self.read, score_text)

    def unlabelled(self, images: Sequence[Path]) -> LineDataset:
        transform = LineTransform(self.config.height, self.config.max_width, augment=0.0)
        records = unlabelled_records(LineRecord, images)
        return LineDataset(records, self.config.data.root, transform)

    def predict(self, model: Recognizer, batch: LineBatch) -> list[dict[str, str]]:
        return [{"text": text} for text in self.read(model, batch)]

    def input_width(self, size: tuple[int, int]) -> int:
        width, height = size
        resized = resized_width(width, height, self.config.height, self.config.max_width)
        return round_up_width(resized)

    def input_widths(self, records: Sequence[LineRecord]) -> list[int]:
        root = self.config.data.root
        return [self.input_width(image_size(root / record.image)) for record in records]

    def lengths(self, split: Split) -> list[int]:
        widths = self.input_widths(self.records(split))
        if split is Split.TRAIN:
            widths += self.synthetic_widths(widths)
        return widths

    def unknown_characters(self, records: Sequence[LineRecord]) -> str:
        counts = Counter(
            character for record in records for character in self.charset.unknown(record.text)
        )
        return ", ".join(
            f"{character!r} (U+{ord(character):04X}) in {count} records"
            for character, count in counts.most_common()
        )

    def problems(self, split: Split) -> Iterator[str]:
        records = self.records(split)
        if unknown := self.unknown_characters(records):
            yield f"{split}: characters outside the charset: {unknown}"
        readable = yield from transcription_problems(records, self.config.data.root, split)
        narrow = [
            record.id
            for record, size in readable
            if self.input_width(size) // self.config.model.stride < ctc_frames_needed(record.text)
        ]
        if narrow:
            yield (
                f"{split}: {len(narrow)} lines are too narrow for their text, for example "
                f"{narrow[0]!r}; CTC needs a frame per character, so fix the crop or label, "
                "or raise `max_width`"
            )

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
