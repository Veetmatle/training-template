from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from tasks.ocr.lines.charset import Charset
from tasks.ocr.lines.synthetic import Synthesizer
from tasks.ocr.lines.transforms import LineTransform, aspect_for_width, round_up_width
from tasks.ocr.records import TranscribedRecord


@dataclass(frozen=True, slots=True)
class Line:
    image: Tensor
    text: str
    source: str
    group: str


@dataclass(frozen=True, slots=True)
class LineBatch:
    images: Tensor
    widths: Tensor
    targets: Tensor
    target_lengths: Tensor
    texts: tuple[str, ...]
    sources: tuple[str, ...]
    groups: tuple[str, ...]


@dataclass(frozen=True)
class LineDataset:
    records: Sequence[TranscribedRecord]
    root: Path
    transform: LineTransform
    synthesizer: Synthesizer | None = None
    synthetic_widths: Sequence[int] = ()

    def __len__(self) -> int:
        return len(self.records) + len(self.synthetic_widths)

    def __getitem__(self, index: int) -> Line:
        if self.synthesizer and index >= len(self.records):
            width = self.synthetic_widths[index - len(self.records)]
            image, text = self.synthesizer(aspect_for_width(width, self.transform.height))
            return Line(self.transform(image), text, "synthetic", "synthetic")
        record = self.records[index]
        image = self.transform(record.picture(self.root))
        return Line(image, record.text, record.source, record.group)


def pad_lines(images: Sequence[Tensor], padded_width: int) -> tuple[Tensor, Tensor]:
    widths = [round_up_width(image.shape[-1]) for image in images]
    channels, height, _ = images[0].shape
    batch = torch.zeros(len(images), channels, height, max(padded_width, *widths))
    for padded, image in zip(batch, images, strict=True):
        padded[..., : image.shape[-1]] = image
    return batch, torch.tensor(widths)


def collate_lines(lines: Sequence[Line], charset: Charset, padded_width: int) -> LineBatch:
    images, widths = pad_lines([line.image for line in lines], padded_width)
    targets = [charset.encode(line.text) for line in lines]
    return LineBatch(
        images=images,
        widths=widths,
        targets=torch.tensor([index for target in targets for index in target], dtype=torch.long),
        target_lengths=torch.tensor([len(target) for target in targets]),
        texts=tuple(line.text for line in lines),
        sources=tuple(line.source for line in lines),
        groups=tuple(line.group for line in lines),
    )
