from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import ClassVar

from PIL import Image
from torch import nn

from tasks.ocr.pages.data import Page, PageBatch
from tasks.ocr.pages.layout import Quad, join_in_reading_order
from tasks.ocr.pages.task import PagesTask
from trainkit.contract import Loss, Prediction, Samples
from trainkit.records import Split

CANNOT_TRAIN = (
    "task.model.name=pipeline and rapidocr only read with finished models: score them with "
    "`trainkit evaluate` or `trainkit compare`, train task.model.name=vlm, or train an "
    "ocr_lines recogniser and set task.model.recognizer of the pipeline to its run directory"
)
CANNOT_EXPORT = (
    "task.model.name=pipeline and rapidocr have nothing to export: they read with published "
    "models, and a trained line recogniser is exported from its own ocr_lines run"
)


@dataclass(frozen=True, slots=True)
class ImageBatch(PageBatch):
    images: tuple[Image.Image, ...]


@dataclass(frozen=True, slots=True)
class ReadLine:
    quad: Quad
    text: str
    confidence: float


class LineReader(nn.Module, ABC):
    @abstractmethod
    def read_lines(self, image: Image.Image) -> list[ReadLine]: ...

    def forward(self, images: Sequence[Image.Image]) -> list[Prediction]:
        return [read_page(self.read_lines(image)) for image in images]


def read_page(lines: Sequence[ReadLine]) -> Prediction:
    text = join_in_reading_order([line.quad for line in lines], [line.text for line in lines])
    return Prediction({"text": text}, fmean(line.confidence for line in lines) if lines else 0.0)


class EvaluateOnlyPagesTask[M: LineReader](PagesTask[ImageBatch, M]):
    trainable: ClassVar[bool] = False

    def samples(self, split: Split) -> Samples[Page]:
        if split is Split.TRAIN:
            raise ValueError(CANNOT_TRAIN)
        return super().samples(split)

    def collate(self, samples: Sequence[Page]) -> ImageBatch:
        return ImageBatch(
            texts=tuple(page.text for page in samples),
            sources=tuple(page.source for page in samples),
            groups=tuple(page.group for page in samples),
            images=tuple(page.image for page in samples),
        )

    def loss(self, model: M, batch: ImageBatch) -> Loss:
        raise ValueError(CANNOT_TRAIN)

    def read(self, model: M, batch: ImageBatch) -> list[str]:
        return [prediction.fields["text"] for prediction in self.predict(model, batch)]

    def predict(self, model: M, batch: ImageBatch) -> list[Prediction]:
        return model(batch.images)

    def export(self, model: M, directory: Path) -> None:
        raise ValueError(CANNOT_EXPORT)
