from abc import abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path

from torch import nn

from tasks.ocr.pages.config import PageRecord
from tasks.ocr.pages.data import Page, PageBatch, canonical_transcription
from tasks.ocr.pages.metrics import PageEvaluator
from tasks.ocr.records import transcription_problems, unlabelled_records
from tasks.vision import RecordSamples
from trainkit.contract import Objective, Samples, Task
from trainkit.records import DataConfig, Split


class PagesTask[B: PageBatch, M: nn.Module](Task[Page, B, M]):
    objective = Objective("cer", maximize=False, memorized=0.1)

    def __init__(self, data: DataConfig) -> None:
        self.data = data

    def records(self, split: Split) -> list[PageRecord]:
        return [
            record.model_copy(update={"text": canonical_transcription(record.text)})
            for record in self.data.load(PageRecord, split)
        ]

    def page(self, record: PageRecord) -> Page:
        return Page(record.picture(self.data.root), record.text, record.source, record.group)

    def samples(self, split: Split) -> Samples[Page]:
        return RecordSamples(self.records(split), self.page)

    def lengths(self, split: Split) -> list[int]:
        return [len(record.text) for record in self.records(split)]

    @abstractmethod
    def read(self, model: M, batch: B) -> Sequence[str]: ...

    def evaluator(self) -> PageEvaluator[M, B]:
        return PageEvaluator(self.read)

    def unlabelled(self, images: Sequence[Path]) -> Samples[Page]:
        return RecordSamples(unlabelled_records(PageRecord, images), self.page)

    def predict(self, model: M, batch: B) -> list[dict[str, str]]:
        return [{"text": text} for text in self.read(model, batch)]

    def problems(self, split: Split) -> Iterator[str]:
        yield from transcription_problems(self.records(split), self.data.root, split)
