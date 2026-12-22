import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from torch import nn

from tasks.ocr.pages.data import PageBatch
from tasks.ocr.pages.markup import strip_markdown, tables
from tasks.ocr.pages.teds import teds
from tasks.ocr.text import Reading, ReadingEvaluator, compare_texts, normalize_text, reading_metrics
from trainkit.contract import Gather

PHRASE_REPEATED_FIVE_TIMES = re.compile(r"(.{1,200}?)\1{4,}")
RUNAWAY_CHARACTERS = 100


def has_runaway_repetition(text: str) -> bool:
    repeats = PHRASE_REPEATED_FIVE_TIMES.finditer(text)
    return any(len(repeat[0]) >= RUNAWAY_CHARACTERS for repeat in repeats)


@dataclass(frozen=True, slots=True)
class PageReading(Reading):
    predicted_words: int
    shared_words: int
    runaway: bool
    table_score: float | None
    predicted_table: bool


def score_page(predicted: str, expected: str, source: str, group: str) -> PageReading:
    found = normalize_text(strip_markdown(predicted))
    wanted = normalize_text(strip_markdown(expected))
    found_words, wanted_words = Counter(found.split()), Counter(wanted.split())
    return PageReading(
        errors=compare_texts(found, wanted),
        source=source,
        group=group,
        expected=expected,
        predicted=predicted,
        predicted_words=found_words.total(),
        shared_words=(found_words & wanted_words).total(),
        runaway=has_runaway_repetition(found) and not has_runaway_repetition(wanted),
        table_score=teds(predicted, expected),
        predicted_table=bool(tables(predicted)),
    )


class PageEvaluator[M: nn.Module, B: PageBatch](ReadingEvaluator[M, B, PageReading]):
    def __init__(self, read: Callable[[M, B], Sequence[str]]) -> None:
        super().__init__(read, score_page)

    def compute(self, gather: Gather) -> dict[str, float]:
        readings = gather(self.readings)
        words = sum(reading.errors.words + reading.predicted_words for reading in readings)
        shared = sum(reading.shared_words for reading in readings)
        metrics = {
            **reading_metrics(readings),
            "bag_of_words_f1": 2 * shared / max(words, 1),
            "runaway_repetition": sum(reading.runaway for reading in readings) / len(readings),
        }
        scored = [reading.table_score for reading in readings if reading.table_score is not None]
        if scored:
            metrics["teds"] = fmean(scored)
        tableless = [reading for reading in readings if reading.table_score is None]
        if tableless:
            invented = (reading.predicted_table for reading in tableless)
            metrics["invented_table_share"] = fmean(invented)
        return metrics
