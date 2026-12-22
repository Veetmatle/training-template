import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from rapidfuzz.distance import Levenshtein
from torch import nn

from tasks.ocr import POLISH_DIACRITICS
from trainkit.contract import Evaluator, Gather, Mistake, Objective
from trainkit.statistics import ratio_interval

CER_OBJECTIVE = Objective("cer", maximize=False, memorized=0.1)


@dataclass(frozen=True, slots=True)
class TextErrors:
    character_edits: int
    characters: int
    word_edits: int
    words: int
    diacritic_errors: int
    diacritics: int
    exact: bool


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def compare_texts(prediction: str, reference: str) -> TextErrors:
    prediction, reference = normalize_text(prediction), normalize_text(reference)
    edits = Levenshtein.editops(reference, prediction)
    missed = {edit.src_pos for edit in edits if edit.tag != "insert"}
    diacritics = [
        position for position, character in enumerate(reference) if character in POLISH_DIACRITICS
    ]
    words = reference.split()
    return TextErrors(
        character_edits=len(edits),
        characters=len(reference),
        word_edits=Levenshtein.distance(words, prediction.split()),
        words=len(words),
        diacritic_errors=sum(position in missed for position in diacritics),
        diacritics=len(diacritics),
        exact=prediction == reference,
    )


def error_rates(errors: Sequence[TextErrors]) -> dict[str, float]:
    characters = sum(error.characters for error in errors)
    words = sum(error.words for error in errors)
    diacritics = sum(error.diacritics for error in errors)
    rates = {
        "cer": sum(error.character_edits for error in errors) / max(characters, 1),
        "wer": sum(error.word_edits for error in errors) / max(words, 1),
        "exact_match": sum(error.exact for error in errors) / len(errors),
    }
    if diacritics:
        rates["diacritic_error_rate"] = sum(error.diacritic_errors for error in errors) / diacritics
    return rates


@dataclass(frozen=True, slots=True)
class Reading:
    errors: TextErrors
    source: str
    group: str
    expected: str
    predicted: str


def score_text(predicted: str, expected: str, source: str, group: str) -> Reading:
    return Reading(compare_texts(predicted, expected), source, group, expected, predicted)


def reading_metrics(readings: Sequence[Reading]) -> dict[str, float]:
    metrics = error_rates([reading.errors for reading in readings])
    metrics["cer_low"], metrics["cer_high"] = ratio_interval(
        [reading.errors.character_edits for reading in readings],
        [reading.errors.characters for reading in readings],
        [reading.group for reading in readings],
    )
    sources = sorted({reading.source for reading in readings})
    if len(sources) > 1:
        for source in sources:
            errors = [reading.errors for reading in readings if reading.source == source]
            metrics[f"cer_{source}"] = error_rates(errors)["cer"]
    return metrics


class TextBatch(Protocol):
    @property
    def texts(self) -> tuple[str, ...]: ...

    @property
    def sources(self) -> tuple[str, ...]: ...

    @property
    def groups(self) -> tuple[str, ...]: ...


class ReadingEvaluator[M: nn.Module, B: TextBatch, R: Reading](Evaluator[M, B]):
    def __init__(
        self,
        read: Callable[[M, B], Sequence[str]],
        score: Callable[[str, str, str, str], R],
    ) -> None:
        self.read = read
        self.score = score
        self.readings: list[R] = []

    def update(self, model: M, batch: B) -> None:
        predictions = self.read(model, batch)
        self.readings += map(self.score, predictions, batch.texts, batch.sources, batch.groups)

    def compute(self, gather: Gather) -> dict[str, float]:
        return reading_metrics(gather(self.readings))

    def mistakes(self) -> list[Mistake]:
        return [
            Mistake(
                reading.errors.character_edits / max(reading.errors.characters, 1),
                reading.expected,
                reading.predicted,
            )
            for reading in self.readings
        ]

    def tallies(self) -> list[tuple[float, float]]:
        return [
            (reading.errors.character_edits, reading.errors.characters) for reading in self.readings
        ]
