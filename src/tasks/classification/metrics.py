from collections.abc import Sequence

import numpy as np
from torch import nn

from tasks.classification.data import Batch
from trainkit.contract import Evaluator, Gather, Mistake
from trainkit.statistics import ratio_interval


class ClassificationEvaluator(Evaluator[nn.Module, Batch]):
    def __init__(self, classes: Sequence[str]) -> None:
        self.classes = classes
        self.rows: list[tuple[int, int, str, float]] = []

    def update(self, model: nn.Module, batch: Batch) -> None:
        probabilities = model(batch.images).float().softmax(dim=-1)
        predictions = probabilities.argmax(dim=-1).tolist()
        of_truth = probabilities.gather(1, batch.targets[:, None]).flatten().tolist()
        self.rows.extend(
            zip(predictions, batch.targets.tolist(), batch.groups, of_truth, strict=True)
        )

    def mistakes(self) -> list[Mistake]:
        return [
            Mistake(
                0.0 if predicted == target else 1 - of_truth,
                self.classes[target],
                self.classes[predicted],
            )
            for predicted, target, _, of_truth in self.rows
        ]

    def tallies(self) -> list[tuple[float, float]]:
        return [(predicted != target, 1.0) for predicted, target, *_ in self.rows]

    def compute(self, gather: Gather) -> dict[str, float]:
        predictions, targets, groups, _ = zip(*gather(self.rows), strict=True)
        predicted, actual = np.array(predictions), np.array(targets)
        correct = predicted == actual
        low, high = ratio_interval(correct.tolist(), [1] * len(groups), groups)
        return {
            "accuracy": float(correct.mean()),
            "accuracy_low": low,
            "accuracy_high": high,
            "macro_f1": macro_f1(predicted, actual),
        }


def macro_f1(predicted: np.ndarray, actual: np.ndarray) -> float:
    length = max(predicted.max(), actual.max()) + 1
    hits = np.bincount(actual[predicted == actual], minlength=length)
    totals = np.bincount(predicted, minlength=length) + np.bincount(actual, minlength=length)
    present = totals > 0
    return float((2 * hits[present] / totals[present]).mean())
