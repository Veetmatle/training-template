from collections.abc import Sequence

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from tasks.detection.data import Batch
from tasks.detection.model import Detector, to_pixels
from trainkit.contract import Evaluator, Gather, Mistake

MATCH_OVERLAP = 0.5

type Objects = dict[str, list]


class DetectionEvaluator(Evaluator[nn.Module, Batch]):
    def __init__(self, classes: Sequence[str], score_threshold: float) -> None:
        self.classes = classes
        self.score_threshold = score_threshold
        self.rows: list[tuple[Objects, Objects]] = []

    def update(self, model: nn.Module, batch: Batch) -> None:
        scores, labels, boxes = Detector(model)(batch.images, batch.sizes)
        for index, size in enumerate(batch.sizes):
            found = {
                "scores": scores[index].tolist(),
                "labels": labels[index].tolist(),
                "boxes": boxes[index].tolist(),
            }
            truth = {
                "labels": batch.labels[index].tolist(),
                "boxes": to_pixels(batch.boxes[index], size).tolist(),
            }
            self.rows.append((found, truth))

    def compute(self, gather: Gather) -> dict[str, float]:
        found, truths = zip(*gather(self.rows), strict=True)
        precision = MeanAveragePrecision(
            backend="faster_coco_eval", class_metrics=True, sync_on_compute=False
        )
        precision.warn_on_many_detections = False
        precision.update(
            [as_tensors(objects) for objects in found],
            [as_tensors(objects) for objects in truths],
        )
        result = precision.compute()
        indices = result["classes"].reshape(-1).tolist()
        per_class = result["map_per_class"].reshape(-1).tolist()
        return {"map": float(result["map"]), "map_50": float(result["map_50"])} | {
            f"ap/{self.classes[index]}": value
            for index, value in zip(indices, per_class, strict=True)
            if value >= 0
        }

    def mistakes(self) -> list[Mistake]:
        return [self.mistake(as_tensors(found), as_tensors(truth)) for found, truth in self.rows]

    def mistake(self, found: dict[str, Tensor], truth: dict[str, Tensor]) -> Mistake:
        kept = found["scores"] >= self.score_threshold
        labels, boxes = found["labels"][kept], found["boxes"][kept]
        same_class = labels[:, None] == truth["labels"]
        matches = (box_iou(boxes, truth["boxes"]) >= MATCH_OVERLAP) & same_class
        rows, columns = linear_sum_assignment(matches.numpy(), maximize=True)
        hits = int(matches[rows, columns].sum())
        return Mistake(
            len(labels) + len(truth["labels"]) - 2 * hits,
            objects(truth["labels"], truth["boxes"], self.classes),
            objects(labels, boxes, self.classes),
        )


def objects(labels: Tensor, boxes: Tensor, classes: Sequence[str]) -> Objects:
    return {
        "boxes": [[round(value, 1) for value in box] for box in boxes.tolist()],
        "labels": [classes[index] for index in labels.tolist()],
    }


def as_tensors(objects: Objects) -> dict[str, Tensor]:
    tensors = {name: torch.tensor(values) for name, values in objects.items()}
    tensors["labels"] = tensors["labels"].long()
    tensors["boxes"] = tensors["boxes"].reshape(-1, 4)
    return tensors
