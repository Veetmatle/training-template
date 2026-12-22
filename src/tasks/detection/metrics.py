from collections.abc import Sequence

from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from tasks.detection.data import Batch
from tasks.detection.model import Detector, to_pixels
from trainkit.contract import Evaluator, Gather, Mistake
from trainkit.export import OnnxModel

MATCH_OVERLAP = 0.5

type Objects = dict[str, list]
type Tensors = dict[str, Tensor]


class DetectionEvaluator(Evaluator[nn.Module, Batch]):
    def __init__(self, classes: Sequence[str], score_threshold: float) -> None:
        self.classes = classes
        self.score_threshold = score_threshold
        self.rows: list[tuple[Tensors, Tensors]] = []

    def update(self, model: nn.Module, batch: Batch) -> None:
        detector = model if isinstance(model, OnnxModel) else Detector(model)
        scores, labels, boxes = (output.cpu() for output in detector(batch.images, batch.sizes))
        truths = zip(batch.labels, batch.boxes, batch.sizes, strict=True)
        for image, (classes, truth, size) in enumerate(truths):
            found = {"scores": scores[image], "labels": labels[image], "boxes": boxes[image]}
            expected = {"labels": classes, "boxes": to_pixels(truth, size)}
            self.rows.append((cpu_copy(found), cpu_copy(expected)))

    def compute(self, gather: Gather) -> dict[str, float]:
        found, truths = zip(*gather(self.rows), strict=True)
        precision = MeanAveragePrecision(
            backend="faster_coco_eval", class_metrics=True, sync_on_compute=False
        )
        precision.warn_on_many_detections = False
        precision.update(list(found), list(truths))
        result = precision.compute()
        indices = result["classes"].reshape(-1).tolist()
        per_class = result["map_per_class"].reshape(-1).tolist()
        return {"map": float(result["map"]), "map_50": float(result["map_50"])} | {
            f"ap/{self.classes[index]}": value
            for index, value in zip(indices, per_class, strict=True)
            if value >= 0
        }

    def mistakes(self) -> list[Mistake]:
        return [self.mistake(found, truth) for found, truth in self.rows]

    def mistake(self, found: Tensors, truth: Tensors) -> Mistake:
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


def cpu_copy(tensors: Tensors) -> Tensors:
    return {name: tensor.cpu().clone() for name, tensor in tensors.items()}
