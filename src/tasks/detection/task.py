import os
from collections.abc import Iterator, Mapping, Sequence
from functools import partial
from itertools import chain
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import torch
from torch import Tensor
from transformers import PreTrainedModel

from tasks.detection.config import DetectionConfig, DetectionRecord
from tasks.detection.data import (
    Batch,
    Sample,
    batch_samples,
    build_transform,
    image_problems,
    load_sample,
)
from tasks.detection.metrics import DetectionEvaluator, objects
from tasks.detection.model import Detector, build_detector, match_detections
from tasks.vision import RecordSamples, class_indices, label_problems, unlabelled_records
from trainkit.contract import Loss, Objective, Prediction, Task
from trainkit.export import ONNX_FILE, export_onnx, write_metadata
from trainkit.records import Split


class DetectionTask(Task[Sample, Batch, PreTrainedModel]):
    objective: ClassVar[Objective] = Objective("map", maximize=True, memorized=0.5)

    def __init__(self, config: DetectionConfig) -> None:
        self.config = config

    def records(self, split: Split) -> list[DetectionRecord]:
        return self.config.data.load(DetectionRecord, split)

    def build_model(self) -> PreTrainedModel:
        return build_detector(self.config.model, self.config.classes)

    def samples(self, split: Split) -> RecordSamples[DetectionRecord, Sample]:
        return self.dataset(self.records(split), split)

    def unlabelled(self, images: Sequence[Path]) -> RecordSamples[DetectionRecord, Sample]:
        records = unlabelled_records(DetectionRecord, images, boxes=(), labels=())
        return self.dataset(records, Split.VAL)

    def dataset(
        self, records: Sequence[DetectionRecord], split: Split
    ) -> RecordSamples[DetectionRecord, Sample]:
        labels = chain.from_iterable(record.labels for record in records)
        load = partial(
            load_sample,
            root=self.config.data.root,
            class_index=class_indices(labels, self.config.classes, split),
            transform=build_transform(self.config, training=split is Split.TRAIN),
        )
        return RecordSamples(records, load)

    def collate(self, samples: Sequence[Sample]) -> Batch:
        return batch_samples(samples)

    def loss(self, model: PreTrainedModel, batch: Batch) -> Loss:
        targets = [
            {"class_labels": labels, "boxes": boxes}
            for labels, boxes in zip(batch.labels, batch.boxes, strict=True)
        ]
        outputs = model(pixel_values=batch.images, labels=targets)
        box_count = sum(len(labels) for labels in batch.labels)
        count = max(box_count, 1)
        total = outputs.loss * count
        if not box_count and model.config.num_denoising:
            skipped_without_boxes = model.model.denoising_class_embed.weight
            total = total + 0 * skipped_without_boxes.sum()
        return Loss(total, count, loss_parts(outputs.loss_dict, count))

    def evaluator(self) -> DetectionEvaluator:
        return DetectionEvaluator(self.config.classes, self.config.score_threshold)

    def predict(self, model: PreTrainedModel, batch: Batch) -> list[Prediction]:
        scores, labels, boxes = Detector(model)(batch.images, batch.sizes)
        kept = scores >= self.config.score_threshold
        confidences = (scores - self.config.score_threshold).abs().amin(dim=-1).tolist()
        return [
            Prediction(objects(labels[index][mask], boxes[index][mask], self.config.classes), sure)
            for index, (mask, sure) in enumerate(zip(kept, confidences, strict=True))
        ]

    def lr_scale(self, parameter: str) -> float:
        if parameter.startswith("model.backbone.") and self.config.model.pretrained:
            return self.config.backbone_lr_scale
        return 1.0

    def problems(self, split: Split) -> Iterator[str]:
        records = self.records(split)
        labels = chain.from_iterable(record.labels for record in records)
        yield from label_problems(labels, self.config.classes, split)
        yield from image_problems(records, self.config.data.root)

    def export(self, model: PreTrainedModel, directory: Path) -> None:
        height, width = self.config.image_size
        sizes = torch.tensor([[height, width]], dtype=torch.float32)
        with patch.dict(os.environ, TRANSFORMERS_DISABLE_TORCH_CHECK="1"):
            export_onnx(
                Detector(model),
                (torch.rand(1, 3, height, width), sizes),
                directory / ONNX_FILE,
                ["images", "sizes"],
                ["scores", "labels", "boxes"],
                [{}, {}],
                align=match_detections,
            )
        preprocessing = {
            "image_size": self.config.image_size,
            "keep_aspect_ratio": False,
            "interpolation": "bilinear",
            "value_range": [0.0, 1.0],
            "sizes": "height and width of each original image",
            "boxes": "x1, y1, x2, y2 in pixels of the original image",
        }
        write_metadata(directory, {"classes": self.config.classes, "preprocessing": preprocessing})


def loss_parts(losses: Mapping[str, Tensor], count: int) -> dict[str, Tensor]:
    parts: dict[str, Tensor] = {}
    for name, value in losses.items():
        kind = name.split("_")[1]
        summed = value.detach() * count
        parts[kind] = parts[kind] + summed if kind in parts else summed
    return parts
