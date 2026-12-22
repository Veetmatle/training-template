from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import ClassVar

import timm
import torch
from timm.data import create_transform, resolve_data_config
from timm.models import get_pretrained_cfg
from torch import nn
from torch.nn.functional import cross_entropy

from tasks.classification.config import ClassificationConfig, ClassificationRecord
from tasks.classification.data import (
    Batch,
    Sample,
    batch_samples,
    load_sample,
    training_transform,
)
from tasks.classification.metrics import ClassificationEvaluator
from tasks.hub import split_revision
from tasks.vision import (
    RecordSamples,
    class_indices,
    decode_images,
    label_problems,
    unlabelled_records,
)
from trainkit.contract import Loss, Objective, Prediction, Task
from trainkit.export import ONNX_FILE, export_onnx, write_metadata
from trainkit.records import Split


class ClassificationTask(Task[Sample, Batch, nn.Module]):
    objective: ClassVar[Objective] = Objective("macro_f1", maximize=True, memorized=0.9)

    def __init__(self, config: ClassificationConfig) -> None:
        self.timm_name, revision = split_revision(config.model.checkpoint)
        pretrained = get_pretrained_cfg(self.timm_name)
        if pretrained is None:
            raise ValueError(
                f"timm has no model {self.timm_name!r}: pick one from timm.list_models()"
            )
        self.pinned = {"hf_hub_id": f"{pretrained.hf_hub_id}@{revision}"} if revision else None
        classifier = pretrained.classifier
        heads = classifier if isinstance(classifier, tuple) else (classifier,)
        self.head_prefixes = tuple(f"{head}." for head in heads)
        self.preprocessing = resolve_data_config(pretrained_cfg=pretrained.to_dict())
        if not config.published_crop:
            self.preprocessing |= {"crop_pct": 1.0, "crop_mode": "squash"}
        self.config = config

    def records(self, split: Split) -> list[ClassificationRecord]:
        return self.config.data.load(ClassificationRecord, split)

    def build_model(self) -> nn.Module:
        return timm.create_model(
            self.timm_name,
            pretrained=self.config.model.pretrained,
            num_classes=len(self.config.classes),
            pretrained_cfg_overlay=self.pinned,
        )

    def samples(self, split: Split) -> RecordSamples[ClassificationRecord, Sample]:
        return self.dataset(self.records(split), split)

    def unlabelled(self, images: Sequence[Path]) -> RecordSamples[ClassificationRecord, Sample]:
        placeholder = self.config.classes[0]
        records = unlabelled_records(ClassificationRecord, images, label=placeholder)
        return self.dataset(records, Split.VAL)

    def dataset(
        self, records: Sequence[ClassificationRecord], split: Split
    ) -> RecordSamples[ClassificationRecord, Sample]:
        labels = (record.label for record in records)
        indices = class_indices(labels, self.config.classes, split)
        transform = (
            training_transform(self.config, self.preprocessing)
            if split is Split.TRAIN
            else create_transform(**self.preprocessing, is_training=False)
        )
        load = partial(
            load_sample,
            root=self.config.data.root,
            class_index=indices,
            transform=transform,
        )
        return RecordSamples(records, load)

    def collate(self, samples: Sequence[Sample]) -> Batch:
        return batch_samples(samples)

    def loss(self, model: nn.Module, batch: Batch) -> Loss:
        smoothing = self.config.label_smoothing
        total = cross_entropy(
            model(batch.images).float(),
            batch.targets,
            label_smoothing=smoothing,
            reduction="sum",
        )
        floor = target_entropy(len(self.config.classes), smoothing)
        return Loss(total - floor * len(batch.targets), len(batch.targets))

    def evaluator(self) -> ClassificationEvaluator:
        return ClassificationEvaluator(self.config.classes)

    def predict(self, model: nn.Module, batch: Batch) -> list[Prediction]:
        confidences, indices = model(batch.images).float().softmax(dim=-1).max(dim=-1)
        return [
            Prediction({"label": self.config.classes[index]}, confidence)
            for index, confidence in zip(indices.tolist(), confidences.tolist(), strict=True)
        ]

    def lr_scale(self, parameter: str) -> float:
        if parameter.startswith(self.head_prefixes) or not self.config.model.pretrained:
            return 1.0
        return self.config.backbone_lr_scale

    def problems(self, split: Split) -> Iterator[str]:
        records = self.records(split)
        labels = (record.label for record in records)
        yield from label_problems(labels, self.config.classes, split)
        yield from decode_images(records, self.config.data.root)

    def export(self, model: nn.Module, directory: Path) -> None:
        channels, height, width = self.preprocessing["input_size"]
        export_onnx(
            model,
            (torch.randn(2, channels, height, width),),
            directory / ONNX_FILE,
            ["images"],
            ["logits"],
            [{0: "batch"}],
        )
        metadata = {"classes": self.config.classes, "preprocessing": self.preprocessing}
        write_metadata(directory, metadata)


def target_entropy(classes: int, smoothing: float) -> float:
    target = torch.full((classes,), smoothing / classes, dtype=torch.float64)
    target[0] += 1 - smoothing
    return float(torch.special.entr(target).sum())
