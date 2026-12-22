from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torchvision.transforms import InterpolationMode, v2

from tasks.classification.config import ClassificationConfig, ClassificationRecord


@dataclass(frozen=True, slots=True)
class Sample:
    image: Tensor
    target: int
    group: str


@dataclass(frozen=True, slots=True)
class Batch:
    images: Tensor
    targets: Tensor
    groups: tuple[str, ...]


def random_crop(
    image: Tensor,
    size: tuple[int, int],
    min_scale: float,
    keep_shape: bool,
    interpolation: InterpolationMode,
) -> Tensor:
    aspect = image.shape[-1] / image.shape[-2] if keep_shape else 1.0
    crop = v2.RandomResizedCrop(
        size,
        scale=(min_scale, 1.0),
        ratio=(3 / 4 * aspect, 4 / 3 * aspect),
        interpolation=interpolation,
        antialias=True,
    )
    return crop(image)


def training_transform(
    config: ClassificationConfig, preprocessing: Mapping[str, Any]
) -> v2.Compose:
    _, height, width = preprocessing["input_size"]
    return v2.Compose(
        [
            v2.ToImage(),
            partial(
                random_crop,
                size=(height, width),
                min_scale=config.min_crop_scale,
                keep_shape=not config.published_crop,
                interpolation=InterpolationMode(preprocessing["interpolation"]),
            ),
            v2.RandomHorizontalFlip(p=0.5 if config.horizontal_flip else 0.0),
            v2.TrivialAugmentWide() if config.trivial_augment else v2.Identity(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(preprocessing["mean"], preprocessing["std"]),
        ]
    )


def load_sample(
    record: ClassificationRecord,
    root: Path,
    class_index: Mapping[str, int],
    transform: Callable[..., Tensor],
) -> Sample:
    return Sample(transform(record.picture(root)), class_index[record.label], record.group)


def batch_samples(samples: Sequence[Sample]) -> Batch:
    return Batch(
        torch.stack([sample.image for sample in samples]),
        torch.tensor([sample.target for sample in samples]),
        tuple(sample.group for sample in samples),
    )
