from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torchvision import tv_tensors
from torchvision.ops import box_convert
from torchvision.transforms import v2

from tasks.detection.config import DetectionConfig, DetectionRecord

bounding_boxes: Callable[..., Tensor] = tv_tensors.BoundingBoxes


@dataclass(frozen=True, slots=True)
class Sample:
    image: Tensor
    size: Tensor
    boxes: Tensor
    labels: Tensor


@dataclass(frozen=True, slots=True)
class Batch:
    images: Tensor
    sizes: Tensor
    boxes: tuple[Tensor, ...]
    labels: tuple[Tensor, ...]


def shrink(image: Tensor, annotations: dict[str, Tensor], longest: int) -> Any:
    if max(image.shape[-2:]) <= longest:
        return image, annotations
    return v2.Resize(None, max_size=longest, antialias=True)(image, annotations)


def build_transform(config: DetectionConfig, training: bool) -> v2.Compose:
    augmentations = (
        [
            partial(shrink, longest=2 * max(config.image_size)),
            v2.RandomPhotometricDistort(),
            v2.RandomZoomOut(),
            v2.RandomIoUCrop(),
            v2.SanitizeBoundingBoxes(),
        ]
        if training and config.augment
        else []
    )
    return v2.Compose(
        [
            v2.ClampBoundingBoxes(),
            v2.SanitizeBoundingBoxes(),
            *augmentations,
            v2.RandomHorizontalFlip(p=0.5 if training and config.horizontal_flip else 0.0),
            v2.Resize(config.image_size, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


def load_sample(
    record: DetectionRecord,
    root: Path,
    class_index: Mapping[str, int],
    transform: v2.Transform,
) -> Sample:
    picture = record.picture(root)
    annotations = {
        "boxes": bounding_boxes(
            torch.tensor(record.boxes, dtype=torch.float32).reshape(-1, 4),
            format="XYXY",
            canvas_size=(picture.height, picture.width),
        ),
        "labels": torch.tensor([class_index[label] for label in record.labels], dtype=torch.long),
    }
    image, annotations = transform(v2.functional.to_image(picture), annotations)
    height, width = image.shape[-2:]
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return Sample(
        image,
        torch.tensor([picture.height, picture.width], dtype=torch.float32),
        box_convert(annotations["boxes"], "xyxy", "cxcywh") / scale,
        annotations["labels"],
    )


def batch_samples(samples: Sequence[Sample]) -> Batch:
    return Batch(
        torch.stack([sample.image for sample in samples]),
        torch.stack([sample.size for sample in samples]),
        tuple(sample.boxes for sample in samples),
        tuple(sample.labels for sample in samples),
    )


def image_problems(record: DetectionRecord, root: Path) -> Iterator[str]:
    try:
        width, height = record.picture(root).size
    except OSError as error:
        yield f"record {record.id!r} is not a readable image: {error}"
        return
    for left, top, right, bottom in record.boxes:
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            yield (
                f"record {record.id!r}: box {(left, top, right, bottom)} has no area or "
                f"leaves its {width}x{height} image"
            )
