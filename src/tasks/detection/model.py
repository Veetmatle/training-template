import warnings
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torchvision.ops import box_convert
from transformers import AutoConfig, AutoModelForObjectDetection, PreTrainedModel

from tasks.detection.config import DetectorConfig
from tasks.hub import split_revision

ARCHITECTURES = ("d_fine", "rt_detr", "rt_detr_v2")
CLASS_LAYERS = ("class_embed", "enc_score_head")


def build_detector(config: DetectorConfig, classes: Sequence[str]) -> PreTrainedModel:
    name, revision = split_revision(config.checkpoint)
    architecture = AutoConfig.from_pretrained(
        name,
        revision=revision,
        id2label=dict(enumerate(classes)),
        label2id={name: index for index, name in enumerate(classes)},
        anchor_image_size=None,
    )
    if architecture.model_type not in ARCHITECTURES:
        raise ValueError(
            f"{config.checkpoint!r} is a {architecture.model_type!r} model; "
            f"detection supports only {', '.join(ARCHITECTURES)}"
        )
    if not config.pretrained:
        architecture.freeze_backbone_batch_norms = False
        return AutoModelForObjectDetection.from_config(architecture)
    model = AutoModelForObjectDetection.from_config(architecture, dtype=torch.float32)
    published = AutoModelForObjectDetection.from_pretrained(
        name, revision=revision, anchor_image_size=None, dtype=torch.float32
    )
    adopt_weights(model, published, classes)
    return model


@torch.no_grad()
def adopt_weights(
    model: PreTrainedModel, published: PreTrainedModel, classes: Sequence[str]
) -> None:
    published_classes = published.config.id2label or {}
    known = {str(name).casefold(): index for index, name in published_classes.items()}
    if unknown := [name for name in classes if name.casefold() not in known]:
        warnings.warn(
            f"{published.name_or_path} was not trained on {unknown}: it cannot detect them "
            "before fine-tuning",
            stacklevel=2,
        )
    weights = published.state_dict()
    for name, values in model.state_dict().items():
        if not any(layer in name for layer in CLASS_LAYERS):
            values.copy_(weights[name])
            continue
        for index, label in enumerate(classes):
            if label.casefold() in known:
                values[index] = weights[name][known[label.casefold()]]


def to_pixels(boxes: Tensor, sizes: Tensor) -> Tensor:
    height, width = sizes.unbind(-1)
    scale = torch.stack((width, height, width, height), dim=-1).unsqueeze(-2)
    return box_convert(boxes, "cxcywh", "xyxy").clamp(0, 1) * scale


def match_detections(expected: Sequence[Tensor], actual: Sequence[Tensor]) -> list[Tensor]:
    def rows(outputs: Sequence[Tensor]) -> Tensor:
        scores, labels, boxes = outputs
        return torch.cat((scores[..., None], labels[..., None].float(), boxes), dim=-1)

    nearest = torch.cdist(rows(expected), rows(actual)).argmin(dim=-1)
    images = torch.arange(len(nearest))[:, None]
    return [output[images, nearest] for output in actual]


class Detector(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: Tensor, sizes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        outputs = self.model(pixel_values=images)
        scores, labels = outputs.logits.float().sigmoid().max(dim=-1)
        return scores, labels, to_pixels(outputs.pred_boxes.float(), sizes)
