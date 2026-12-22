from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class Recognizer(nn.Module, ABC):
    @abstractmethod
    def logits(self, images: Tensor, widths: Tensor) -> Tensor: ...

    def forward(self, images: Tensor, widths: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.logits(images, widths)
        stride = images.shape[-1] // logits.shape[1]
        return logits, (widths + stride - 1) // stride


def content_columns(widths: Tensor, columns: int, image_width: int) -> Tensor:
    stride = image_width // columns
    return torch.arange(columns, device=widths.device) * stride < widths[:, None]


def mask_padding(features: Tensor, widths: Tensor, image_width: int) -> Tensor:
    columns = content_columns(widths, features.shape[-1], image_width)
    return features * columns[:, None, None]
