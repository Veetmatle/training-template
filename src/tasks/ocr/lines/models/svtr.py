from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention
from torchvision.ops import StochasticDepth

from tasks.ocr.lines.models.base import Recognizer, content_columns, mask_padding


@dataclass(frozen=True, slots=True)
class SvtrShape:
    channels: tuple[int, int, int]
    heads: tuple[int, int, int]
    local_blocks: tuple[int, int, int]
    global_blocks: tuple[int, int, int]


SIZES = {
    "tiny": SvtrShape((64, 128, 256), (2, 4, 8), (3, 3, 0), (0, 3, 3)),
    "small": SvtrShape((96, 192, 384), (3, 6, 12), (3, 3, 0), (0, 3, 3)),
    "base": SvtrShape((128, 256, 384), (4, 8, 12), (6, 2, 0), (0, 4, 6)),
}
HEIGHT_STRIDES = (1, 2)


def patch(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.GELU(),
    )


def feed_forward(channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(channels, 4 * channels), nn.GELU(), nn.Linear(4 * channels, channels)
    )


def as_tokens(features: Tensor) -> Tensor:
    return features.flatten(2).transpose(1, 2)


def repeat_over_rows(columns: Tensor, rows: int) -> Tensor:
    return columns[:, None].expand(-1, rows, -1)


class SelfAttention(nn.Module):
    def __init__(self, channels: int, heads: int, qkv_bias: bool) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(channels, 3 * channels, bias=qkv_bias)
        self.projection = nn.Linear(channels, channels)

    def forward(self, tokens: Tensor, attendable: Tensor) -> Tensor:
        batch, length, channels = tokens.shape
        query, key, value = (
            self.qkv(tokens).reshape(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        )
        mixed = scaled_dot_product_attention(query, key, value, attn_mask=attendable[:, None, None])
        return self.projection(mixed.transpose(1, 2).reshape(batch, length, channels))


class LocalBlock(nn.Module):
    def __init__(self, channels: int, heads: int, drop_path: float) -> None:
        super().__init__()
        self.first = nn.Conv2d(channels, channels, 3, padding=1, groups=heads)
        self.second = nn.Conv2d(channels, channels, 3, padding=1, groups=heads)
        self.mixer_norm = nn.LayerNorm(channels, eps=1e-6)
        self.feed_forward = feed_forward(channels)
        self.output_norm = nn.LayerNorm(channels, eps=1e-6)
        self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, features: Tensor, content: Tensor) -> Tensor:
        mixed = self.second(self.first(features) * content)
        tokens = self.mixer_norm(as_tokens(features + self.drop_path(mixed)))
        tokens = self.output_norm(tokens + self.drop_path(self.feed_forward(tokens)))
        return tokens.transpose(1, 2).reshape_as(features) * content


class GlobalBlock(nn.Module):
    def __init__(self, channels: int, heads: int, drop_path: float) -> None:
        super().__init__()
        self.attention = SelfAttention(channels, heads, qkv_bias=True)
        self.mixer_norm = nn.LayerNorm(channels, eps=1e-6)
        self.feed_forward = feed_forward(channels)
        self.output_norm = nn.LayerNorm(channels, eps=1e-6)
        self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, tokens: Tensor, attendable: Tensor) -> Tensor:
        tokens = self.mixer_norm(tokens + self.drop_path(self.attention(tokens, attendable)))
        return self.output_norm(tokens + self.drop_path(self.feed_forward(tokens)))


class Stage(nn.Module):
    def __init__(
        self, channels: int, heads: int, local_rates: list[float], global_rates: list[float]
    ) -> None:
        super().__init__()
        self.local_blocks = nn.ModuleList(LocalBlock(channels, heads, rate) for rate in local_rates)
        self.global_blocks = nn.ModuleList(
            GlobalBlock(channels, heads, rate) for rate in global_rates
        )

    def forward(self, features: Tensor, columns: Tensor) -> Tensor:
        content = columns[:, None, None]
        for block in self.local_blocks:
            features = block(features, content)
        tokens = as_tokens(features)
        attendable = repeat_over_rows(columns, features.shape[2]).flatten(1)
        for block in self.global_blocks:
            tokens = block(tokens, attendable)
        return tokens.transpose(1, 2).reshape_as(features) * content


class Downsample(nn.Module):
    def __init__(self, inputs: int, outputs: int, height_stride: int) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(inputs, outputs, 3, stride=(height_stride, 1), padding=1)
        self.norm = nn.LayerNorm(outputs)

    def forward(self, features: Tensor, columns: Tensor) -> Tensor:
        features = self.convolution(features)
        tokens = self.norm(as_tokens(features))
        return tokens.transpose(1, 2).reshape_as(features) * columns[:, None, None]


class FeatureRearranging(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(channels)
        self.row_attention = SelfAttention(channels, channels // 32, qkv_bias=False)
        self.feed_forward_norm = nn.LayerNorm(channels)
        self.feed_forward = feed_forward(channels)
        self.key_value = nn.Linear(channels, 2 * channels)
        self.query = nn.Parameter(torch.zeros(channels))
        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, features: Tensor, columns: Tensor) -> Tensor:
        batch, _, height, _ = features.shape
        rows = features.permute(0, 2, 3, 1).flatten(0, 1)
        attendable = repeat_over_rows(columns, height).flatten(0, 1)
        rows = rows + self.row_attention(self.row_norm(rows), attendable)
        rows = rows + self.feed_forward(self.feed_forward_norm(rows))
        cells = rows.unflatten(0, (batch, height)).transpose(1, 2)
        key, value = self.key_value(cells).chunk(2, dim=-1)
        weights = (key @ self.query).softmax(dim=-1)
        return (weights[..., None] * value).sum(dim=2)


def initialise(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")


class Svtr(Recognizer):
    def __init__(self, classes: int, shape: SvtrShape, drop_path: float) -> None:
        super().__init__()
        first = shape.channels[0]
        self.patches = nn.Sequential(patch(3, first // 2), patch(first // 2, first))
        depth = sum(shape.local_blocks) + sum(shape.global_blocks)
        rates = iter(torch.linspace(0, drop_path, depth).tolist())
        self.stages = nn.ModuleList(
            Stage(
                channels,
                heads,
                [next(rates) for _ in range(local_count)],
                [next(rates) for _ in range(global_count)],
            )
            for channels, heads, local_count, global_count in zip(
                shape.channels, shape.heads, shape.local_blocks, shape.global_blocks, strict=True
            )
        )
        self.downsamples = nn.ModuleList(
            Downsample(inputs, outputs, height_stride)
            for inputs, outputs, height_stride in zip(
                shape.channels[:-1], shape.channels[1:], HEIGHT_STRIDES, strict=True
            )
        )
        self.rearranging = FeatureRearranging(shape.channels[-1])
        self.classifier = nn.Linear(shape.channels[-1], classes)
        self.apply(initialise)

    def logits(self, images: Tensor, widths: Tensor) -> Tensor:
        features = images
        for layer in self.patches:
            features = mask_padding(layer(features), widths, images.shape[-1])
        columns = content_columns(widths, features.shape[-1], images.shape[-1])
        for stage, downsample in zip(self.stages[:-1], self.downsamples, strict=True):
            features = downsample(stage(features, columns), columns)
        features = self.stages[-1](features, columns)
        return self.classifier(self.rearranging(features, columns))
