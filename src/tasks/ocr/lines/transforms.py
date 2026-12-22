import math
import random
from io import BytesIO

import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.transforms import v2

WIDTH_STEP = 8
MEAN = 0.5
STD = 0.5
CORNER_JITTER = 0.08
SMALLEST_SCALE = 0.6
JPEG_QUALITY = (40, 95)


def round_up_width(width: int) -> int:
    return math.ceil(width / WIDTH_STEP) * WIDTH_STEP


def resized_width(width: int, height: int, target_height: int, max_width: int) -> int:
    return max(WIDTH_STEP, min(math.ceil(width * target_height / height), max_width))


def aspect_for_width(width: int, target_height: int) -> float:
    return (width - WIDTH_STEP / 2) / target_height


class CornerJitter(nn.Module):
    def forward(self, pixels: Tensor) -> Tensor:
        height, width = pixels.shape[-2:]
        reach = max(1, round(height * CORNER_JITTER))
        margin = 2 * reach
        padded = v2.functional.pad(pixels, [margin] * 4, padding_mode="edge")
        right, bottom = margin + width - 1, margin + height - 1
        corners = [[margin, margin], [right, margin], [right, bottom], [margin, bottom]]
        moved = [
            [x + random.randint(-reach, reach), y + random.randint(-reach, reach)]
            for x, y in corners
        ]
        warped = v2.functional.perspective(padded, corners, moved)
        cropped = v2.functional.crop(warped, reach, reach, height + margin, width + margin)
        return v2.functional.resize(cropped, [height, width])


class LowResolution(nn.Module):
    def forward(self, pixels: Tensor) -> Tensor:
        size = list(pixels.shape[-2:])
        scale = random.uniform(SMALLEST_SCALE, 1)
        small = v2.functional.resize(pixels, [max(1, round(side * scale)) for side in size])
        return v2.functional.resize(small, size)


class JpegArtifacts(nn.Module):
    def forward(self, pixels: Tensor) -> Tensor:
        buffer = BytesIO()
        quality = random.randint(*JPEG_QUALITY)
        v2.functional.to_pil_image(pixels).save(buffer, "JPEG", quality=quality)
        with Image.open(buffer) as compressed:
            return v2.functional.to_image(compressed)


class LineTransform:
    def __init__(self, height: int, max_width: int, augment: float) -> None:
        self.height = height
        self.max_width = max_width
        self.distort = v2.RandomApply([CornerJitter()], augment)
        noise = [
            v2.ToDtype(torch.float32, scale=True),
            v2.GaussianNoise(sigma=0.04),
            v2.ToDtype(torch.uint8, scale=True),
        ]
        self.degrade = v2.Compose(
            [
                v2.RandomApply([v2.ColorJitter(brightness=0.4, contrast=0.4)], augment),
                v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.0))], augment),
                v2.RandomApply([LowResolution()], augment),
                v2.RandomApply(noise, augment),
                v2.RandomApply([JpegArtifacts()], augment),
            ]
        )

    def __call__(self, image: Image.Image) -> Tensor:
        pixels = self.distort(v2.functional.to_image(image))
        height, width = pixels.shape[-2:]
        target = resized_width(width, height, self.height, self.max_width)
        pixels = self.degrade(v2.functional.resize(pixels, [self.height, target]))
        return (v2.functional.to_dtype(pixels, torch.float32, scale=True) - MEAN) / STD
