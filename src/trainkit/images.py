from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PIL.TiffImagePlugin import BITSPERSAMPLE, TiffImageFile

IMAGE_SUFFIXES = (".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp")


def open_image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode.startswith("I;16"):
            bits = source.tag_v2[BITSPERSAMPLE][0] if isinstance(source, TiffImageFile) else 16
            return eight_bit_gray(image, bits).convert("RGB")
    if image.mode in ("I", "F"):
        raise OSError(
            f"{path}: {image.mode!r} mode images have no fixed value range; "
            "save it as an 8-bit or 16-bit image"
        )
    if image.has_transparency_data:
        white = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(white, image.convert("RGBA")).convert("RGB")
    return image.convert("RGB")


def eight_bit_gray(image: Image.Image, bits: int) -> Image.Image:
    pixels = np.asarray(image)
    gray = (pixels >> (bits - 8)).astype(np.uint8)
    gray[pixels == image.info.get("transparency", -1)] = 255
    return Image.fromarray(gray)


def folder_images(folder: Path) -> list[Path]:
    images = sorted(
        path.relative_to(folder)
        for path in folder.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES
        and path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(folder).parts)
    )
    if not images:
        raise ValueError(f"no images ({', '.join(IMAGE_SUFFIXES)}) under {folder}")
    return images
