from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trainkit.images import open_image


def test_images_keep_their_content_when_converted_to_rgb(tmp_path: Path) -> None:
    transparent = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    transparent.putpixel((1, 0), (0, 0, 0, 255))
    transparent.save(tmp_path / "transparent.png")
    Image.fromarray(np.array([[2000, 40000]], np.uint16)).save(tmp_path / "deep.png")
    Image.new("F", (2, 1), 0.5).save(tmp_path / "float.tif")

    assert np.asarray(open_image(tmp_path / "transparent.png"))[0, :, 0].tolist() == [255, 0]
    assert np.asarray(open_image(tmp_path / "deep.png"))[0, :, 0].tolist() == [7, 156]
    with pytest.raises(OSError, match="no fixed value range"):
        open_image(tmp_path / "float.tif")
