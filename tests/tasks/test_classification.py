import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from tasks.classification.config import ClassificationConfig
from trainkit.images import open_image
from trainkit.records import Split


def write_dataset(root: Path, colours: list[str]) -> None:
    card = {"name": "colours", "licence": "CC0-1.0", "origin": "generated"}
    (root / "dataset.json").write_text(json.dumps(card))
    lines = []
    for index, colour in enumerate(colours):
        Image.new("RGB", (48, 40), colour).save(root / f"{index}.png")
        record = {"id": str(index), "group": str(index), "split": "train", "label": colour}
        lines.append(json.dumps(record | {"image": f"{index}.png"}))
    (root / "records.jsonl").write_text("\n".join(lines))


def test_classifier_trains_every_parameter_and_exports(tmp_path: Path) -> None:
    write_dataset(tmp_path, ["red", "blue", "red", "blue"])
    settings = {
        "data": {"root": tmp_path},
        "classes": ["red", "blue"],
        "model": {"checkpoint": "test_resnet", "pretrained": False},
    }
    task = ClassificationConfig.model_validate(settings).build()
    torch.manual_seed(0)
    model = task.build_model()
    samples = task.samples(Split.TRAIN)

    loss = task.loss(model, task.collate([samples[index] for index in range(len(samples))]))
    loss.summed.backward()
    task.export(model, tmp_path / "export")

    assert torch.isfinite(loss.summed)
    assert loss.count == 4
    assert all(parameter.grad is not None for parameter in model.parameters())
    metadata = json.loads((tmp_path / "export" / "model.json").read_text())
    assert metadata["classes"] == ["red", "blue"]
    assert metadata["preprocessing"]["crop_mode"] == "squash"


def test_evaluation_sees_the_whole_page(tmp_path: Path) -> None:
    page = Image.new("RGB", (248, 351), "white")
    ImageDraw.Draw(page).rectangle((0, 0, 247, 52), fill="black")
    page.save(tmp_path / "page.png")
    settings = {
        "data": {"root": tmp_path},
        "classes": ["invoice", "letter"],
        "model": {"checkpoint": "test_resnet", "pretrained": False},
    }
    task = ClassificationConfig.model_validate(settings).build()

    image = task.unlabelled([tmp_path / "page.png"])[0].image

    assert image[:, 0].max() < 0 < image[:, -1].min()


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
