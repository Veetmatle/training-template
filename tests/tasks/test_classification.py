import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from tasks.classification.config import ClassificationConfig
from trainkit.records import Split


def write_dataset(root: Path, colours: list[str]) -> None:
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
