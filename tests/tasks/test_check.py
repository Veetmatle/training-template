import json
from pathlib import Path

import pytest
from PIL import Image

from tasks import AnyRunConfig
from trainkit.preflight import check
from trainkit.records import Split

UNTRAINED_RESNET = {"checkpoint": "test_resnet", "pretrained": False}


@pytest.mark.parametrize(
    ("name", "settings", "fields", "splits"),
    [
        ("ocr_lines", {}, {"text": "ab"}, tuple(Split)),
        ("ocr_pages", {"model": {"name": "rapidocr"}}, {"text": "ab"}, (Split.TRAIN,)),
        (
            "classification",
            {"classes": ["a"], "model": UNTRAINED_RESNET},
            {"label": "a"},
            tuple(Split),
        ),
        ("detection", {"classes": ["a"]}, {"boxes": [[0, 0, 8, 8]], "labels": ["a"]}, tuple(Split)),
    ],
)
def test_check_names_an_image_that_cannot_be_decoded(
    name: str,
    settings: dict[str, object],
    fields: dict[str, object],
    splits: tuple[Split, ...],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    records = []
    for split in splits:
        for number in range(2):
            identifier = f"{split}{number}"
            Image.effect_noise((64, 32), 64).save(tmp_path / f"{identifier}.png")
            record = {"id": identifier, "group": identifier, "split": split}
            records.append(record | {"image": f"{identifier}.png"} | fields)
    (tmp_path / "records.jsonl").write_text("\n".join(map(json.dumps, records)))
    card = {"name": "noise", "licence": "CC0-1.0", "origin": "generated"}
    (tmp_path / "dataset.json").write_text(json.dumps(card))
    task = {"name": name, "data": {"root": tmp_path}} | settings
    config = AnyRunConfig.model_validate({"name": "check", "task": task})
    data_only = name != "ocr_pages"

    assert check(config, data_only=data_only)
    broken = tmp_path / "train1.png"
    broken.write_bytes(broken.read_bytes()[: broken.stat().st_size // 2])
    assert not check(config, data_only=data_only)
    assert "record 'train1' is not a readable image" in capsys.readouterr().out
