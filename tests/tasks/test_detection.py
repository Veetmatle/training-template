import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw
from torch import Tensor, nn
from transformers import AutoConfig, AutoModelForObjectDetection, PreTrainedConfig

from tasks.detection.config import DetectionConfig, DetectionRecord, DetectorConfig
from tasks.detection.data import Batch, build_transform, load_sample
from tasks.detection.metrics import DetectionEvaluator
from tasks.detection.model import build_detector, to_pixels
from trainkit.records import Split

IMPORT_COCO = Path(__file__).parents[2] / "scripts" / "import_coco.py"
ANCHORS_AT_64_PIXELS = 8 * 8 + 4 * 4 + 2 * 2
TINY = {
    "d_model": 32,
    "encoder_hidden_dim": 32,
    "encoder_in_channels": [32, 64, 128],
    "encoder_ffn_dim": 64,
    "encoder_attention_heads": 4,
    "decoder_in_channels": [32, 32, 32],
    "decoder_ffn_dim": 64,
    "decoder_attention_heads": 4,
    "decoder_layers": 2,
    "num_queries": ANCHORS_AT_64_PIXELS,
    "num_denoising": 10,
}
D_FINE = AutoConfig.for_model(
    "d_fine",
    backbone_config={
        "model_type": "hgnet_v2",
        "stem_channels": [3, 8, 8],
        "stage_in_channels": [8, 16, 32, 64],
        "stage_mid_channels": [8, 8, 16, 32],
        "stage_out_channels": [16, 32, 64, 128],
        "stage_num_blocks": [1, 1, 1, 1],
        "stage_numb_of_layers": [1, 1, 1, 1],
        "embedding_size": 8,
        "hidden_sizes": [16, 32, 64, 128],
        "depths": [1, 1, 1, 1],
        "out_features": ["stage2", "stage3", "stage4"],
    },
    **TINY,
)
RT_DETR = AutoConfig.for_model(
    "rt_detr_v2",
    backbone_config={
        "model_type": "rt_detr_resnet",
        "embedding_size": 16,
        "hidden_sizes": [16, 32, 64, 128],
        "depths": [1, 1, 1, 1],
        "layer_type": "basic",
        "out_features": ["stage2", "stage3", "stage4"],
    },
    **TINY,
)


def write_dataset(
    root: Path,
    boxes_per_image: list[list[tuple[int, int, int, int]]],
    size: tuple[int, int] = (120, 80),
) -> None:
    card = {"name": "squares", "licence": "CC0-1.0", "origin": "generated"}
    (root / "dataset.json").write_text(json.dumps(card))
    lines = []
    for index, boxes in enumerate(boxes_per_image):
        picture = Image.new("RGB", size, "black")
        for left, top, right, bottom in boxes:
            ImageDraw.Draw(picture).rectangle((left, top, right - 1, bottom - 1), fill="white")
        picture.save(root / f"{index}.png")
        record = {"id": str(index), "group": str(index), "split": "train", "image": f"{index}.png"}
        lines.append(json.dumps(record | {"boxes": boxes, "labels": ["square"] * len(boxes)}))
    (root / "records.jsonl").write_text("\n".join(lines))


@pytest.mark.parametrize("architecture", [D_FINE, RT_DETR], ids=["d_fine", "rt_detr_v2"])
def test_detector_trains_every_parameter_and_exports(
    tmp_path: Path, architecture: PreTrainedConfig
) -> None:
    architecture.save_pretrained(tmp_path / "architecture")
    write_dataset(tmp_path, [[(10, 10, 50, 50), (60, 20, 110, 70)], []])
    task = DetectionConfig.model_validate(
        {
            "data": {"root": tmp_path},
            "classes": ["square"],
            "model": {"checkpoint": str(tmp_path / "architecture"), "pretrained": False},
            "image_size": [64, 64],
        }
    ).build()
    torch.manual_seed(0)
    model = task.build_model()
    samples = task.samples(Split.TRAIN)

    for indices, boxes in (([0, 1], 2), ([1], 1)):
        model.zero_grad(set_to_none=True)
        loss = task.loss(model, task.collate([samples[index] for index in indices]))
        loss.summed.backward()

        assert torch.isfinite(loss.summed)
        assert loss.count == boxes
        assert not [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]

    task.export(model, tmp_path / "export")


def test_augmented_boxes_stay_on_their_objects(tmp_path: Path) -> None:
    write_dataset(tmp_path, [[(120, 80, 280, 240)]], size=(480, 320))
    config = DetectionConfig.model_validate(
        {
            "data": {"root": tmp_path},
            "classes": ["square"],
            "image_size": [64, 96],
            "horizontal_flip": True,
        }
    )
    record = config.data.read(DetectionRecord)[0]
    transform = build_transform(config, training=True)
    torch.manual_seed(0)

    for _ in range(40):
        sample = load_sample(record, tmp_path, {"square": 0}, transform)
        corners = to_pixels(sample.boxes, torch.tensor([64.0, 96.0])).round().int()
        ((left, top, right, bottom),) = corners.tolist()
        inside = sample.image[:, top + 2 : bottom - 2, left + 2 : right - 2]
        outside = sample.image.clone()
        outside[:, top:bottom, left:right] = 0

        assert inside.mean() > outside.mean() + 0.3


class Oracle(nn.Module):
    def __init__(self, batch: Batch) -> None:
        super().__init__()
        self.batch = batch

    def forward(self, pixel_values: Tensor) -> SimpleNamespace:
        logits = torch.full((len(pixel_values), 5, 2), -10.0)
        boxes = torch.zeros(len(pixel_values), 5, 4)
        for image, (labels, truth) in enumerate(
            zip(self.batch.labels, self.batch.boxes, strict=True)
        ):
            logits[image, torch.arange(len(labels)), labels] = 10.0
            boxes[image, : len(labels)] = truth
        return SimpleNamespace(logits=logits, pred_boxes=boxes)


def test_perfect_predictions_score_full_precision() -> None:
    batch = Batch(
        images=torch.zeros(2, 3, 64, 64),
        sizes=torch.tensor([[200.0, 100.0], [50.0, 300.0]]),
        boxes=(
            torch.tensor([[0.2, 0.3, 0.2, 0.4], [0.7, 0.6, 0.4, 0.2]]),
            torch.tensor([[0.5, 0.5, 0.3, 0.8]]),
        ),
        labels=(torch.tensor([0, 1]), torch.tensor([1])),
    )
    evaluator = DetectionEvaluator(("signature", "stamp"), score_threshold=0.5)

    evaluator.update(Oracle(batch), batch)

    perfect = {"map": 1.0, "map_50": 1.0, "ap/signature": 1.0, "ap/stamp": 1.0}
    assert evaluator.compute(list) == pytest.approx(perfect)
    assert [mistake.error for mistake in evaluator.mistakes()] == [0, 0]


def test_predictions_for_new_images_are_record_fields(tmp_path: Path) -> None:
    Image.new("RGB", (200, 100)).save(tmp_path / "page.png")
    settings = {"data": {"root": "elsewhere"}, "classes": ["signature", "stamp"]}
    task = DetectionConfig.model_validate(settings).build()
    batch = task.collate([task.unlabelled([tmp_path / "page.png"])[0]])
    answers = Batch(
        batch.images,
        batch.sizes,
        boxes=(torch.tensor([[0.5, 0.5, 0.2, 0.4]]),),
        labels=(torch.tensor([1]),),
    )

    (predicted,) = task.predict(Oracle(answers), batch)

    assert predicted["labels"] == ["stamp"]
    assert predicted["boxes"] == [pytest.approx([80, 30, 120, 70])]


def test_coco_export_from_cvat_becomes_a_dataset(tmp_path: Path) -> None:
    config = {
        "name": "coco",
        "task": {"name": "detection", "data": {"root": str(tmp_path)}, "classes": ["stamp"]},
    }
    (tmp_path / "config.yaml").write_text(json.dumps(config))
    size = {"width": 200, "height": 100}
    box = {"image_id": 1, "category_id": 7, "iscrowd": 0}
    coco = {
        "categories": [{"id": 7, "name": "stamp", "supercategory": ""}],
        "images": [
            {"id": 1, "file_name": "scans/invoice/1.png", **size},
            {"id": 2, "file_name": "scans/2.png", **size},
        ],
        "annotations": [
            box | {"id": 1, "bbox": [180, 90, 25, 12], "attributes": {"rotation": 0.0}},
            box | {"id": 2, "bbox": [20, 30, 40, 10], "attributes": {"rotation": 90.0}},
            box | {"id": 3, "bbox": [0, 0, 200, 100], "iscrowd": 1},
        ],
    }
    (tmp_path / "instances.json").write_text(json.dumps(coco))

    command = [sys.executable, IMPORT_COCO, tmp_path / "config.yaml", tmp_path / "instances.json"]
    subprocess.run([*command, "--licence", "CC0-1.0", "--origin", "generated"], check=True)
    data = DetectionConfig.model_validate(config["task"]).data
    invoice, loose = data.read(DetectionRecord)

    assert (invoice.group, loose.group) == ("invoice", "2.png")
    assert invoice.labels == ("stamp", "stamp")
    assert invoice.boxes[0] == (180, 90, 200, 100)
    assert invoice.boxes[1] == pytest.approx((35, 15, 45, 55))
    assert loose.boxes == ()
    assert data.card().licence == "CC0-1.0"


@pytest.mark.parametrize("architecture", [D_FINE, RT_DETR], ids=["d_fine", "rt_detr_v2"])
def test_pretrained_detector_keeps_the_classes_it_knows(
    architecture: PreTrainedConfig, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    labelled = deepcopy(architecture)
    labelled.id2label = {0: "text", 1: "Table", 2: "stamp"}
    published = AutoModelForObjectDetection.from_config(labelled).eval()
    published.save_pretrained(tmp_path)
    config = DetectorConfig(checkpoint=str(tmp_path))
    detector = build_detector(config, ["table", "stamp", "text"]).eval()
    images = torch.rand(1, 3, 64, 64)

    with torch.no_grad():
        expected = published(pixel_values=images).logits
        actual = detector(pixel_values=images).logits

    torch.testing.assert_close(actual, expected[..., [1, 2, 0]])
