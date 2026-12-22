import json
import runpy
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import onnxruntime
import pytest
import torch
import yaml
from PIL import Image
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from transformers import (
    AutoModelForTextRecognition,
    PPOCRV5ServerRecImageProcessor,
    PPOCRV6SmallRecConfig,
    PreTrainedModel,
)

from tasks.ocr.lines.charset import Charset
from tasks.ocr.lines.config import OcrLinesConfig
from tasks.ocr.lines.data import LineBatch
from tasks.ocr.lines.models.base import Recognizer
from tasks.ocr.lines.models.ppocr import PpOcr
from tasks.ocr.lines.task import OcrLinesTask
from tasks.ocr.lines.transforms import WIDTH_STEP
from tasks.ocr.text import ReadingEvaluator, score_text
from trainkit.records import Split

ARCHITECTURES = ("crnn", "svtr", "ppocr")
QUANTIZE = Path(__file__).parents[2] / "scripts" / "quantize.py"
PRETRAINED_CHARACTERS = ["blank", *"abcdefghijklmnopqrstuvwxyzółż0123456789", " "]
LINES = {"Łódź": 80, "zażółć gęślą": 256, "kość 45,90 zł": 480}


def random_ppocr() -> PreTrainedModel:
    config = PPOCRV6SmallRecConfig(head_out_channels=len(PRETRAINED_CHARACTERS))
    return AutoModelForTextRecognition.from_config(config)


def line_task(
    architecture: str, root: Path, lines: Iterable[tuple[str, int]] = tuple(LINES.items())
) -> OcrLinesTask:
    noise = np.random.default_rng(0)
    records = []
    for number, (text, width) in enumerate(lines):
        pixels = noise.integers(0, 256, (48, width, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / f"{number}.png")
        records += [
            {"id": f"{split}{number}", "group": f"{split}{number}", "split": split}
            | {"image": f"{number}.png", "text": text}
            for split in (Split.TRAIN, Split.VAL)
        ]
    (root / "records.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    model: dict[str, object] = {"name": architecture}
    if architecture == "crnn":
        model |= {"channels": 8, "hidden": 16}
    if architecture == "ppocr":
        checkpoint = root / "checkpoint"
        random_ppocr().save_pretrained(checkpoint)
        processor = PPOCRV5ServerRecImageProcessor(character_list=PRETRAINED_CHARACTERS)
        processor.save_pretrained(checkpoint)
        model["checkpoint"] = str(checkpoint)
    return OcrLinesTask(OcrLinesConfig.model_validate({"data": {"root": root}, "model": model}))


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_recognizer_trains_every_parameter(architecture: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    task = line_task(architecture, tmp_path)
    model = task.build_model().train()
    train = task.samples(Split.TRAIN)
    batch = task.collate([train[index] for index in range(len(train))])

    loss = task.loss(model, batch)
    loss.summed.backward()
    _, frames = model(batch.images, batch.widths)

    assert frames.tolist() == (batch.widths // task.config.model.stride).tolist()
    assert loss.summed.isfinite()
    assert loss.summed > 0
    assert loss.count == len(LINES)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.isfinite().all(), name


@pytest.mark.parametrize(
    ("architecture", "too_narrow"), [("crnn", 16), ("svtr", 16), ("ppocr", 32)]
)
def test_a_line_too_narrow_for_its_text_stops_training_and_leaves_the_loss(
    architecture: str, too_narrow: int, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    lines = [("aaa", too_narrow + WIDTH_STEP), ("aaa", too_narrow)]
    task = line_task(architecture, tmp_path, lines)
    model = task.build_model().eval()

    with pytest.raises(ValueError, match="1 lines are too narrow for their text: 'train1'"):
        task.samples(Split.TRAIN)
    val = task.samples(Split.VAL)
    alone = task.loss(model, task.collate([val[0]]))
    mixed = task.loss(model, task.collate([val[0], val[1]]))
    only = task.loss(model, task.collate([val[1]]))
    only.summed.backward()

    assert (mixed.count, mixed.parts["narrow_per_line"]) == (1, 1)
    torch.testing.assert_close(mixed.summed, alone.summed)
    assert (only.count, only.summed) == (0, 0)
    assert clip_grad_norm_(model.parameters(), 1.0).isfinite()


@pytest.mark.parametrize("architecture", ("crnn", "svtr"))
def test_padding_does_not_change_what_a_line_reads(architecture: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    task = line_task(architecture, tmp_path)
    model = task.build_model().eval()
    val = task.samples(Split.VAL)
    alone, together = task.collate([val[0]]), task.collate([val[0], val[2]])

    with torch.no_grad():
        single, frames = model(alone.images, alone.widths)
        batched, _ = model(together.images, together.widths)

    torch.testing.assert_close(batched[0, : frames[0]], single[0, : frames[0]], rtol=0, atol=1e-4)


def test_transplanted_recognizer_keeps_predictions_of_shared_characters() -> None:
    torch.manual_seed(0)
    network = random_ppocr().eval()
    charset = Charset("żź bał€a1")
    images, widths = torch.randn(2, 3, 48, 320), torch.tensor([320, 320])
    shared = [character for character in charset.characters if character in PRETRAINED_CHARACTERS]
    new = [0, *charset.encode("".join(shared))]
    old = [0, *(PRETRAINED_CHARACTERS.index(character) for character in shared)]

    with torch.no_grad():
        original = network(pixel_values=images.flip(1)).last_hidden_state[..., old]
        model = PpOcr(network, PRETRAINED_CHARACTERS, charset, frozen_batch_norm=True).eval()
        logits, _ = model(images, widths)

    torch.testing.assert_close(
        logits[..., new].softmax(dim=-1), original / original.sum(dim=-1, keepdim=True)
    )


class Scripted(Recognizer):
    def __init__(self, output: Tensor) -> None:
        super().__init__()
        self.output = output

    def logits(self, images: Tensor, widths: Tensor) -> Tensor:
        return self.output


def test_metrics_of_a_polish_example() -> None:
    charset = Charset("acdegikolzóćęłśźż x")
    read = {"zazółć": "zażółć", "gęś łodź": "gęś i łódź", "ok": "ok"}
    paths = [
        [step for index in charset.encode(text) for step in (index, index, 0)] for text in read
    ]
    steps = max(map(len, paths))
    beyond = charset.encode("x")
    output = torch.stack(
        [
            torch.nn.functional.one_hot(
                torch.tensor(path + beyond * (steps - len(path))), charset.classes
            )
            for path in paths
        ]
    ).float()
    batch = LineBatch(
        images=torch.zeros(len(read), 3, 1, steps),
        widths=torch.tensor([len(path) for path in paths]),
        targets=torch.empty(0),
        target_lengths=torch.empty(0),
        texts=tuple(read.values()),
        sources=("scan", "photo", "scan"),
        groups=("a", "b", "c"),
    )
    evaluator = ReadingEvaluator(
        lambda model, batch: charset.decode(*model(batch.images, batch.widths)), score_text
    )

    evaluator.update(Scripted(output), batch)
    metrics = evaluator.compute(lambda items: items)

    assert metrics.pop("cer_low") <= metrics["cer"] <= metrics.pop("cer_high")
    assert metrics == pytest.approx(
        {
            "cer": 4 / 18,
            "wer": 3 / 5,
            "exact_match": 1 / 3,
            "diacritic_error_rate": 2 / 9,
            "cer_photo": 3 / 10,
            "cer_scan": 1 / 8,
        }
    )
    mistakes = evaluator.mistakes()
    assert [(mistake.predicted, mistake.expected) for mistake in mistakes] == list(read.items())
    assert [mistake.error > 0 for mistake in mistakes] == [True, True, False]


def test_confidence_is_per_character_and_ignores_padding() -> None:
    frames = torch.tensor([[0.1, 0.9, 0.0], [0.6, 0.2, 0.2], [0.1, 0.1, 0.8]]).repeat(2, 1, 1)
    (long, long_confidence), (short, short_confidence) = Charset("ab").read(
        frames.log(), torch.tensor([3, 2])
    )
    assert (long, short) == ("ab", "a")
    assert long_confidence == pytest.approx((0.9 * 0.6 * 0.8) ** 0.5)
    assert short_confidence == pytest.approx(0.9 * 0.6)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_exported_onnx_reads_like_pytorch(architecture: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    task = line_task(architecture, tmp_path)
    model = task.build_model().eval()
    val = task.samples(Split.VAL)
    batch = task.collate([val[index] for index in range(len(val))])

    task.export(model, tmp_path / "export")
    description = json.loads((tmp_path / "export" / "model.json").read_bytes())
    session = onnxruntime.InferenceSession(
        tmp_path / "export" / "model.onnx", providers=["CPUExecutionProvider"]
    )
    logits, lengths = session.run(
        None, {"images": batch.images.numpy(), "widths": batch.widths.numpy()}
    )
    with torch.no_grad():
        expected = task.charset.decode(*model(batch.images, batch.widths))

    unlabelled = task.unlabelled([tmp_path / "0.png"])
    first = task.read(model, task.collate([val[0]]))[0]
    [prediction] = task.predict(model, task.collate([unlabelled[0]]))
    assert prediction.fields == {"text": first}
    exported = Charset(description["charset"])
    assert exported.decode(torch.from_numpy(logits), torch.from_numpy(lengths)) == expected


def test_quantize_scores_each_version_against_the_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(0)
    task = line_task("crnn", tmp_path)
    model = task.build_model().eval()
    val = task.samples(Split.VAL)
    records = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    for index, record in enumerate(item for item in records if item["split"] == Split.VAL):
        record["text"] = task.predict(model, task.collate([val[index]]))[0].fields["text"]
    (tmp_path / "records.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    run = {"name": "lines", "task": task.config.model_dump(mode="json")}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
    monkeypatch.setattr("trainkit.evaluate.load_target", lambda *_: (task, model))
    monkeypatch.syspath_prepend(QUANTIZE.parent)
    monkeypatch.setattr(sys, "argv", [str(QUANTIZE), str(tmp_path), "runtime.workers=0"])

    runpy.run_path(str(QUANTIZE), run_name="__main__")

    header, *rows = [line.split() for line in capsys.readouterr().out.splitlines() if "  " in line]
    cer = {row[0]: float(row[header.index("cer")]) for row in rows}
    assert set(cer) == {"original", "fp16", "int8", "int4"}
    assert cer["original"] == 0 < cer["int4"]
