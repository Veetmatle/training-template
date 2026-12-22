import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    LightOnOcrConfig,
    LightOnOcrForConditionalGeneration,
    LightOnOcrProcessor,
    PixtralImageProcessor,
    PixtralVisionConfig,
    PreTrainedTokenizerFast,
    Qwen3Config,
)

from tasks.ocr.pages.config import OcrPagesConfig
from tasks.ocr.pages.data import PageBatch
from tasks.ocr.pages.layout import join_in_reading_order
from tasks.ocr.pages.metrics import PageEvaluator
from tasks.ocr.pages.teds import teds
from tasks.ocr.pages.vlm import VlmBatch, VlmPagesTask
from tasks.ocr.records import TranscribedRecord
from trainkit.contract import Prediction
from trainkit.records import DataConfig, Split

ROOT = Path(__file__).parents[2]
PAGES = {"Łódź: 45 zł": (120, 80), "# Zażółć\n\n| gęślą | jaźń |": (60, 100)}
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message.role }}\n"
    "{% for content in message.content %}"
    "{% if content.type == 'image' %}<|image_pad|>{% else %}{{ content.text }}{% endif %}"
    "{% endfor %}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
)


def save_tiny_lighton(directory: Path) -> None:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({symbol: index for index, symbol in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        extra_special_tokens={
            "image_token": "<|image_pad|>",
            "image_break_token": "<|vision_pad|>",
            "image_end_token": "<|vision_end|>",
        },
    )
    images = PixtralImageProcessor(size={"longest_edge": 112}, patch_size=14)
    processor = LightOnOcrProcessor(images, tokenizer, chat_template=CHAT_TEMPLATE)
    processor.save_pretrained(directory)
    vision = PixtralVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=112,
        patch_size=14,
    )
    text = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=len(tokenizer),
    )
    config = LightOnOcrConfig(
        vision_config=vision, text_config=text, image_token_id=processor.image_token_id
    )
    LightOnOcrForConditionalGeneration(config).save_pretrained(directory)


def declare_as_published(directory: Path) -> None:
    changes = {
        "config.json": {
            "model_type": "mistral3",
            "architectures": ["LightOnOCRForConditionalGeneration"],
        },
        "processor_config.json": {"processor_class": "PixtralProcessor"},
    }
    for name, declared in changes.items():
        path = directory / name
        path.write_text(json.dumps(json.loads(path.read_bytes()) | declared), encoding="utf-8")


def page_task(root: Path, **settings: int) -> VlmPagesTask:
    records = []
    for number, (text, size) in enumerate(PAGES.items()):
        Image.new("RGB", size, "white").save(root / f"{number}.png")
        records.append(
            {"id": str(number), "group": str(number), "split": "train"}
            | {"image": f"{number}.png", "text": text}
        )
    (root / "records.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    model = {"name": "vlm", "checkpoint": str(root / "checkpoint")} | settings
    task = OcrPagesConfig.model_validate({"data": {"root": root}, "model": model}).build()
    assert isinstance(task, VlmPagesTask)
    return task


def batch_of(task: VlmPagesTask, *indices: int) -> VlmBatch:
    samples = task.samples(Split.TRAIN)
    return task.collate([samples[index] for index in indices])


def logits(model: nn.Module, batch: VlmBatch) -> Tensor:
    inputs = batch.images | batch.training
    del inputs["labels"]
    with torch.no_grad():
        return model(**inputs).logits


def test_only_the_transcription_and_the_end_token_are_learned(tmp_path: Path) -> None:
    torch.manual_seed(0)
    save_tiny_lighton(tmp_path / "checkpoint")
    task = page_task(tmp_path, max_target_tokens=24)
    short, long = PAGES
    tokenizer = task.processor.tokenizer

    batch = batch_of(task, 0, 1)

    training, prompt = batch.training, batch.prompt
    learned = [row[row != -100] for row in training["labels"]]
    assert tokenizer.decode(learned[0]) == short + tokenizer.eos_token
    assert learned[1].tolist() == tokenizer(long)["input_ids"][:24]
    for row, target in enumerate(learned):
        sequence = training["input_ids"][row][training["attention_mask"][row].bool()]
        question = prompt["input_ids"][row][prompt["attention_mask"][row].bool()]
        assert sequence.tolist() == question.tolist() + target.tolist()
        assert training["labels"][row, : len(question)].eq(-100).all()
        assert training["labels"][row, len(question) : len(sequence)].tolist() == target.tolist()
    [problem] = task.problems(Split.TRAIN)
    assert "1 transcriptions do not fit in 24 tokens" in problem

    model = task.build_model().eval()
    loss = task.loss(model, batch)
    shifted = training["labels"][:, 1:]
    scored = shifted != -100
    expected = cross_entropy(logits(model, batch)[:, :-1][scored], shifted[scored], reduction="sum")
    assert loss.count == sum(map(len, learned)) == scored.sum()
    torch.testing.assert_close(loss.summed, expected)


def test_only_adapters_train_and_the_merged_export_reads_the_same(tmp_path: Path) -> None:
    torch.manual_seed(0)
    save_tiny_lighton(tmp_path / "checkpoint")
    declare_as_published(tmp_path / "checkpoint")
    task = page_task(tmp_path, max_target_tokens=24)
    assert isinstance(task.processor, LightOnOcrProcessor)
    model = task.build_model().train()
    batch = batch_of(task, 0, 1)
    untrained = logits(model.eval(), batch)

    task.loss(model.train(), batch).summed.backward()

    trained = {name: value for name, value in model.named_parameters() if value.requires_grad}
    assert trained
    assert all("lora_" in name and "language_model" in name for name in trained)
    assert all(value.grad is not None for value in trained.values())
    assert all(value.grad.any() for name, value in trained.items() if "lora_B" in name)

    torch.optim.SGD(trained.values(), lr=1.0).step()
    model.eval()
    assert task.read(model, batch) == [
        task.read(model, batch_of(task, index))[0] for index in (0, 1)
    ]
    expected = logits(model, batch)
    assert not torch.allclose(expected, untrained, atol=1e-2)

    task.export(model, tmp_path / "export")
    exported = AutoModelForImageTextToText.from_pretrained(tmp_path / "export")

    assert isinstance(AutoProcessor.from_pretrained(tmp_path / "export"), LightOnOcrProcessor)
    torch.testing.assert_close(logits(exported, batch), expected, rtol=0, atol=1e-4)


def box(left: int, top: int, right: int, bottom: int) -> list[list[int]]:
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def scores(prediction: str, reference: str) -> dict[str, float]:
    evaluator: PageEvaluator[nn.Module, PageBatch] = PageEvaluator(lambda *_: [prediction])
    evaluator.update(nn.Identity(), PageBatch((reference,), ("scan",), ("invoice",)))
    return evaluator.compute(lambda items: items)


def test_reading_order_and_scores_that_tell_order_from_misreading() -> None:
    skewed_two_columns = [
        box(300, 16, 420, 46),
        box(10, 60, 200, 90),
        box(10, 10, 200, 40),
        box(220, 54, 400, 84),
    ]
    texts = ["prawo", "dół", "lewo", "obok"]
    assert join_in_reading_order(skewed_two_columns, texts) == "lewo prawo\ndół obok"

    markdown = "## Faktura\n\n| Łódź | **45,90** zł |\n|---|---:|\n| gęś | łoś |"
    plain = "Faktura Łódź 45,90 zł gęś łoś"

    assert scores(plain, markdown) == pytest.approx(
        {
            "cer": 0,
            "wer": 0,
            "exact_match": 1,
            "diacritic_error_rate": 0,
            "cer_low": 0,
            "cer_high": 0,
            "bag_of_words_f1": 1,
            "runaway_repetition": 0,
            "teds": 0,
        }
    )
    assert scores(markdown, plain)["invented_table_share"] == 1
    assert scores(plain, plain)["invented_table_share"] == 0
    reordered = scores("gęś łoś Faktura Łódź 45,90 zł", markdown)
    assert reordered["cer"] > 0.3
    assert reordered["bag_of_words_f1"] == 1
    assert scores(plain + " gęś łoś" * 20, markdown)["runaway_repetition"] == 1
    for prediction, reference in (
        ("120,00 zł", "- 120,00 zł"),
        ("48 600", "+ 48 600"),
        ("234", "2*3*4"),
    ):
        assert scores(prediction, reference)["exact_match"] == 0


def test_columns_are_read_one_after_the_other_and_table_rows_stay_whole() -> None:
    heading = box(10, 0, 610, 30)
    lines = [box(left, top, left + 280, top + 20) for top in (50, 80, 110) for left in (10, 330)]
    texts = ["Tytuł", "L1", "R1", "L2", "R2", "L3", "R3"]
    assert join_in_reading_order([heading, *lines], texts) == "Tytuł\nL1\nL2\nL3\nR1\nR2\nR3"

    cells = [
        box(left, top, left + width, top + 20)
        for top in (10, 40, 70)
        for left, width in ((10, 90), (500, 100))
    ]
    texts = ["Netto", "100 zł", "VAT", "23 zł", "Razem", "123 zł"]
    assert join_in_reading_order(cells, texts) == "Netto 100 zł\nVAT 23 zł\nRazem 123 zł"


def test_an_unlabelled_page_is_read_with_the_same_prompt(tmp_path: Path) -> None:
    torch.manual_seed(0)
    save_tiny_lighton(tmp_path / "checkpoint")
    task = page_task(tmp_path, max_target_tokens=24)
    model = task.build_model().eval()
    samples = task.unlabelled([tmp_path / "0.png"])

    batch = task.collate([samples[0]])

    labelled = batch_of(task, 0)
    assert batch.prompt["input_ids"].tolist() == labelled.prompt["input_ids"].tolist()
    assert task.predict(model, batch) == [Prediction({"text": task.read(model, labelled)[0]})]


def test_teds_counts_lost_rows_and_swapped_cells() -> None:
    reference = "| a | b |\n|---|---|\n| c | d |"
    html = "<table><tr><th>a</th><th>b</th></tr><tr><td><b>c</b></td><td>d</td></tr></table>"

    assert teds(html, reference) == 1
    assert teds("| a | b |\n|---|---|", reference) == pytest.approx(1 - 3 / 6)
    assert teds("| b | a |\n|---|---|\n| d | c |", reference) == pytest.approx(1 - 4 / 6)
    assert teds("a b c d", reference) == 0
    assert teds(reference, "a b c d") is None

    second = "| e | f |\n|---|---|\n| g | h |"
    second_html = "<table><tr><td>e</td><td>f</td></tr><tr><td>g</td><td>h</td></tr></table>"
    both = f"{reference}\n\n{second}"
    merged = f"{reference}\n| e | f |\n| g | h |"
    assert teds(f"{reference}\n\n{second_html}", both) == 1
    assert teds(merged, both) == teds(both, merged) == pytest.approx(0.25)
    assert teds(second, both) == teds(both, second) == 0.5


def test_cropped_lines_are_a_dataset_in_reading_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = Image.new("RGB", (600, 200), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=36)
    draw.text((40, 120), "PAID IN FULL TODAY", font=font, fill="black")
    draw.text((40, 40), "TOTAL", font=font, fill="black")
    (tmp_path / "scans" / "march").mkdir(parents=True)
    page.save(tmp_path / "scans" / "march" / "first.png")
    page.save(tmp_path / "scans" / "second.png")
    script = ROOT / "scripts" / "crop_lines.py"
    paths = [ROOT / "configs/ocr/pages_rapidocr.yaml", tmp_path / "scans", tmp_path / "lines"]
    options = ["--licence", "own", "--origin", "test"]
    monkeypatch.syspath_prepend(script.parent)
    monkeypatch.setattr(sys, "argv", [str(script), *map(str, paths), *options])

    runpy.run_path(str(script), run_name="__main__")

    data = DataConfig(root=tmp_path / "lines")
    records = sorted(data.read(TranscribedRecord), key=lambda record: record.id)
    assert data.card().licence == "own"
    assert [(record.group, record.id) for record in records] == [
        ("march", "march/first.png-0000.png"),
        ("march", "march/first.png-0001.png"),
        ("second.png", "second.png-0000.png"),
        ("second.png", "second.png-0001.png"),
    ]
    widths = [record.picture(data.root).width for record in records]
    assert widths[0] < widths[1]
    assert widths[2] < widths[3]
    assert all(record.text for record in records)
