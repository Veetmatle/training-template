import json
import math
from itertools import chain
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules import Transformer
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch import nn
from transformers import (
    BertConfig,
    BertModel,
    CLIPConfig,
    CLIPImageProcessor,
    CLIPModel,
    CLIPProcessor,
    PreTrainedTokenizerFast,
)

from tasks.embedding import model as embedding_model
from tasks.embedding.config import EmbeddingConfig
from tasks.embedding.data import Batch, Side, load_input
from tasks.embedding.loss import contrastive_loss
from tasks.embedding.metrics import RetrievalEvaluator, ranking_scores
from tasks.embedding.model import embed
from trainkit.records import Split
from trainkit.runtime import to_device

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "query", "passage", ":", *map(str, range(20))]


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    words = models.WordLevel({word: index for index, word in enumerate(WORDS)}, unk_token="[UNK]")
    tokenizer = Tokenizer(words)
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", model_max_length=16
    )


def save_encoder(root: Path, kind: str) -> Path:
    layers: dict[str, Any] = {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 32,
    }
    backbone = root / "backbone"
    modules: list[nn.Module]
    if kind == "bert":
        BertModel(BertConfig(vocab_size=len(WORDS), **layers)).save_pretrained(backbone)
        tiny_tokenizer().save_pretrained(backbone)
        modules = [Transformer(str(backbone)), Pooling(16, "mean"), Normalize()]
    else:
        text = {**layers, "vocab_size": len(WORDS), "eos_token_id": 3}
        vision = {**layers, "image_size": 16, "patch_size": 8}
        config = CLIPConfig(text_config=text, vision_config=vision, projection_dim=16)
        CLIPModel(config).save_pretrained(backbone)
        size = {"height": 16, "width": 16}
        images = CLIPImageProcessor(size={"shortest_edge": 16}, crop_size=size)
        CLIPProcessor(images, tiny_tokenizer()).save_pretrained(backbone)
        modules = [Transformer(str(backbone)), Normalize()]
    SentenceTransformer(modules=modules, device="cpu").save_pretrained(str(root / "encoder"))
    return root / "encoder"


def build(root: Path, kind: str, **settings: object) -> tuple:
    torch.manual_seed(0)
    lines = []
    for index in range(8):
        positive: str | dict[str, str] = f"{index + 1} {index + 2} {index + 3}"
        if kind == "clip":
            Image.new("RGB", (20, 18), (index * 30, 100, 200)).save(root / f"{index}.png")
            positive = {"image": f"{index}.png"}
        record = {"id": str(index), "group": str(index), "query": str(index), "positive": positive}
        record["split"] = "train" if index < 4 else "val"
        record["negatives"] = [str(index + 9)] if kind == "bert" and index % 2 else []
        lines.append(json.dumps(record))
    (root / "records.jsonl").write_text("\n".join(lines))
    checkpoint = {"checkpoint": str(save_encoder(root, kind))}
    prompts = {"query_prompt": "query: ", "document_prompt": "passage: "}
    config = {"data": {"root": root}, "model": checkpoint | prompts} | settings
    task = EmbeddingConfig.model_validate(config).build()
    model = task.build_model()
    samples = task.samples(Split.TRAIN)
    return task, model, task.collate([samples[index] for index in range(len(samples))])


def gradients(task, model: nn.Module, batch: Batch) -> list[torch.Tensor | None]:
    model.zero_grad()
    torch.manual_seed(1)
    task.loss(model, batch).summed.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return [None if parameter.grad is None else parameter.grad.clone() for parameter in trainable]


def test_chunked_encoding_keeps_the_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, model, chunked = build(tmp_path, "bert", chunk_size=3)
    whole = task.config.model_copy(update={"chunk_size": None}).build()
    samples = whole.samples(Split.TRAIN)
    batch = whole.collate([samples[index] for index in range(len(samples))])

    model.eval()
    torch.testing.assert_close(
        gradients(task, model, chunked), gradients(whole, model, batch), rtol=1e-4, atol=1e-4
    )

    model.train()
    checkpointed = gradients(task, model, chunked)
    monkeypatch.setattr(
        embedding_model, "checkpointed", lambda function, *inputs: function(*inputs)
    )
    torch.testing.assert_close(checkpointed, gradients(task, model, chunked))


@pytest.mark.parametrize(("symmetric", "reverse"), [(False, 0.0), (True, math.log(2))])
def test_content_relevant_to_a_query_is_never_its_negative(symmetric: bool, reverse: float) -> None:
    queries = torch.tensor([[1.0, 0.0]] * 3)
    documents = torch.tensor([[1.0, 0.0]] * 4 + [[0.0, 1.0]])

    loss = contrastive_loss(
        queries,
        documents,
        [b"x", b"y", b"x"],
        [b"a", b"a", b"c", b"c", b"z"],
        scale=1.0,
        symmetric=symmetric,
        dimensions=(),
    )

    forward = 2 * math.log(1 + 1 / math.e) + math.log(3 + 1 / math.e)
    expected = (forward + reverse) / 2 if symmetric else forward
    assert loss.item() == pytest.approx(expected)


def test_queries_retrieve_from_the_unique_documents_of_the_split() -> None:
    def side(keys: tuple[bytes, ...], vectors: list[list[float]]) -> Side:
        return Side(({"sentence_embedding": torch.tensor(vectors)},), keys, ())

    x, y, a, b, c, d = [1.0, 0.0], [0.0, 1.0], [0.8, 0.6], [0.0, 1.0], [1.0, 0.0], [0.6, 0.8]
    batches = [
        Batch(side((b"x", b"y"), [x, y]), side((b"a", b"b", b"c"), [a, b, c]), ("1", "2")),
        Batch(side((b"x", b"z"), [x, x]), side((b"c", b"d"), [c, d]), ("1", "3")),
    ]
    evaluator = RetrievalEvaluator(dimensions=())
    for batch in batches:
        evaluator.update(cast(SentenceTransformer, nn.Identity()), batch)

    metrics = evaluator.compute(lambda items: items)

    assert metrics["ndcg@10"] == pytest.approx((1 + 1 + 0.5) / 3)
    assert metrics["recall@1"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert metrics["recall@10"] == 1
    assert metrics["mrr@10"] == pytest.approx((1 + 1 + 1 / 3) / 3)
    all_tied = ranking_scores(torch.ones(1, 2), torch.ones(20, 2), [{0}])
    assert not any(score.item() for score in all_tied.values())


@pytest.mark.parametrize("kind", ["bert", "clip"])
def test_export_embeds_like_training_and_every_trained_parameter_gets_gradients(
    tmp_path: Path, kind: str
) -> None:
    task, model, batch = build(tmp_path, kind, matryoshka_dimensions=[8], symmetric=True)
    moved = to_device(batch, torch.device("meta"))
    features = [chunk for side in (moved.queries, moved.documents) for chunk in side.chunks]
    values = chain.from_iterable(chunk.values() for chunk in features)
    assert {value.device.type for value in values if isinstance(value, torch.Tensor)} == {"meta"}
    trained = gradients(task, model.train(), batch)
    task.export(model.eval(), tmp_path / "export")
    reloaded = SentenceTransformer(str(tmp_path / "export"), device="cpu")
    records = task.records(Split.TRAIN)
    queries = [load_input(record.query, tmp_path) for record in records]
    positives = [record.positive for record in records]
    negatives = [content for record in records for content in record.negatives]
    documents = [load_input(content, tmp_path) for content in positives + negatives]

    with torch.inference_mode():
        expected = embed(model, batch.queries.chunks), embed(model, batch.documents.chunks)
    found = (
        reloaded.encode_query(queries, convert_to_tensor=True),
        reloaded.encode_document(documents, convert_to_tensor=True),
    )

    torch.testing.assert_close(found, expected)
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in trained)
