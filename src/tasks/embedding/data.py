from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import batched, groupby
from pathlib import Path

from PIL import Image
from sentence_transformers import SentenceTransformer

from tasks.embedding.config import Content, EmbeddingRecord, ImageContent, content_key
from tasks.embedding.model import Features
from trainkit.images import open_image

type Input = str | Image.Image


@dataclass(frozen=True, slots=True)
class Item:
    input: Input
    key: bytes


@dataclass(frozen=True, slots=True)
class Sample:
    query: Item
    positive: Item
    negatives: tuple[Item, ...]
    group: str


@dataclass(frozen=True, slots=True)
class Side:
    chunks: tuple[Features, ...]
    keys: tuple[bytes, ...]
    truncated: tuple[bytes, ...]


@dataclass(frozen=True, slots=True)
class Batch:
    queries: Side
    documents: Side
    groups: tuple[str, ...]


def load_input(content: Content, root: Path) -> Input:
    if isinstance(content, str):
        return content
    return open_image(root / content.image)


def load_sample(record: EmbeddingRecord, root: Path) -> Sample:
    def load(content: Content) -> Item:
        return Item(load_input(content, root), content_key(content, root))

    positive, *negatives = map(load, record.documents)
    return Sample(load(record.query), positive, tuple(negatives), record.group)


def batch_samples(
    samples: Sequence[Sample], preprocessor: SentenceTransformer, chunk_size: int | None
) -> Batch:
    queries = [sample.query for sample in samples]
    documents = [sample.positive for sample in samples]
    documents += [negative for sample in samples for negative in sample.negatives]
    return Batch(
        _side(preprocessor, "query", queries, chunk_size),
        _side(preprocessor, "document", documents, chunk_size),
        tuple(sample.group for sample in samples),
    )


def _side(
    preprocessor: SentenceTransformer, role: str, items: list[Item], chunk_size: int | None
) -> Side:
    chunks: list[Features] = []
    truncated: list[bytes] = []
    for _, run in groupby(items, key=lambda item: isinstance(item.input, str)):
        for chunk in batched(run, chunk_size or len(items)):
            chunks.append(_features(preprocessor, role, [item.input for item in chunk]))
            truncated += _cut_off(chunk, chunks[-1], preprocessor.max_seq_length)
    return Side(tuple(chunks), tuple(item.key for item in items), tuple(truncated))


def _cut_off(items: Sequence[Item], features: Features, limit: int | None) -> list[bytes]:
    mask = features.get("attention_mask")
    if mask is None or not limit:
        return []
    lengths = mask.sum(dim=1).tolist()
    return [item.key for item, length in zip(items, lengths, strict=True) if length >= limit]


def _features(preprocessor: SentenceTransformer, role: str, inputs: list[Input]) -> Features:
    prompt = preprocessor.prompts[role] if isinstance(inputs[0], str) else ""
    return preprocessor.preprocess(inputs, prompt=prompt, task=role)


def probe_features(
    records: Sequence[EmbeddingRecord], preprocessor: SentenceTransformer, root: Path
) -> list[Features]:
    examples = {
        (role, type(content)): content
        for record in records
        for role, contents in (("query", (record.query,)), ("document", record.documents))
        for content in contents
    }
    return [
        _features(preprocessor, role, [load_input(content, root)])
        for (role, _), content in examples.items()
    ]


def record_problems(
    records: Sequence[EmbeddingRecord], preprocessor: SentenceTransformer, root: Path
) -> Iterator[str]:
    queries = [record.query for record in records]
    documents = [content for record in records for content in record.documents]
    yield from _image_problems([*queries, *documents], preprocessor, root)
    yield from _text_problems("query", queries, preprocessor)
    yield from _text_problems("document", documents, preprocessor)
    yield from _pair_problems(records)


def _image_problems(
    contents: Sequence[Content], preprocessor: SentenceTransformer, root: Path
) -> Iterator[str]:
    images = dict.fromkeys(item for item in contents if isinstance(item, ImageContent))
    if images and not preprocessor.supports("image"):
        yield f"{len(images)} images, but the model embeds only text: use a multimodal checkpoint"
    for content in images:
        try:
            load_input(content, root)
        except OSError as error:
            yield f"{content.image} is not a readable image: {error}"


def _text_problems(
    role: str, contents: Sequence[Content], preprocessor: SentenceTransformer
) -> Iterator[str]:
    texts = [content for content in contents if isinstance(content, str)]
    if empty := sum(not text.strip() for text in texts):
        yield f"{empty} {role} texts are empty"
    limit = preprocessor.max_seq_length
    if not texts or not limit or preprocessor.tokenizer is None:
        return
    prompted = [f"{preprocessor.prompts[role]}{text}" for text in texts]
    tokens = preprocessor.tokenizer(prompted, truncation=False, verbose=False)["input_ids"]
    if long := sum(len(ids) > limit for ids in tokens):
        yield (
            f"{long} of {len(texts)} {role} texts ({long / len(texts):.1%}) exceed {limit} "
            "tokens and are truncated: shorten them or raise model.max_length"
        )


def _pair_problems(records: Sequence[EmbeddingRecord]) -> Iterator[str]:
    positives: defaultdict[Content, set[Content]] = defaultdict(set)
    for record in records:
        positives[record.query].add(record.positive)
    if same := [record.id for record in records if record.query == record.positive]:
        yield f"{len(same)} records have a positive equal to the query, for example {same[0]!r}"
    if false := [
        record.id for record in records if positives[record.query] & set(record.negatives)
    ]:
        yield (
            f"{len(false)} records list a positive of their query among the negatives, "
            f"for example {false[0]!r}"
        )
