from hashlib import sha256
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import PositiveFloat, PositiveInt

from trainkit.contract import Task, TaskConfig
from trainkit.records import Record
from trainkit.schema import Config


class ImageContent(Config):
    image: Path


type Content = str | ImageContent


def content_key(content: Content, root: Path) -> bytes:
    data = content.encode() if isinstance(content, str) else (root / content.image).read_bytes()
    return sha256(data).digest()


class EmbeddingRecord(Record):
    query: Content
    positive: Content
    negatives: tuple[Content, ...] = ()

    @property
    def documents(self) -> tuple[Content, ...]:
        return self.positive, *self.negatives

    def contents(self, root: Path) -> tuple[bytes, ...]:
        return content_key(self.query, root), content_key(self.positive, root)

    def shareable_contents(self, root: Path) -> tuple[bytes, ...]:
        return tuple(content_key(negative, root) for negative in self.negatives)


class EncoderConfig(Config):
    checkpoint: str = "intfloat/multilingual-e5-small"
    query_prompt: str | None = None
    document_prompt: str | None = None
    max_length: PositiveInt | None = None


class EmbeddingConfig(TaskConfig):
    record_type: ClassVar[type[Record]] = EmbeddingRecord
    name: Literal["embedding"] = "embedding"
    model: EncoderConfig = EncoderConfig()
    scale: PositiveFloat = 20.0
    symmetric: bool = False
    matryoshka_dimensions: tuple[PositiveInt, ...] = ()
    chunk_size: PositiveInt | None = None

    def build(self) -> Task[Any, Any, Any]:
        from tasks.embedding.task import EmbeddingTask

        return EmbeddingTask(self)
