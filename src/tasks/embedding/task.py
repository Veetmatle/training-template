from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import ClassVar

from sentence_transformers import SentenceTransformer

from tasks.embedding.config import EmbeddingConfig, EmbeddingRecord
from tasks.embedding.data import (
    Batch,
    Sample,
    batch_samples,
    load_input,
    load_sample,
    probe_features,
    record_problems,
)
from tasks.embedding.loss import contrastive_loss
from tasks.embedding.metrics import NDCG, RetrievalEvaluator
from tasks.embedding.model import (
    embed,
    freeze_unreached,
    load_encoder,
    require_same_embeddings,
)
from tasks.vision import RecordSamples
from trainkit.contract import Loss, Objective, Task
from trainkit.records import Split

EXPORT_PROBES = 4


class EmbeddingTask(Task[Sample, Batch, SentenceTransformer]):
    objective: ClassVar[Objective] = Objective(NDCG, maximize=True, memorized=0.9)
    batch_coupled: ClassVar[bool] = True

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self.preprocessor = load_encoder(config.model).to("meta")
        size = self.preprocessor.get_embedding_dimension()
        if size and (large := [part for part in config.matryoshka_dimensions if part >= size]):
            raise ValueError(
                f"matryoshka_dimensions {large} are not below the embedding size {size}: "
                "list only shorter sizes, the full embedding is always trained"
            )

    def records(self, split: Split) -> list[EmbeddingRecord]:
        return self.config.data.load(EmbeddingRecord, split)

    def build_model(self) -> SentenceTransformer:
        model = load_encoder(self.config.model)
        records = self.config.data.read(EmbeddingRecord)
        trained = [item for item in records if self.config.data.split_of(item) is Split.TRAIN]
        probes = probe_features(trained or records, self.preprocessor, self.config.data.root)
        freeze_unreached(model, probes)
        return model

    def samples(self, split: Split) -> RecordSamples[EmbeddingRecord, Sample]:
        load = partial(load_sample, root=self.config.data.root)
        return RecordSamples(self.records(split), load)

    def collate(self, samples: Sequence[Sample]) -> Batch:
        return batch_samples(samples, self.preprocessor, self.config.chunk_size)

    def loss(self, model: SentenceTransformer, batch: Batch) -> Loss:
        chunked = self.config.chunk_size is not None
        total = contrastive_loss(
            embed(model, batch.queries.chunks, checkpoint=chunked),
            embed(model, batch.documents.chunks, checkpoint=chunked),
            batch.queries.keys,
            batch.documents.keys,
            scale=self.config.scale,
            symmetric=self.config.symmetric,
            dimensions=self.config.matryoshka_dimensions,
        )
        return Loss(total, len(batch.queries.keys))

    def evaluator(self) -> RetrievalEvaluator:
        return RetrievalEvaluator(self.config.matryoshka_dimensions)

    def problems(self, split: Split) -> Iterator[str]:
        records = self.records(split)
        configured = self.config.model.query_prompt, self.config.model.document_prompt
        saved = self.preprocessor.prompts["query"], self.preprocessor.prompts["document"]
        if split is Split.TRAIN and configured == (None, None) and saved == ("", ""):
            yield (
                "the model saves no prompts: set model.query_prompt and model.document_prompt "
                "as its card says (e5: 'query: ' and 'passage: '), or both to '' if it takes none"
            )
        yield from record_problems(records, self.preprocessor, self.config.data.root)

    def export(self, model: SentenceTransformer, directory: Path) -> None:
        model.save_pretrained(str(directory))
        records = self.config.data.read(EmbeddingRecord)[:EXPORT_PROBES]
        root = self.config.data.root
        require_same_embeddings(
            model,
            directory,
            [load_input(record.query, root) for record in records],
            [load_input(record.positive, root) for record in records],
        )
