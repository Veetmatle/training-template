from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from sentence_transformers import SentenceTransformer
from torch import Tensor
from torch.nn.functional import normalize

from tasks.embedding.data import Batch
from tasks.embedding.model import embed
from trainkit.contract import Evaluator, Gather
from trainkit.statistics import ratio_interval

CUTOFF = 10
NDCG = f"ndcg@{CUTOFF}"
SCORED_AT_ONCE = 256

type Keys = tuple[bytes, ...]


@dataclass(frozen=True, slots=True)
class EncodedBatch:
    query_keys: Keys
    queries: Tensor
    document_keys: Keys
    documents: Tensor
    groups: tuple[str, ...]
    truncated: Keys

    @property
    def positive_keys(self) -> Keys:
        return self.document_keys[: len(self.query_keys)]


class RetrievalEvaluator(Evaluator[SentenceTransformer, Batch]):
    def __init__(self, dimensions: Sequence[int]) -> None:
        self.dimensions = dimensions
        self.rows: list[EncodedBatch] = []

    def update(self, model: SentenceTransformer, batch: Batch) -> None:
        queries = embed(model, batch.queries.chunks).float().cpu()
        documents = embed(model, batch.documents.chunks).float().cpu()
        self.rows.append(
            EncodedBatch(
                batch.queries.keys,
                queries,
                batch.documents.keys,
                documents,
                batch.groups,
                batch.queries.truncated + batch.documents.truncated,
            )
        )

    def compute(self, gather: Gather) -> dict[str, float]:
        queries: dict[bytes, Tensor] = {}
        groups: dict[bytes, str] = {}
        documents: dict[bytes, Tensor] = {}
        positives: defaultdict[bytes, set[bytes]] = defaultdict(set)
        cut_off: set[bytes] = set()
        for row in gather(self.rows):
            cut_off.update(row.truncated)
            documents.update(zip(row.document_keys, row.documents, strict=True))
            aligned = zip(row.query_keys, row.queries, row.positive_keys, row.groups, strict=True)
            for key, vector, positive, group in aligned:
                queries[key] = vector
                groups[key] = min(group, groups.get(key, group))
                positives[key].add(positive)
        numbers = {key: number for number, key in enumerate(documents)}
        wanted = [{numbers[positive] for positive in positives[key]} for key in queries]
        anchors, pool = torch.stack(list(queries.values())), torch.stack(list(documents.values()))
        scores = ranking_scores(anchors, pool, wanted)
        low, high = ratio_interval(
            scores[NDCG].tolist(), [1] * len(queries), [groups[key] for key in queries]
        )
        metrics = {name: values.mean().item() for name, values in scores.items()}
        for size in self.dimensions:
            truncated = ranking_scores(anchors[:, :size], pool[:, :size], wanted)
            metrics[f"{NDCG}_dim{size}"] = truncated[NDCG].mean().item()
        share = len(cut_off) / len(queries.keys() | documents.keys())
        return {**metrics, f"{NDCG}_low": low, f"{NDCG}_high": high, "truncated_inputs": share}


def ranking_scores(
    queries: Tensor, documents: Tensor, relevant: Sequence[set[int]]
) -> dict[str, Tensor]:
    if not (queries.isfinite().all() and documents.isfinite().all()):
        raise FloatingPointError(
            "the model returns non-finite embeddings: set runtime.precision=fp32"
        )
    queries, documents = normalize(queries, dim=1), normalize(documents, dim=1)
    scores = (row for chunk in queries.split(SCORED_AT_ONCE) for row in chunk @ documents.T)
    hits = torch.zeros(len(relevant), CUTOFF)
    for found, row, wanted in zip(hits, scores, relevant, strict=True):
        ranks = _ranks_losing_ties(row, sorted(wanted))
        found[ranks[ranks <= CUTOFF] - 1] = 1
    counts = torch.tensor([len(wanted) for wanted in relevant])
    ranks = torch.arange(1, CUTOFF + 1)
    discounts = 1 / torch.log2(ranks + 1)
    return {
        NDCG: hits @ discounts / discounts.cumsum(0)[counts.clamp(max=CUTOFF) - 1],
        "recall@1": hits[:, 0] / counts,
        f"recall@{CUTOFF}": hits.sum(dim=1) / counts,
        f"mrr@{CUTOFF}": (hits / ranks).amax(dim=1),
    }


def _ranks_losing_ties(scores: Tensor, relevant: list[int]) -> Tensor:
    found = scores[relevant].sort(descending=True).values
    others = scores.index_fill(0, torch.tensor(relevant), -torch.inf)
    return torch.arange(1, len(relevant) + 1) + (others >= found[:, None]).sum(dim=1)
