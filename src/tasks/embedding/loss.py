from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy, normalize, pad

from trainkit.distributed import gather, gather_with_gradient, rank, world_size


def contrastive_loss(
    queries: Tensor,
    documents: Tensor,
    query_keys: Sequence[bytes],
    document_keys: Sequence[bytes],
    *,
    scale: float,
    symmetric: bool,
    dimensions: Sequence[int],
) -> Tensor:
    count, width = len(query_keys), max(gather([len(document_keys)]))
    empty = width - len(document_keys)
    pool = gather_with_gradient(pad(documents, (0, 0, 0, empty)))
    pool_keys = gather([*document_keys, *[None] * empty])
    positives = [part * width + index for part in range(world_size()) for index in range(count)]
    relevant = _relevance(gather(list(query_keys)), pool_keys, positives, queries.device)
    first = rank() * count
    own = slice(first, first + count)
    padding = torch.tensor([key is None for key in pool_keys], device=queries.device)
    targets = torch.tensor(positives[own], device=queries.device)
    every_query = gather_with_gradient(queries) if symmetric else queries

    total = queries.new_zeros((), dtype=torch.float32)
    for size in (queries.shape[1], *dimensions):
        anchors = normalize(queries[:, :size].float(), dim=1)
        candidates = normalize(pool[:, :size].float(), dim=1)
        loss = _masked_cross_entropy(
            scale * anchors @ candidates.T, relevant[own] | padding, targets
        )
        if symmetric:
            others = normalize(every_query[:, :size].float(), dim=1)
            reverse = _masked_cross_entropy(
                scale * candidates[targets] @ others.T,
                relevant[:, targets].T,
                torch.arange(first, first + count, device=queries.device),
            )
            loss = (loss + reverse) / 2
        total = total + loss
    return total


def _relevance(
    query_keys: Sequence[bytes],
    document_keys: Sequence[bytes | None],
    positives: Sequence[int],
    device: torch.device,
) -> Tensor:
    numbers = {
        key: number for number, key in enumerate(dict.fromkeys([*query_keys, *document_keys]))
    }
    queries = torch.tensor([numbers[key] for key in query_keys], device=device)
    documents = torch.tensor([numbers[key] for key in document_keys], device=device)
    known = torch.zeros(len(numbers), len(numbers), dtype=torch.bool, device=device)
    known[queries, documents[list(positives)]] = True
    return known[queries[:, None], documents]


def _masked_cross_entropy(logits: Tensor, excluded: Tensor, targets: Tensor) -> Tensor:
    excluded = excluded.scatter(1, targets[:, None], False)
    return cross_entropy(logits.masked_fill(excluded, -torch.inf), targets, reduction="sum")
