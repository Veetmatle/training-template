from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, cast

import numpy as np
from torch.utils.data import DataLoader, Dataset

from trainkit.config import LoopConfig, RunConfig
from trainkit.contract import Samples, Task
from trainkit.distributed import rank, world_size
from trainkit.records import Split
from trainkit.runtime import derive_seed, seed_host

DATA_STREAM = 1
BATCHES_PER_BUCKET_POOL = 50

type Key = tuple[int, int]


class _Seeded[S](Dataset[S]):
    def __init__(self, samples: Samples[S], seed: int) -> None:
        self.samples = samples
        self.seed = seed

    def __getitem__(self, index: Key) -> S:
        epoch, sample = index
        seed_host(derive_seed(self.seed, DATA_STREAM, epoch, sample))
        return self.samples[sample]


def training_loader(
    task: Task[Any, Any, Any], config: RunConfig[Any], start: int = 0
) -> tuple[int, Iterator[Any]]:
    samples = task.samples(Split.TRAIN)
    loop = config.loop
    if len(samples) < loop.batch_size:
        raise ValueError(
            f"the train split has {len(samples)} samples, fewer than loop.batch_size "
            f"{loop.batch_size}: add data or lower the batch size"
        )
    total = loop.total_steps(len(samples) // loop.batch_size)
    batches = _batch_keys(
        len(samples), loop.batch_size, config.seed, task.lengths(Split.TRAIN), range(start, total)
    )
    own = _own_micro_batches(batches, loop)
    loader = _loader(samples, task.collate, own, config, persistent=False)
    return total, iter(loader)


def evaluation_loader(
    task: Task[Any, Any, Any], split: Split, config: RunConfig[Any]
) -> DataLoader[Any]:
    samples = task.samples(split)
    lengths = task.lengths(split)
    order = range(len(samples))
    if lengths is not None:
        order = sorted(order, key=lengths.__getitem__)
    own = order[rank() :: world_size()]
    return ordered_loader(samples, task.collate, own, config, persistent=True)


def ordered_loader(
    samples: Samples[Any],
    collate: Callable[[Sequence[Any]], Any],
    order: Sequence[int],
    config: RunConfig[Any],
    persistent: bool = False,
) -> DataLoader[Any]:
    size = micro_batch_size(config.loop)
    batches = [[(0, index) for index in order[at : at + size]] for at in range(0, len(order), size)]
    return _loader(samples, collate, batches, config, persistent)


def batch_indices(loader: DataLoader[Any]) -> list[list[int]]:
    batches = cast(list[list[Key]], loader.batch_sampler)
    return [[index for _, index in batch] for batch in batches]


def _loader(
    samples: Samples[Any],
    collate: Callable[[Sequence[Any]], Any],
    batches: Iterable[list[Key]],
    config: RunConfig[Any],
    persistent: bool,
) -> DataLoader[Any]:
    workers = config.runtime.workers
    return DataLoader(
        _Seeded(samples, config.seed),
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=workers,
        persistent_workers=persistent and workers > 0,
    )


def micro_batch_size(loop: LoopConfig) -> int:
    parts = world_size() * loop.accumulate
    if loop.batch_size % parts:
        raise ValueError(
            f"loop.batch_size {loop.batch_size} is not divisible by {world_size()} processes "
            f"times {loop.accumulate} accumulation steps"
        )
    return loop.batch_size // parts


def _own_micro_batches(batches: Iterable[list[Key]], loop: LoopConfig) -> Iterator[list[Key]]:
    size = micro_batch_size(loop)
    first = rank() * loop.accumulate
    for batch in batches:
        for micro in range(first, first + loop.accumulate):
            yield batch[micro * size : (micro + 1) * size]


def _batch_keys(
    size: int, batch_size: int, seed: int, lengths: Sequence[int] | None, steps: range
) -> Iterator[list[Key]]:
    current = None
    for step in steps:
        epoch, position = divmod(step, size // batch_size)
        if epoch != current:
            batches = _epoch_batches(
                size, batch_size, lengths, np.random.default_rng([seed, epoch])
            )
            current = epoch
        yield [(epoch, int(index)) for index in batches[position]]


def _epoch_batches(
    size: int, batch_size: int, lengths: Sequence[int] | None, generator: np.random.Generator
) -> np.ndarray:
    order = generator.permutation(size)[: size // batch_size * batch_size]
    if lengths is None:
        return order.reshape(-1, batch_size)
    pool = batch_size * BATCHES_PER_BUCKET_POOL
    pools = [order[at : at + pool] for at in range(0, len(order), pool)]
    by_length = np.asarray(lengths)
    ordered = np.concatenate([part[np.argsort(by_length[part], kind="stable")] for part in pools])
    return generator.permutation(ordered.reshape(-1, batch_size))
