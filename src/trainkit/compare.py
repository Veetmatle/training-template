import gc
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from trainkit.checkpoint import RUNS
from trainkit.config import RunConfig
from trainkit.distributed import rank
from trainkit.evaluate import Score, score_rows, score_target, write_report
from trainkit.records import Split
from trainkit.runtime import one_line, session

COMPARISON_FILE = "comparison.html"

type Loaded = Mapping[Path, tuple[RunConfig[Any], str]]


def compare_targets(
    targets: Sequence[Path], load: Callable[[Path], RunConfig[Any]], split: Split
) -> bool:
    loaded: dict[Path, tuple[RunConfig[Any], str]] = {}
    failures: dict[Path, str] = {}
    for target in targets:
        try:
            config = load(target)
            loaded[target] = config, config.task.data.digest(config.task.record_type, split)
        except Exception as error:
            failures[target] = f"{type(error).__name__}: {one_line(error)}"
    _require_comparable(loaded, split)
    results: dict[Path, Score] = {}
    main = True
    if loaded:
        runtime = next(iter(loaded.values()))[0].runtime
        with session(runtime.device, runtime.deterministic) as device:
            main = rank() == 0
            for target, (config, _) in loaded.items():
                try:
                    results[target] = score_target(config, target, split, device)
                except Exception as error:
                    failures[target] = f"{type(error).__name__}: {one_line(error)}"
                gc.collect()
                if device.type != "cpu":
                    torch.accelerator.empty_cache()
    if main:
        if results:
            print(*_aligned(score_rows(results)), sep="\n")
            if all(score.mistakes for score in results.values()):
                write_report(RUNS / COMPARISON_FILE, loaded[next(iter(results))][0], results)
        for target, reason in failures.items():
            print(f"failed  {target}: {reason}")
    return not failures


def _require_comparable(loaded: Loaded, split: Split) -> None:
    if len({type(config.task) for config, _ in loaded.values()}) > 1:
        kinds = ", ".join(
            f"{target} ({type(config.task).__name__})" for target, (config, _) in loaded.items()
        )
        raise ValueError(f"cannot compare different tasks: {kinds}")
    if len({digest for _, digest in loaded.values()}) > 1:
        raise ValueError(
            f"targets would be scored on different {split} records: point them at one dataset, "
            "for example with task.data.root=<directory>"
        )


def _aligned(rows: Sequence[Sequence[str]]) -> Iterator[str]:
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for label, *values in rows:
        aligned = (value.rjust(width) for value, width in zip(values, widths[1:], strict=True))
        yield "  ".join([label.ljust(widths[0]), *aligned])
