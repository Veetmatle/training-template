from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from trainkit.checkpoint import RUNS
from trainkit.config import RunConfig
from trainkit.distributed import rank
from trainkit.evaluate import Score, ranked, score_rows, score_target, write_report
from trainkit.records import Split
from trainkit.runtime import described, release_memory, session
from trainkit.statistics import ratio_interval

COMPARISON_FILE = "comparison.html"
FEWEST_GROUPS = 20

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
            failures[target] = described(error)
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
                    failures[target] = described(error)
                release_memory(device)
    if main:
        if results:
            print(*aligned(score_rows(results)), sep="\n")
            if all(score.mistakes for score in results.values()):
                for difference in _differences(results):
                    print(difference)
                if split is Split.VAL:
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


def _differences(results: Mapping[Path, Score]) -> Iterator[str]:
    best, *rivals = ranked(results)
    fewest = results[best].tallies
    for rival in rivals:
        tallies = results[rival].tallies
        groups = [group for group, _, _ in tallies.values()]
        extra = [wrong - fewest[record][1] for record, (_, wrong, _) in tallies.items()]
        totals = [total for _, _, total in tallies.values()]
        low, high = ratio_interval(extra, totals, groups)
        if len(set(groups)) < FEWEST_GROUPS:
            verdict = f"too few groups to tell ({FEWEST_GROUPS} needed)"
        else:
            verdict = "clearly worse" if low > 0 else "no clear difference"
        interval = f"{sum(extra) / max(sum(totals), 1):+.3g} ({low:+.3g} to {high:+.3g})"
        yield f"{rival} against {best}: error {interval}, {verdict}"


def aligned(rows: Sequence[Sequence[str]]) -> Iterator[str]:
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for label, *values in rows:
        padded = (value.rjust(width) for value, width in zip(values, widths[1:], strict=True))
        yield "  ".join([label.ljust(widths[0]), *padded])
