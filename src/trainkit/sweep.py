from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import partial
from itertools import compress, product
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import yaml

from trainkit.checkpoint import find_run
from trainkit.compare import aligned
from trainkit.config import RunConfig
from trainkit.contract import Objective
from trainkit.distributed import from_main, rank, world_size
from trainkit.loop import fit
from trainkit.runtime import described, release_memory, session

SAME_ON_EVERY_RANK = (ValueError, FloatingPointError)

type Result = tuple[float, Path]


def sweep(
    overrides: Sequence[str],
    load: Callable[[Sequence[str]], RunConfig[Any]],
    seeds: int,
    resume: bool,
) -> bool:
    if seeds < 1:
        raise ValueError(f"--seeds must be at least 1, not {seeds}")
    variants = {label: load(chosen) for label, chosen in _variants(overrides).items()}
    if len({(run.runtime.device, run.runtime.deterministic) for run in variants.values()}) > 1:
        raise ValueError("runtime.device and runtime.deterministic hold for a whole sweep")
    planned = [
        (label, config.model_copy(update={"seed": config.seed + offset}))
        for offset in range(seeds)
        for label, config in variants.items()
    ]
    first = planned[0][1]
    results: defaultdict[str, list[Result]] = defaultdict(list)
    failures = []
    with session(first.runtime.device, first.runtime.deterministic) as device:
        main = rank() == 0
        for number, (label, config) in enumerate(planned, start=1):
            title = f"{label} seed={config.seed}"
            if main:
                print(f"training {number} of {len(planned)}: {title}", flush=True)
            try:
                earlier = from_main(partial(find_run, config)) if resume else None
                run, progress = fit(config, device, earlier)
                if progress.best_score is None:
                    raise ValueError(f"{run} never got a finite score")
                results[label].append((progress.best_score, run))
            except Exception as error:
                if world_size() > 1 and not isinstance(error, SAME_ON_EVERY_RANK):
                    raise
                failures.append(f"failed  {title}: {described(error)}")
            release_memory(device)
    if main:
        if results:
            print(*aligned(_table(results, first.task.build().objective)), sep="\n")
        for failure in failures:
            print(failure)
    return not failures


def _variants(overrides: Sequence[str]) -> dict[str, tuple[str, ...]]:
    choices = []
    for override in overrides:
        key, separator, text = override.partition("=")
        choices.append([f"{key}{separator}{value}" for value in listed_values(text)])
    varied = [len(values) > 1 for values in choices]
    return {
        " ".join(compress(chosen, varied)) or "as configured": chosen
        for chosen in product(*choices)
    }


def listed_values(text: str) -> list[str]:
    try:
        listed = yaml.compose(f"[{text}]")
    except yaml.YAMLError:
        return [text]
    if listed is None or len(listed.value) < 2:
        return [text]
    marks = [(item.start_mark.index, item.end_mark.index) for item in listed.value]
    return [text[start - 1 : end - 1] for start, end in marks]


def _table(results: dict[str, list[Result]], objective: Objective) -> list[list[str]]:
    sign = -1 if objective.maximize else 1
    rows = []
    for label, found in results.items():
        scores = [score for score, _ in found]
        _, best = min(found, key=lambda result: sign * result[0])
        spread = f"{stdev(scores):.2g}" if len(scores) > 1 else "-"
        cells = [label, f"{fmean(scores):.4g}", spread, str(len(scores)), str(best)]
        rows.append((-len(scores), sign * fmean(scores), cells))
    header = ["variant", f"val/{objective.metric}", "std", "runs", "best run"]
    return [header, *(cells for *_, cells in sorted(rows))]
