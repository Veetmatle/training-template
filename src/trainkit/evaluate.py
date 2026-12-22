import json
import math
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from torch import nn

from trainkit.checkpoint import RUNS, load_best
from trainkit.config import RunConfig
from trainkit.contract import Evaluator, Mistake, Objective, Task
from trainkit.distributed import gather, rank, world_size
from trainkit.records import Split
from trainkit.report import Answer, render_example, render_page, render_table
from trainkit.runtime import autocast, place, session, to_device
from trainkit.sampling import batch_indices, evaluation_loader

TEST_LEDGER = RUNS / "test_evaluations.jsonl"
MISTAKES_FILE = "mistakes.jsonl"
REPORT_FILE = "report.html"
REPORTED = 50
LEGEND = "<del>Red</del> is what the model wrote, <ins>blue</ins> is what should be there."


def evaluate(
    task: Task[Any, Any, Any],
    model: nn.Module,
    batches: Iterable[Any],
    device: torch.device,
    precision: str,
) -> tuple[dict[str, float], Evaluator[Any, Any]]:
    evaluator = task.evaluator()
    was_training = model.training
    model.eval()
    with torch.inference_mode(), autocast(device, precision):
        for batch in batches:
            evaluator.update(model, to_device(batch, device))
    model.train(was_training)
    metrics = {name: float(value) for name, value in evaluator.compute(gather).items()}
    if task.objective.metric not in metrics:
        raise ValueError(f"the evaluator did not return {task.objective.metric!r}")
    return metrics, evaluator


type Tally = tuple[str, float, float]


@dataclass(frozen=True, slots=True)
class Score:
    objective: Objective
    metrics: dict[str, float]
    parameters: int
    samples_per_second: float
    mistakes: Mapping[str, Mistake]
    tallies: Mapping[str, Tally]


def load_target(
    config: RunConfig[Any], target: Path, device: torch.device
) -> tuple[Task[Any, Any, Any], nn.Module]:
    task, model = config.build()
    weights = target if target.is_dir() else config.init_from
    if weights:
        load_best(weights, model, config.task)
    return task, place(task, model, device, config.runtime.precision)


def score_target(config: RunConfig[Any], target: Path, split: Split, device: torch.device) -> Score:
    task, model = load_target(config, target, device)
    loader = evaluation_loader(task, split, config)
    marks: list[float] = []
    batches = _timed(loader, device, marks)
    metrics, evaluator = evaluate(task, model, batches, device, config.runtime.precision)
    if split is Split.TEST and rank() == 0:
        _record_test_evaluation(config, target, metrics)
    indices = batch_indices(loader)
    identified: list[tuple[str, Mistake, Tally]] = []
    if mistakes := evaluator.mistakes():
        records = config.task.data.load(config.task.record_type, split)
        order = (records[index] for index in chain.from_iterable(indices))
        identified = [
            (record.id, mistake, (record.group, *tally))
            for record, mistake, tally in zip(order, mistakes, evaluator.tallies(), strict=True)
        ]
    found = gather(identified)
    sizes = [len(batch) for batch in indices]
    warmup = int(len(sizes) > 1)
    seconds = max(marks[-1] - marks[warmup], sys.float_info.epsilon)
    return Score(
        task.objective,
        metrics,
        sum(parameter.numel() for parameter in model.parameters()),
        world_size() * sum(sizes[warmup:]) / seconds,
        {identifier: mistake for identifier, mistake, _ in found},
        {identifier: tally for identifier, _, tally in found},
    )


def _timed(batches: Iterable[Any], device: torch.device, marks: list[float]) -> Iterator[Any]:
    marks.append(time.perf_counter())
    for batch in batches:
        yield batch
        if device.type != "cpu":
            torch.accelerator.synchronize()
        marks.append(time.perf_counter())


def evaluate_target(config: RunConfig[Any], target: Path, split: Split) -> None:
    with session(config.runtime.device, config.runtime.deterministic) as device:
        score = score_target(config, target, split, device)
        if rank() == 0:
            for name, value in score.metrics.items():
                print(f"{split}/{name} {value:.6g}")
            if split is Split.VAL and score.mistakes:
                directory = target if target.is_dir() else RUNS / config.name
                _write_mistakes(directory / MISTAKES_FILE, score.mistakes)
                write_report(directory / REPORT_FILE, config, {target: score})


def write_report(path: Path, config: RunConfig[Any], scores: Mapping[Path, Score]) -> None:
    records = {
        record.id: record for record in config.task.data.load(config.task.record_type, Split.VAL)
    }
    errors = {
        identifier: [score.mistakes[identifier].error for score in scores.values()]
        for identifier in records
    }
    wrong = [identifier for identifier in records if any(errors[identifier])]
    wrong.sort(key=errors.__getitem__, reverse=True)
    first = next(iter(scores.values()))
    examples = [
        render_example(
            f"image-{number}",
            identifier,
            records[identifier].picture(config.task.data.root),
            first.mistakes[identifier].expected,
            [_answer(target, score.mistakes[identifier]) for target, score in scores.items()],
        )
        for number, identifier in enumerate(wrong[:REPORTED])
    ]
    summary = f"{len(wrong)} of {len(records)} validation samples have errors, worst first."
    lead = f'<p class="lead">{summary} {LEGEND}</p>'
    title = config.name if len(scores) == 1 else f"{len(scores)} models compared"
    page = render_page(title, "".join([lead, render_table(score_rows(scores)), *examples]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    print(f"open {path} in a browser to see them")


def _answer(target: Path, mistake: Mistake) -> Answer:
    return Answer(str(target), f"error {mistake.error:.3g}", mistake.predicted)


def ranked(scores: Mapping[Path, Score]) -> list[Path]:
    def worst_last(target: Path) -> tuple[bool, float]:
        objective = scores[target].objective
        value = scores[target].metrics[objective.metric]
        return math.isnan(value), -value if objective.maximize else value

    return sorted(scores, key=worst_last)


def score_rows(scores: Mapping[Path, Score]) -> list[list[str]]:
    objective = next(iter(scores.values())).objective
    measured = chain.from_iterable(score.metrics for score in scores.values())
    names = list(dict.fromkeys([objective.metric, *measured]))
    rows = [["target", *names, "params", "samples/s"]]
    for target in ranked(scores):
        score = scores[target]
        rows.append(
            [
                str(target),
                *(f"{score.metrics[name]:.4g}" if name in score.metrics else "-" for name in names),
                f"{score.parameters:,}" if score.parameters else "-",
                f"{score.samples_per_second:.2f}",
            ]
        )
    return rows


def _write_mistakes(path: Path, mistakes: Mapping[str, Mistake]) -> None:
    worst_first = sorted(mistakes.items(), key=lambda item: (-item[1].error, item[0]))
    lines = (
        json.dumps({"id": identifier, **asdict(mistake)}, ensure_ascii=False) + "\n"
        for identifier, mistake in worst_first
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    print(f"worst errors first in {path}")


def _record_test_evaluation(
    config: RunConfig[Any], target: Path, metrics: dict[str, float]
) -> None:
    test_set = config.task.data.digest(config.task.record_type, Split.TEST)
    entry = {
        "time": datetime.now(UTC).isoformat(),
        "target": str(target),
        "test_set": test_set,
        "metrics": metrics,
    }
    TEST_LEDGER.parent.mkdir(exist_ok=True)
    with TEST_LEDGER.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")
    lines = TEST_LEDGER.read_text(encoding="utf-8").splitlines()
    uses = sum(json.loads(line)["test_set"] == test_set for line in lines)
    print(f"this test set has now been used {uses} time(s), recorded in {TEST_LEDGER}")
