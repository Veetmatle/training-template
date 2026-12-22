import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer

from trainkit import distributed
from trainkit.checkpoint import (
    Progress,
    append_metrics,
    create_run,
    forget_metrics_after,
    latest_checkpoint,
    load_best,
    load_training,
    require_same_dataset,
    save_checkpoint,
    save_frozen,
)
from trainkit.config import LoopConfig, RunConfig
from trainkit.contract import Loss, Objective, Task
from trainkit.evaluate import evaluate
from trainkit.optim import build_optimizers, learning_rate_factor, set_learning_rate, update_average
from trainkit.records import Split
from trainkit.runtime import (
    autocast,
    derive_seed,
    listed,
    place,
    seed_everything,
    session,
    to_device,
)
from trainkit.sampling import evaluation_loader, training_loader
from trainkit.tracking import tracker

MODEL_STREAM = 2


class LossModule(nn.Module):
    def __init__(self, task: Task[Any, Any, Any], model: nn.Module) -> None:
        super().__init__()
        self.task = task
        self.model = model

    def forward(self, batch: Any) -> Loss:
        return self.task.loss(self.model, batch)


@dataclass(frozen=True, slots=True)
class StepResult:
    sums: Mapping[str, float]
    count: float
    grad_norm: float
    seconds: float
    waited: float

    @property
    def loss(self) -> float:
        return self.sums["loss"] / max(self.count, 1)


def training_step(
    module: nn.Module,
    optimizers: list[Optimizer],
    batches: Iterator[Any],
    config: RunConfig[Any],
    device: torch.device,
    step: int,
    accumulate: int,
) -> StepResult:
    started = perf_counter()
    for optimizer in optimizers:
        optimizer.zero_grad()
    count = 0
    sums: dict[str, Tensor] = {}
    waited = 0.0
    for micro in range(accumulate):
        asked = perf_counter()
        loaded = next(batches)
        waited += perf_counter() - asked
        batch = to_device(loaded, device)
        seed_everything(derive_seed(config.seed, MODEL_STREAM, step, distributed.rank(), micro))
        deferred = micro < accumulate - 1 and isinstance(module, DistributedDataParallel)
        with module.no_sync() if deferred else nullcontext():
            with autocast(device, config.runtime.precision):
                loss = module(batch)
            loss.summed.backward()
        count += loss.count
        for name, value in {"loss": loss.summed, **loss.parts}.items():
            sums[name] = sums.get(name, 0) + value.detach().float()
    totals = torch.stack([torch.tensor(float(count), device=device), *sums.values()])
    global_count, *values = distributed.sum_over_ranks(totals).tolist()
    global_sums = dict(zip(sums, values, strict=True))
    _require_finite("loss", global_sums["loss"], step)
    scale = distributed.world_size() / max(global_count, 1)
    for parameter in module.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(scale)
    grad_norm = nn.utils.clip_grad_norm_(module.parameters(), config.loop.clip_norm).item()
    _require_finite("gradient norm", grad_norm, step)
    for optimizer in optimizers:
        optimizer.step()
    return StepResult(global_sums, global_count, grad_norm, perf_counter() - started, waited)


def waiting_share(results: Sequence[StepResult]) -> float:
    return sum(result.waited for result in results) / sum(result.seconds for result in results)


def _require_finite(name: str, value: float, step: int) -> None:
    if not math.isfinite(value):
        raise FloatingPointError(
            f"{name} is {value} at step {step + 1}: lower optimizer.lr, set "
            "runtime.precision=fp32 or check the data"
        )


def require_whole_batches(task: Task[Any, Any, Any], loop: LoopConfig) -> None:
    if task.batch_coupled and loop.accumulate > 1:
        raise ValueError("this task compares samples within a batch, so loop.accumulate must be 1")


def train(config: RunConfig[Any], run: Path | None = None) -> None:
    with session(config.runtime.device, config.runtime.deterministic) as device:
        fit(config, device, run)


def fit(config: RunConfig[Any], device: torch.device, run: Path | None) -> tuple[Path, Progress]:
    main = distributed.rank() == 0
    task, model = config.build()
    require_whole_batches(task, config.loop)
    checkpoint = None if run is None else latest_checkpoint(run)
    if config.init_from and checkpoint is None:
        load_best(config.init_from, model, config.task)
    dataset = distributed.from_main(partial(_checked_fingerprint, config, run))
    place(task, model, device, config.runtime.precision).train()
    optimizers = build_optimizers(config.optimizer, model, task.lr_scale)
    average = deepcopy(model).eval().requires_grad_(False) if config.loop.ema_decay else None
    progress = Progress()
    if checkpoint is not None:
        progress = load_training(checkpoint, model, average, optimizers)
    if config.runtime.compile:
        model.compile()
    module: nn.Module = LossModule(task, model)
    if distributed.world_size() > 1:
        module = DistributedDataParallel(
            module, device_ids=[device] if device.type == "cuda" else None
        )
    total, batches = training_loader(task, config, progress.step)
    validation = evaluation_loader(task, Split.VAL, config)
    run = run or distributed.gather([create_run(config, device, dataset)] if main else [])[0]
    if main:
        if checkpoint is None:
            save_frozen(run, model)
        forget_metrics_after(run, progress.step)
        print(f"run {run}: steps {progress.step} to {total} on {device}", flush=True)

    backend = config.tracking if main else "none"
    with tracker(backend, config.name, run.name, config.model_dump(mode="json")) as track:

        def record(step: int, metrics: Mapping[str, float]) -> None:
            if not main:
                return
            append_metrics(run, step, metrics)
            track(metrics, step)
            values = "  ".join(f"{name} {value:.4g}" for name, value in metrics.items())
            print(f"step {step}/{total}  {values}", flush=True)

        results: list[StepResult] = []
        for step in range(progress.step, total):
            if _stalled(progress, config.loop):
                break
            done = step + 1
            factor = learning_rate_factor(config.schedule, step, total)
            set_learning_rate(optimizers, factor)
            results.append(
                training_step(
                    module, optimizers, batches, config, device, step, config.loop.accumulate
                )
            )
            if average is not None and config.loop.ema_decay:
                update_average(average, model, min(config.loop.ema_decay, done / (done + 9)))
            if done % config.loop.log_every == 0 or done == total:
                summary = _summary(results, config.loop.batch_size)
                record(done, {**summary, "lr": config.optimizer.lr * factor})
                results.clear()
            if done % config.loop.evaluate_every == 0 or done == total:
                candidate = model if average is None else average
                distributed.synchronize_buffers(candidate)
                metrics, _ = evaluate(task, candidate, validation, device, config.runtime.precision)
                record(done, {f"val/{name}": value for name, value in metrics.items()})
                score = metrics[task.objective.metric]
                if _improves(score, progress.best_score, task.objective):
                    progress = replace(progress, best_step=done, best_score=score)
            progress = replace(progress, step=done)
            due = progress.best_step == done or done % config.checkpoint.every == 0
            if main and (due or done == total or _stalled(progress, config.loop)):
                save_checkpoint(
                    run, progress, model, average, optimizers, config.checkpoint.keep_last
                )
    if main:
        ending = f"stopped early at step {progress.step}" if progress.step < total else "finished"
        print(
            f"{ending} {run}: best val/{task.objective.metric} {progress.best_score} "
            f"at step {progress.best_step}"
        )
    return run, progress


def _checked_fingerprint(config: RunConfig[Any], run: Path | None) -> str:
    scan = config.task.scan()
    if run is not None:
        require_same_dataset(run, scan.fingerprint)
    if scan.problems:
        raise ValueError(f"the data has problems, fix them to train: {listed(scan.problems)}")
    return scan.fingerprint


def _summary(results: list[StepResult], batch_size: int) -> dict[str, float]:
    count = max(sum(result.count for result in results), 1)
    totals: defaultdict[str, float] = defaultdict(float)
    for result in results:
        for name, value in result.sums.items():
            totals[name] += value
    return {
        **{f"train/{name}": total / count for name, total in totals.items()},
        "train/grad_norm": sum(result.grad_norm for result in results) / len(results),
        "train/samples_per_second": batch_size
        * len(results)
        / sum(result.seconds for result in results),
        "train/data_wait": waiting_share(results),
    }


def _stalled(progress: Progress, loop: LoopConfig) -> bool:
    if loop.patience is None:
        return False
    return progress.step - progress.best_step >= loop.patience * loop.evaluate_every


def _improves(score: float, best: float | None, objective: Objective) -> bool:
    if best is None:
        return not math.isnan(score)
    return score > best if objective.maximize else score < best
