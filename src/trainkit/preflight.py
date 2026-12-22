from collections.abc import Generator
from contextlib import contextmanager
from statistics import mean
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from trainkit.checkpoint import load_best
from trainkit.config import RunConfig
from trainkit.contract import Task
from trainkit.evaluate import evaluate
from trainkit.loop import LossModule, require_whole_batches, training_step, waiting_share
from trainkit.optim import build_optimizers
from trainkit.records import Split
from trainkit.runtime import (
    described,
    listed,
    place,
    resolve_device,
    seed_everything,
    set_determinism,
)
from trainkit.sampling import micro_batch_size, training_loader

OVERFIT_SAMPLES = 8
OVERFIT_STEPS = 300
SCORE_EVERY = 25
TIMED_STEPS = 20


class _Report:
    def __init__(self) -> None:
        self.failures = 0

    def add(self, passed: bool, message: str) -> None:
        self.failures += not passed
        self._print("ok" if passed else "FAIL", message)

    def warn(self, message: str) -> None:
        self._print("warn", message)

    def _print(self, status: str, message: str) -> None:
        print(f"{status:<4}  {message}", flush=True)

    @contextmanager
    def stage(self, name: str) -> Generator[None]:
        try:
            yield
        except ModuleNotFoundError:
            raise
        except Exception as error:
            self.add(False, f"{name}: {described(error)}")


def check(
    config: RunConfig[Any], price_per_hour: float | None = None, data_only: bool = False
) -> bool:
    report = _Report()
    with report.stage("setup"):
        task = config.task.build()
        _check_data(report, config, task)
        if not task.trainable:
            report.add(True, "this task only reads with finished models, so nothing is trained")
        elif not data_only:
            set_determinism(config.runtime.deterministic)
            device = resolve_device(config.runtime.device)
            _check_training(report, config, task, device, price_per_hour)
    print(f"{report.failures} check(s) failed" if report.failures else "no check failed")
    return not report.failures


def _check_data(report: _Report, config: RunConfig[Any], task: Task[Any, Any, Any]) -> None:
    with report.stage("dataset card"):
        card = config.task.data.card()
        report.add(True, f"dataset {card.name} from {card.origin}, licence {card.licence}")
    with report.stage("records"):
        problems = config.task.data.scan(config.task.record_type).problems
        report.add(not problems, listed(problems) if problems else "records are consistent")
    for split in _splits_to_check(config, task):
        with report.stage(f"{split} split"):
            if task.trainable:
                samples = task.samples(split)
                task.collate([samples[0]])
                size = f"{len(samples)} samples"
            else:
                size = f"{len(config.task.data.load(config.task.record_type, split))} records"
            problems = list(task.problems(split))
            details = f": {listed(problems)}" if problems else ""
            report.add(not problems, f"{split} split has {size}{details}")


def _splits_to_check(config: RunConfig[Any], task: Task[Any, Any, Any]) -> list[Split]:
    if task.trainable:
        return list(Split)
    data = config.task.data
    filled = {data.split_of(record) for record in data.read(config.task.record_type)}
    return [split for split in Split if split in filled] or list(Split)


def _check_training(
    report: _Report,
    config: RunConfig[Any],
    task: Task[Any, Any, Any],
    device: torch.device,
    price_per_hour: float | None,
) -> None:
    seed_everything(config.seed)
    model = task.build_model()
    if config.init_from:
        load_best(config.init_from, model, config.task)
    place(task, model, device, config.runtime.precision).train()
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    report.add(trainable > 0, f"{trainable:,} of {total:,} parameters are trainable")
    optimizers = build_optimizers(config.optimizer, model, task.lr_scale)
    with report.stage("batches"):
        require_whole_batches(task, config.loop)
    if config.runtime.compile:
        model.compile()
    module = LossModule(task, model)
    with report.stage("overfit"):
        _check_overfit(report, task, module, optimizers, config, device)
    module.train()
    with report.stage("longest batch"):
        _check_longest_batch(report, task, module, optimizers, config, device)
    with report.stage("throughput"):
        _check_throughput(report, task, module, optimizers, config, device, price_per_hour)
    if device.type == "cuda":
        peak = torch.cuda.max_memory_reserved(device) / 2**30
        available = torch.cuda.get_device_properties(device).total_memory / 2**30
        report.add(True, f"peak GPU memory {peak:.1f} of {available:.1f} GiB")


def _check_longest_batch(
    report: _Report,
    task: Task[Any, Any, Any],
    module: LossModule,
    optimizers: list[Optimizer],
    config: RunConfig[Any],
    device: torch.device,
) -> None:
    lengths = task.lengths(Split.TRAIN)
    if lengths is None:
        return
    samples = task.samples(Split.TRAIN)
    longest = sorted(range(len(lengths)), key=lengths.__getitem__)[-micro_batch_size(config.loop) :]
    batch = task.collate([samples[index] for index in longest])
    training_step(module, optimizers, iter([batch]), config, device, 0, 1)
    report.add(True, f"a training step on the {len(longest)} longest samples fits in memory")


def _check_overfit(
    report: _Report,
    task: Task[Any, Any, Any],
    module: LossModule,
    optimizers: list[Optimizer],
    config: RunConfig[Any],
    device: torch.device,
) -> None:
    size = min(OVERFIT_SAMPLES, micro_batch_size(config.loop))
    loop = config.loop.model_copy(update={"batch_size": size, "accumulate": 1})
    batch = next(training_loader(task, config.model_copy(update={"loop": loop}))[1])
    objective = task.objective

    def fit() -> float:
        return training_step(module, optimizers, iter([batch]), config, device, 0, 1).loss

    def score() -> float:
        metrics, _ = evaluate(task, module.model, [batch], device, config.runtime.precision)
        _switch_off_dropout(module)
        return metrics[objective.metric]

    before = after = score()
    first = loss = fit()
    report.add(True, f"loss is finite: {first:.4g}")
    unreached = [
        name
        for name, parameter in module.model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    report.add(
        not unreached,
        f"no gradient reaches {listed(unreached)}"
        if unreached
        else "every trainable parameter receives a gradient",
    )
    memorized = False
    for steps in range(2, OVERFIT_STEPS + 1):
        loss = fit()
        if steps % SCORE_EVERY == 0:
            after = score()
            target = objective.memorized
            memorized = after >= target if objective.maximize else after <= target
            if memorized:
                break
    result = (
        f"{objective.metric} {before:.4g} to {after:.4g}, loss {first:.4g} to {loss:.4g} "
        f"after {steps} steps on {size} samples"
    )
    if memorized:
        report.add(True, f"batch memorized: {result}")
    elif loss <= first / 2:
        report.warn(
            f"batch not memorized ({objective.metric} must reach {objective.memorized:g}): "
            f"{result}; a slow from-scratch model can need more steps or a higher optimizer.lr"
        )
    else:
        report.add(False, f"the loss did not halve: {result}")


def _switch_off_dropout(module: nn.Module) -> None:
    for layer in module.modules():
        if next(layer.parameters(), None) is None and next(layer.buffers(), None) is None:
            layer.eval()


def _check_throughput(
    report: _Report,
    task: Task[Any, Any, Any],
    module: LossModule,
    optimizers: list[Optimizer],
    config: RunConfig[Any],
    device: torch.device,
    price_per_hour: float | None,
) -> None:
    total, batches = training_loader(task, config)
    accumulate = config.loop.accumulate
    results = [
        training_step(module, optimizers, batches, config, device, step, accumulate)
        for step in range(min(TIMED_STEPS, total))
    ]
    timed = results[1:] or results
    seconds = mean(result.seconds for result in timed)
    hours = total * seconds / 3600
    cost = "" if price_per_hour is None else f", costing about {hours * price_per_hour:.2f}"
    report.add(
        True,
        f"{config.loop.batch_size / seconds:,.1f} samples/s on {device.type}, "
        f"{waiting_share(timed):.0%} of step time waiting for data: {total:,} training steps take "
        f"about {hours:.2f} h{cost}",
    )
