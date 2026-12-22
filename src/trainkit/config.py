from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import (
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)
from torch import nn

from trainkit.contract import Task, TaskConfig
from trainkit.runtime import seed_everything
from trainkit.schema import Config


class OptimizerConfig(Config):
    name: Literal["adamw", "muon"] = "adamw"
    lr: PositiveFloat = 3e-4
    weight_decay: float = Field(0.01, ge=0)


class ScheduleConfig(Config):
    warmup: float = Field(0.05, ge=0, lt=1)
    final_ratio: float = Field(0.01, ge=0, le=1)


class LoopConfig(Config):
    steps: PositiveInt | None = None
    epochs: PositiveInt | None = None
    batch_size: PositiveInt = 32
    accumulate: PositiveInt = 1
    clip_norm: PositiveFloat = 1.0
    ema_decay: float | None = Field(None, gt=0, lt=1)
    evaluate_every: PositiveInt = 500
    patience: PositiveInt | None = None
    log_every: PositiveInt = 20

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.steps and self.epochs:
            raise ValueError("set only one of steps and epochs")
        if self.batch_size % self.accumulate:
            raise ValueError("batch_size must be divisible by accumulate")
        return self

    def total_steps(self, steps_per_epoch: int) -> int:
        if self.steps:
            return self.steps
        if self.epochs:
            return self.epochs * steps_per_epoch
        raise ValueError("training needs a length: set loop.steps or loop.epochs")


class RuntimeConfig(Config):
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    precision: Literal["auto", "fp32", "bf16"] = "auto"
    compile: bool = False
    deterministic: bool = False
    workers: NonNegativeInt = 4


class CheckpointConfig(Config):
    every: PositiveInt = 500
    keep_last: PositiveInt = 2


class RunConfig[T: TaskConfig](Config):
    name: str = Field(pattern=r"^\w[\w.-]*$")
    seed: NonNegativeInt = 0
    init_from: Path | None = None
    task: T
    optimizer: OptimizerConfig = OptimizerConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    loop: LoopConfig = LoopConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    tracking: Literal["none", "trackio", "wandb"] = "none"

    def build(self) -> tuple[Task[Any, Any, Any], nn.Module]:
        seed_everything(self.seed)
        task = self.task.build()
        return task, task.build_model()


def load_config[C: RunConfig](path: Path, overrides: Sequence[str], run_type: type[C]) -> C:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    for override in overrides:
        _apply(values, override)
    try:
        return run_type.model_validate(values)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}" for problem in error.errors()
        )
        raise ValueError(f"{path}: {problems}") from error


def _apply(values: dict[str, Any], override: str) -> None:
    key, separator, text = override.partition("=")
    if not separator:
        raise ValueError(f"override {override!r} is not key=value")
    *sections, leaf = key.split(".")
    node = values
    for section in sections:
        node[section] = node.get(section) or {}
        node = node[section]
        if not isinstance(node, dict):
            raise ValueError(f"override {override!r}: {section} is not a section")
    value = _value(text)
    if sections[:1] == ["task"] and leaf == "name" and node.get(leaf, value) != value:
        node.clear()
    node[leaf] = value


def _value(text: str) -> Any:
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    written = text.lstrip()
    structured = written.startswith(("'", '"', "[", "{"))
    scalar = isinstance(value, bool | int | float | None) and not written.startswith("#")
    return value if structured or scalar else text
