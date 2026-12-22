import json
import platform
import secrets
import shutil
import subprocess
from collections.abc import Mapping, Set
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.optim import Optimizer

from trainkit.config import RunConfig
from trainkit.contract import TaskConfig
from trainkit.distributed import world_size

RUNS = Path("runs")
CONFIG_FILE = "config.yaml"
ENVIRONMENT_FILE = "environment.json"
METRICS_FILE = "metrics.jsonl"
MODEL_FILE = "model.safetensors"
AVERAGE_FILE = "ema.safetensors"
FROZEN_FILE = "frozen.safetensors"
OPTIMIZER_FILE = "optimizer.pt"
PROGRESS_FILE = "progress.json"


@dataclass(frozen=True, slots=True)
class Progress:
    step: int = 0
    best_step: int = 0
    best_score: float | None = None


def create_run(config: RunConfig[Any], device: torch.device, dataset: str) -> Path:
    run = RUNS / config.name / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    (run / "checkpoints").mkdir(parents=True)
    settings = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    (run / CONFIG_FILE).write_text(settings, encoding="utf-8")
    environment = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if (status := _git("status", "--porcelain")) is None else bool(status),
        "python": platform.python_version(),
        "packages": {package.name: package.version for package in distributions()},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "world_size": world_size(),
        "dataset": dataset,
    }
    (run / ENVIRONMENT_FILE).write_text(json.dumps(environment, indent=2), encoding="utf-8")
    return run


def find_run(config: RunConfig[Any]) -> Path | None:
    settings = config.model_dump(mode="json")
    dataset = config.task.scan().fingerprint
    for environment in sorted((RUNS / config.name).glob(f"*/{ENVIRONMENT_FILE}"), reverse=True):
        run = environment.parent
        saved = yaml.safe_load((run / CONFIG_FILE).read_text(encoding="utf-8"))
        if saved == settings and _dataset_of(run) == dataset:
            return run
    return None


def config_path(target: Path) -> Path:
    return target / CONFIG_FILE if target.is_dir() else target


def _dataset_of(run: Path) -> str:
    return json.loads((run / ENVIRONMENT_FILE).read_bytes())["dataset"]


def require_same_dataset(run: Path, dataset: str) -> None:
    if _dataset_of(run) != dataset:
        raise ValueError(
            f"the dataset changed since {run} started: restore it, or train a new run "
            f"with init_from={run}"
        )


def append_metrics(run: Path, step: int, metrics: Mapping[str, float]) -> None:
    with (run / METRICS_FILE).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"step": step, **metrics}) + "\n")


def forget_metrics_after(run: Path, step: int) -> None:
    path = run / METRICS_FILE
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(line for line in lines if line.endswith("\n") and json.loads(line)["step"] <= step),
        encoding="utf-8",
    )
    temporary.replace(path)


def save_frozen(run: Path, model: nn.Module) -> None:
    parameters = dict(model.named_parameters(remove_duplicate=False))
    trained = {value.data_ptr() for value in parameters.values() if value.requires_grad}
    frozen = {name for name, value in parameters.items() if value.data_ptr() not in trained}
    if not frozen:
        return
    staging = run / f"{FROZEN_FILE}.tmp"
    _save_weights(model, staging, skip=model.state_dict().keys() - frozen)
    staging.replace(run / FROZEN_FILE)


def save_checkpoint(
    run: Path,
    progress: Progress,
    model: nn.Module,
    average: nn.Module | None,
    optimizers: list[Optimizer],
    keep_last: int,
) -> None:
    target = _checkpoint_path(run, progress.step)
    staging = target.with_name(f".{target.name}")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    frozen = _names_in(run / FROZEN_FILE)
    _save_weights(model, staging / MODEL_FILE, skip=frozen)
    if average is not None:
        _save_weights(average, staging / AVERAGE_FILE, skip=frozen)
    torch.save([optimizer.state_dict() for optimizer in optimizers], staging / OPTIMIZER_FILE)
    (staging / PROGRESS_FILE).write_text(json.dumps(asdict(progress)), encoding="utf-8")
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)
    for stale in _checkpoints(run)[:-keep_last]:
        if stale != _checkpoint_path(run, progress.best_step):
            shutil.rmtree(stale)


def latest_checkpoint(run: Path) -> Path | None:
    found = _checkpoints(run)
    return found[-1] if found else None


def load_training(
    checkpoint: Path, model: nn.Module, average: nn.Module | None, optimizers: list[Optimizer]
) -> Progress:
    _load_weights(model, checkpoint / MODEL_FILE)
    if average is not None:
        _load_weights(average, checkpoint / AVERAGE_FILE)
    states = torch.load(checkpoint / OPTIMIZER_FILE, map_location="cpu", weights_only=True)
    for optimizer, state in zip(optimizers, states, strict=True):
        optimizer.load_state_dict(state)
    return _progress(checkpoint)


def load_best(run: Path, model: nn.Module, task: TaskConfig) -> None:
    latest = latest_checkpoint(run)
    if latest is None:
        raise ValueError(f"{run} has no checkpoint: pass the directory of a trained run")
    _require_same_outputs(run, task)
    best_step = _progress(latest).best_step
    best = _checkpoint_path(run, best_step) if best_step else latest
    average = best / AVERAGE_FILE
    _load_weights(model, average if average.exists() else best / MODEL_FILE)


def _require_same_outputs(run: Path, task: TaskConfig) -> None:
    trained = yaml.safe_load((run / CONFIG_FILE).read_text(encoding="utf-8"))["task"]
    current = task.model_dump(mode="json")
    for name in task.output_fields:
        if trained.get(name) != current[name]:
            raise ValueError(
                f"{run} was trained with another task.{name}, so its outputs would be read "
                f"wrongly: use the {name} from {run / CONFIG_FILE}, or train without these weights"
            )


def _save_weights(model: nn.Module, path: Path, skip: Set[str]) -> None:
    weights = {
        name: tensor.to("cpu", copy=True, memory_format=torch.contiguous_format)
        for name, tensor in model.state_dict().items()
        if name not in skip
    }
    save_file(weights, path)


def _names_in(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with safe_open(path, framework="pt") as stored:
        return set(stored.keys())


def _load_weights(model: nn.Module, path: Path) -> None:
    frozen = path.parents[2] / FROZEN_FILE
    weights = load_file(frozen) if frozen.exists() else {}
    try:
        model.load_state_dict(weights | load_file(path), strict=True)
    except RuntimeError as error:
        raise ValueError(f"{path} does not fit the configured model: {error}") from error


def _progress(checkpoint: Path) -> Progress:
    return Progress(**json.loads((checkpoint / PROGRESS_FILE).read_bytes()))


def _checkpoint_path(run: Path, step: int) -> Path:
    return run / "checkpoints" / f"step-{step:08d}"


def _checkpoints(run: Path) -> list[Path]:
    return sorted((run / "checkpoints").glob("step-*"))


def _git(*arguments: str) -> str | None:
    try:
        result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None
