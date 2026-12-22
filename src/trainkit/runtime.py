import gc
import os
import random
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint, noop_context_fn

from trainkit.contract import Task
from trainkit.distributed import process_group

NVIDIA_GPUS = Path("/proc/driver/nvidia/gpus")
LISTED_PROBLEMS = 10


def checkpointed[*Ts, R](function: Callable[[*Ts], R], *inputs: *Ts) -> R:
    context = _replaying_mps_rng if torch.backends.mps.is_available() else noop_context_fn
    return checkpoint(function, *inputs, use_reentrant=False, context_fn=context)


def _replaying_mps_rng() -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
    return nullcontext(), _mps_rng(torch.mps.get_rng_state())


@contextmanager
def _mps_rng(state: Tensor) -> Generator[None]:
    current = torch.mps.get_rng_state()
    torch.mps.set_rng_state(state)
    try:
        yield
    finally:
        torch.mps.set_rng_state(current)


def set_determinism(deterministic: bool) -> None:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


@contextmanager
def session(device: str, deterministic: bool) -> Generator[torch.device]:
    set_determinism(deterministic)
    resolved = resolve_device(device)
    with process_group(resolved):
        yield resolved


def resolve_device(name: str) -> torch.device:
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        name = next(kind for kind, usable in available.items() if usable)
        if name == "cpu" and any(NVIDIA_GPUS.glob("*")):
            print(
                "warning: running on the CPU although this machine has an NVIDIA GPU: check the "
                "driver, the installed torch build and CUDA_VISIBLE_DEVICES",
                file=sys.stderr,
            )
    if not available[name]:
        raise ValueError(f"runtime.device is {name}, which this machine lacks: use auto or cpu")
    if name == "cuda":
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    return torch.device(name)


def uses_bf16(device: torch.device, precision: str) -> bool:
    supported = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return precision == "bf16" or (precision == "auto" and supported)


def autocast(device: torch.device, precision: str) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=uses_bf16(device, precision))


def place[M: nn.Module](
    task: Task[Any, Any, M], model: M, device: torch.device, precision: str
) -> M:
    if task.halve_frozen and uses_bf16(device, precision):
        for parameter in model.parameters():
            if not parameter.requires_grad:
                parameter.data = parameter.data.bfloat16()
    return model.to(device)


def one_line(error: BaseException) -> str:
    return " ".join(str(error).split())


def release_memory(device: torch.device) -> None:
    gc.collect()
    if device.type != "cpu":
        torch.accelerator.empty_cache()


def described(error: BaseException) -> str:
    return f"{type(error).__name__}: {one_line(error)}"


def listed(items: list[str]) -> str:
    more = len(items) - LISTED_PROBLEMS
    suffix = f" (and {more} more)" if more > 0 else ""
    return "; ".join(items[:LISTED_PROBLEMS]) + suffix


def derive_seed(*parts: int) -> int:
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def seed_host(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.default_generator.manual_seed(seed)


def seed_everything(seed: int) -> None:
    seed_host(seed)
    torch.manual_seed(seed)


def to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    if isinstance(value, Mapping):
        return {name: to_device(item, device) for name, item in value.items()}
    if is_dataclass(value):
        moved = {item.name: to_device(getattr(value, item.name), device) for item in fields(value)}
        return replace(value, **moved)
    return value
