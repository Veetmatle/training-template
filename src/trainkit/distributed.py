import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import timedelta
from itertools import chain
from typing import cast

import torch
from torch import Tensor, nn
from torch import distributed as dist

LONGEST_WAIT_FOR_MAIN = timedelta(days=1)


@contextmanager
def process_group(device: torch.device) -> Generator[None]:
    if int(os.environ.get("WORLD_SIZE", 1)) == 1:
        yield
        return
    if device.type == "mps":
        raise ValueError("torchrun needs CUDA or CPU: set runtime.device=cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        yield
    finally:
        dist.destroy_process_group()


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def gather[T](items: list[T], group: dist.ProcessGroup | None = None) -> list[T]:
    if not dist.is_initialized():
        return items
    collected: list[list[T]] = [[] for _ in range(world_size())]
    dist.all_gather_object(collected, items, group=group)
    return list(chain.from_iterable(collected))


def from_main[T](compute: Callable[[], T]) -> T:
    patient = None
    if dist.is_initialized():
        group = dist.new_group(backend="gloo", timeout=LONGEST_WAIT_FOR_MAIN)
        patient = cast(dist.ProcessGroup, group)
    outcomes: list[T | Exception] = []
    if rank() == 0:
        try:
            outcomes = [compute()]
        except Exception as error:
            outcomes = [error]
    [outcome] = gather(outcomes, patient)
    if isinstance(outcome, Exception):
        raise outcome
    return outcome


def sum_over_ranks(tensor: Tensor) -> Tensor:
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def synchronize_buffers(module: nn.Module) -> None:
    if dist.is_initialized():
        for buffer in module.buffers():
            dist.broadcast(buffer, 0)


class _GatherWithGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: Tensor) -> Tensor:
        parts = [torch.empty_like(tensor) for _ in range(world_size())]
        dist.all_gather(parts, tensor.contiguous())
        ctx.length = len(tensor)
        return torch.cat(parts)

    @staticmethod
    def backward(ctx, *gradients: Tensor) -> Tensor:
        summed = gradients[0].clone()
        dist.all_reduce(summed)
        return summed.narrow(0, rank() * ctx.length, ctx.length)


def gather_with_gradient(tensor: Tensor) -> Tensor:
    if not dist.is_initialized():
        return tensor
    return _GatherWithGradient.apply(tensor)
