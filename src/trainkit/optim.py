import math
import re
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from itertools import chain

import torch
from torch import nn
from torch.optim import AdamW, Muon, Optimizer

from trainkit.config import OptimizerConfig, ScheduleConfig

ADAMW_ONLY_NAMES = re.compile(r"embed|head|classifier|(^|\.)fc\.")


def build_optimizers(
    config: OptimizerConfig, model: nn.Module, lr_scale: Callable[[str], float]
) -> list[Optimizer]:
    embeddings = {
        parameter
        for module in model.modules()
        if isinstance(module, (nn.Embedding, nn.EmbeddingBag))
        for parameter in module.parameters(recurse=False)
    }
    grouped: defaultdict[tuple[bool, float, float], list[nn.Parameter]] = defaultdict(list)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        uses_muon = (
            config.name == "muon"
            and parameter.ndim == 2
            and parameter not in embeddings
            and not ADAMW_ONLY_NAMES.search(name)
        )
        decay = 0.0 if parameter.ndim < 2 or name.endswith("bias") else config.weight_decay
        grouped[uses_muon, decay, config.lr * lr_scale(name)].append(parameter)
    if not grouped:
        raise ValueError(
            "the model has no trainable parameters: unfreeze some in its config or only evaluate it"
        )
    optimizers = []
    for muon, factory in ((True, partial(Muon, adjust_lr_fn="match_rms_adamw")), (False, AdamW)):
        groups = [
            {"params": parameters, "lr": lr, "base_lr": lr, "weight_decay": decay}
            for (uses_muon, decay, lr), parameters in grouped.items()
            if uses_muon is muon
        ]
        if groups:
            optimizers.append(factory(groups))
    return optimizers


def learning_rate_factor(schedule: ScheduleConfig, step: int, total: int) -> float:
    warmup = round(total * schedule.warmup)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step + 1 - warmup) / (total - warmup)
    cosine = (1 + math.cos(math.pi * progress)) / 2
    return schedule.final_ratio + (1 - schedule.final_ratio) * cosine


def set_learning_rate(optimizers: list[Optimizer], factor: float) -> None:
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor


@torch.no_grad()
def update_average(average: nn.Module, model: nn.Module, decay: float) -> None:
    targets = chain(average.parameters(), average.buffers())
    sources = chain(model.parameters(), model.buffers())
    for target, source in zip(targets, sources, strict=True):
        if target.is_floating_point():
            target.lerp_(source, 1 - decay)
        else:
            target.copy_(source)
