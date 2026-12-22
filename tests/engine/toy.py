import json
import os
import random
import signal
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import yaml
from pydantic import Field
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, normalize, pad

from trainkit import cli
from trainkit.config import RunConfig
from trainkit.contract import (
    Evaluator,
    Gather,
    Loss,
    Mistake,
    Objective,
    Prediction,
    Task,
    TaskConfig,
)
from trainkit.distributed import gather_with_gradient, rank
from trainkit.records import CARD_FILE, RECORDS_FILE, DatasetCard, Record, Split
from trainkit.schema import Config

KILL_AT_LOSS_CALL = "TOY_KILL_AT_LOSS_CALL"
SPLIT_SIZES = {Split.TRAIN: 28, Split.VAL: 7, Split.TEST: 5}
FEATURES = 4
loss_calls = count(1)


class ToyRecord(Record):
    length: int
    image: Path | None = None

    def content(self, root: Path) -> bytes:
        return (root / self.image).read_bytes() if self.image else self.id.encode()


class MlpModel(Config):
    name: Literal["mlp"] = "mlp"
    width: int = 16
    dropout: float = 0.0


class LinearModel(Config):
    name: Literal["linear"]


class ToyConfig(TaskConfig):
    record_type = ToyRecord
    output_fields = ("labels",)
    name: Literal["toy"]
    labels: tuple[str, ...] = ("a", "b")
    model: Annotated[MlpModel | LinearModel, Field(discriminator="name")]
    contrastive: bool = False
    disconnected: bool = False
    frozen: tuple[str, ...] = ()

    def build(self) -> "ToyTask":
        return ToyTask(self)


ToyRun = RunConfig[ToyConfig]


@dataclass(frozen=True, slots=True)
class Batch:
    inputs: Tensor
    targets: Tensor
    mask: Tensor


class ToySamples:
    def __init__(self, records: list[ToyRecord], augment: bool) -> None:
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        record = self.records[index]
        content = torch.Generator().manual_seed(int(record.id))
        inputs = torch.randn(record.length, FEATURES, generator=content)
        targets = inputs.sum(-1)
        if self.augment:
            noise = torch.randn_like(inputs) + random.random() + float(np.random.rand())
            inputs = inputs + 0.05 * noise
        return inputs, targets


class ToyModel(nn.Module):
    def __init__(self, config: ToyConfig) -> None:
        super().__init__()
        self.body: nn.Module = nn.Identity()
        width = FEATURES
        if config.model.name == "mlp":
            width = config.model.width
            self.body = nn.Sequential(
                nn.Linear(FEATURES, width), nn.GELU(), nn.Dropout(config.model.dropout)
            )
        self.head = nn.Linear(width, 1)
        self.tied_head = self.head
        self.unused = nn.Linear(2, 2) if config.disconnected else None
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(not name.startswith(config.frozen))

    def forward(self, inputs: Tensor) -> Tensor:
        return self.head(self.body(inputs)).squeeze(-1)

    def embed(self, inputs: Tensor, mask: Tensor) -> Tensor:
        features = self.body(inputs)
        joined = torch.cat([features, self.head(features)], dim=-1)
        return normalize((joined * mask[..., None]).sum(1) / mask.sum(1, keepdim=True), dim=-1)


class ToyEvaluator(Evaluator[ToyModel, Batch]):
    def __init__(self) -> None:
        self.rows: list[tuple[float, float]] = []

    def update(self, model: ToyModel, batch: Batch) -> None:
        errors = ((model(batch.inputs) - batch.targets).square() * batch.mask).sum(1)
        self.rows += zip(errors.tolist(), batch.mask.sum(1).tolist(), strict=True)

    def compute(self, gather: Gather) -> dict[str, float]:
        rows = gather(self.rows)
        errors, positions = zip(*rows, strict=True)
        return {"mse": sum(errors) / sum(positions), "samples": len(rows)}

    def mistakes(self) -> list[Mistake]:
        return [Mistake(error / length, length, error) for error, length in self.rows]

    def tallies(self) -> list[tuple[float, float]]:
        return self.rows


class ToyTask(Task[tuple[Tensor, Tensor], Batch, ToyModel]):
    objective = Objective("mse", maximize=False, memorized=0.1)

    def __init__(self, config: ToyConfig) -> None:
        self.config = config

    def build_model(self) -> ToyModel:
        return ToyModel(self.config)

    def samples(self, split: Split) -> ToySamples:
        records = self.config.data.load(ToyRecord, split)
        return ToySamples(records, augment=split is Split.TRAIN)

    def lengths(self, split: Split) -> list[int]:
        return [record.length for record in self.config.data.load(ToyRecord, split)]

    def collate(self, samples: Sequence[tuple[Tensor, Tensor]]) -> Batch:
        longest = max(len(targets) for _, targets in samples)
        return Batch(
            torch.stack([pad(inputs, (0, 0, 0, longest - len(inputs))) for inputs, _ in samples]),
            torch.stack([pad(targets, (0, longest - len(targets))) for _, targets in samples]),
            torch.stack([torch.arange(longest) < len(targets) for _, targets in samples]),
        )

    def loss(self, model: ToyModel, batch: Batch) -> Loss:
        if next(loss_calls) == int(os.environ.get(KILL_AT_LOSS_CALL, 0)):
            os.kill(os.getpid(), signal.SIGKILL)
        if self.config.contrastive:
            queries = model.embed(batch.inputs, batch.mask)
            keys = gather_with_gradient(model.embed(batch.inputs.flip(-1), batch.mask))
            positives = torch.arange(len(queries)) + rank() * len(queries)
            total = cross_entropy(queries @ keys.T * 10, positives, reduction="sum")
            return Loss(total, len(queries))
        errors = (model(batch.inputs) - batch.targets) * batch.mask
        return Loss(errors.square().sum(), int(batch.mask.sum()), {"absolute": errors.abs().sum()})

    def unlabelled(self, images: Sequence[Path]) -> list[tuple[Tensor, Tensor]]:
        sizes = (path.stat().st_size for path in images)
        return [(torch.ones(size, FEATURES), torch.zeros(size)) for size in sizes]

    def predict(self, model: ToyModel, batch: Batch) -> list[Prediction]:
        lengths = batch.mask.sum(1).tolist()
        return [Prediction({"length": length}, 1 / length) for length in lengths]

    def evaluator(self) -> ToyEvaluator:
        return ToyEvaluator()

    def export(self, model: ToyModel, directory: Path) -> None:
        torch.save(model.state_dict(), directory / "model.pt")


def write_project(root: Path) -> Path:
    splits = [split for split, size in SPLIT_SIZES.items() for _ in range(size)]
    records = [
        {"id": str(number), "group": str(number), "split": split, "length": 1 + number * 7 % 6}
        for number, split in enumerate(splits)
    ]
    lines = "".join(json.dumps(record) + "\n" for record in records)
    (root / RECORDS_FILE).write_text(lines, encoding="utf-8")
    card = DatasetCard(name="toy", licence="CC0-1.0", origin="generated")
    (root / CARD_FILE).write_text(card.model_dump_json(), encoding="utf-8")
    config = {
        "name": "toy",
        "task": {"name": "toy", "data": {"root": str(root)}, "model": {"name": "mlp"}},
        "optimizer": {"lr": 0.02},
        "loop": {"steps": 6, "batch_size": 8, "evaluate_every": 4, "log_every": 2},
        "runtime": {"device": "cpu", "workers": 0},
        "checkpoint": {"every": 3},
    }
    path = root / "toy.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


if __name__ == "__main__":
    cli.main(ToyRun)
