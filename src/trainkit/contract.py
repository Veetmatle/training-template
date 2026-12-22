from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

from torch import Tensor, nn

from trainkit.records import DataConfig, Record, Scan, Split
from trainkit.schema import Config


@dataclass(frozen=True, slots=True)
class Loss:
    summed: Tensor
    count: int
    parts: Mapping[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Objective:
    metric: str
    maximize: bool
    memorized: float


class Samples[S](Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> S: ...


class Gather(Protocol):
    def __call__[T](self, items: list[T], /) -> list[T]: ...


@dataclass(frozen=True, slots=True)
class Mistake:
    error: float
    expected: Any
    predicted: Any


@dataclass(frozen=True, slots=True)
class Prediction:
    fields: Mapping[str, Any]
    confidence: float | None = None


class Evaluator[M: nn.Module, B](ABC):
    @abstractmethod
    def update(self, model: M, batch: B) -> None: ...

    @abstractmethod
    def compute(self, gather: Gather) -> dict[str, float]: ...

    def mistakes(self) -> Sequence[Mistake]:
        return ()

    def tallies(self) -> Sequence[tuple[float, float]]:
        return [(mistake.error, 1.0) for mistake in self.mistakes()]


class Task[S, B, M: nn.Module](ABC):
    objective: ClassVar[Objective]
    batch_coupled: ClassVar[bool] = False
    trainable: ClassVar[bool] = True
    halve_frozen: ClassVar[bool] = False

    @abstractmethod
    def build_model(self) -> M: ...

    @abstractmethod
    def samples(self, split: Split) -> Samples[S]: ...

    @abstractmethod
    def collate(self, samples: Sequence[S]) -> B: ...

    @abstractmethod
    def loss(self, model: M, batch: B) -> Loss: ...

    @abstractmethod
    def evaluator(self) -> Evaluator[M, B]: ...

    @abstractmethod
    def export(self, model: M, directory: Path) -> None: ...

    def lengths(self, split: Split) -> Sequence[int] | None:
        return None

    def lr_scale(self, parameter: str) -> float:
        return 1.0

    def problems(self, split: Split) -> Iterator[str]:
        return iter(())

    def unlabelled(self, images: Sequence[Path]) -> Samples[S]:
        raise ValueError(f"{type(self).__name__} cannot label new images")

    def predict(self, model: M, batch: B) -> Sequence[Prediction]:
        raise ValueError(f"{type(self).__name__} cannot label new images")


class TaskConfig(Config, ABC):
    record_type: ClassVar[type[Record]]
    output_fields: ClassVar[tuple[str, ...]] = ()
    data: DataConfig

    def extra_data_files(self) -> Sequence[Path]:
        return ()

    def scan(self) -> Scan:
        return self.data.scan(self.record_type, self.extra_data_files())

    @abstractmethod
    def build(self) -> Task[Any, Any, Any]: ...
