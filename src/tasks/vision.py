import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from pydantic import Field, field_validator

from trainkit.contract import TaskConfig
from trainkit.images import open_image
from trainkit.records import Record, Split


class ImageRecord(Record):
    image: Path

    def content(self, root: Path) -> bytes:
        return (root / self.image).read_bytes()

    def picture(self, root: Path) -> Image.Image:
        return open_image(root / self.image)


@dataclass(frozen=True, slots=True)
class RecordSamples[R, S]:
    records: Sequence[R]
    load: Callable[[R], S]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> S:
        return self.load(self.records[index])


class LabelledImageConfig(TaskConfig):
    classes: tuple[str, ...] = Field(min_length=1)
    horizontal_flip: bool = False
    backbone_lr_scale: float = Field(0.1, ge=0)

    @field_validator("classes")
    @classmethod
    def distinct(cls, classes: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(classes)) != len(classes):
            raise ValueError("every class must be listed once")
        return classes


def unknown_labels(labels: Iterable[str], classes: Sequence[str], split: Split) -> Iterator[str]:
    if unknown := sorted(set(labels) - set(classes)):
        yield (
            f"the {split} split has labels missing from task.classes: "
            f"{json.dumps(unknown, ensure_ascii=False)}; add them there or fix the records"
        )


def label_problems(labels: Iterable[str], classes: Sequence[str], split: Split) -> Iterator[str]:
    found = set(labels)
    yield from unknown_labels(found, classes, split)
    if split is Split.TRAIN and (unseen := [name for name in classes if name not in found]):
        yield (
            f"classes without training examples: {json.dumps(unseen, ensure_ascii=False)}; "
            "add examples or remove them from task.classes"
        )


def class_indices(labels: Iterable[str], classes: Sequence[str], split: Split) -> dict[str, int]:
    if problems := list(unknown_labels(labels, classes, split)):
        raise ValueError(problems[0])
    return {name: index for index, name in enumerate(classes)}
