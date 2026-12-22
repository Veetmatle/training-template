import json
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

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


def unlabelled_records[R: ImageRecord](
    record_type: type[R], images: Sequence[Path], **fields: object
) -> list[R]:
    return [
        record_type.model_validate({"id": str(path), "group": str(path), "image": path, **fields})
        for path in images
    ]


def decode_images[R: ImageRecord](
    records: Sequence[R], root: Path
) -> Generator[str, None, list[tuple[R, tuple[int, int]]]]:
    def size_or_error(record: R) -> tuple[int, int] | OSError:
        try:
            return record.picture(root).size
        except OSError as error:
            return error

    decoded = []
    with ThreadPoolExecutor() as threads:
        for record, result in zip(records, threads.map(size_or_error, records), strict=True):
            if isinstance(result, OSError):
                yield f"record {record.id!r} is not a readable image: {result}"
            else:
                decoded.append((record, result))
    return decoded


@dataclass(frozen=True, slots=True)
class RecordSamples[R, S]:
    records: Sequence[R]
    load: Callable[[R], S]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> S:
        return self.load(self.records[index])


class LabelledImageConfig(TaskConfig):
    output_fields: ClassVar[tuple[str, ...]] = ("classes",)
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
    for problem in unknown_labels(labels, classes, split):
        raise ValueError(problem)
    return {name: index for index, name in enumerate(classes)}
