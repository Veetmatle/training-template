from collections.abc import Generator, Sequence
from pathlib import Path
from typing import Protocol

from PIL import ExifTags, Image

from tasks.vision import ImageRecord
from trainkit.records import Split


class Transcription(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def image(self) -> Path: ...

    @property
    def text(self) -> str: ...


def unlabelled_records[R: ImageRecord](record_type: type[R], images: Sequence[Path]) -> list[R]:
    return [
        record_type.model_validate({"id": str(path), "group": str(path), "image": path, "text": ""})
        for path in images
    ]


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as source:
        width, height = source.size
        orientation = Image.Image.getexif(source).get(ExifTags.Base.Orientation, 1)
    return (height, width) if orientation >= 5 else (width, height)


def transcription_problems[R: Transcription](
    records: Sequence[R], root: Path, split: Split
) -> Generator[str, None, list[tuple[R, tuple[int, int]]]]:
    if empty := [record.id for record in records if not record.text]:
        yield f"{split}: {len(empty)} records have empty text, for example {empty[0]!r}"
    readable = []
    for record in records:
        try:
            readable.append((record, image_size(root / record.image)))
        except OSError as error:
            yield f"{split}: record {record.id!r} is not a readable image: {error}"
    return readable
