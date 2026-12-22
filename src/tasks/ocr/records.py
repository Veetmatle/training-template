from collections.abc import Generator, Sequence
from pathlib import Path

from PIL import ExifTags, Image

from tasks.vision import ImageRecord, decode_images
from trainkit.records import Split


class TranscribedRecord(ImageRecord):
    text: str


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as source:
        width, height = source.size
        orientation = Image.Image.getexif(source).get(ExifTags.Base.Orientation, 1)
    return (height, width) if orientation >= 5 else (width, height)


def transcription_problems(
    records: Sequence[TranscribedRecord], root: Path, split: Split
) -> Generator[str, None, list[tuple[TranscribedRecord, tuple[int, int]]]]:
    if empty := [record.id for record in records if not record.text]:
        yield f"{split}: {len(empty)} records have empty text, for example {empty[0]!r}"
    return (yield from decode_images(records, root))
