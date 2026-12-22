import unicodedata
from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True, slots=True)
class Page:
    image: Image.Image
    text: str
    source: str
    group: str


@dataclass(frozen=True, slots=True)
class PageBatch:
    texts: tuple[str, ...]
    sources: tuple[str, ...]
    groups: tuple[str, ...]


def canonical_transcription(text: str) -> str:
    return unicodedata.normalize("NFC", "\n".join(text.splitlines())).strip()
