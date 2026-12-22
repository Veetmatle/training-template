import re
from base64 import b64encode
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from html import escape
from io import BytesIO
from pathlib import Path
from string import Template
from typing import Any

from PIL import Image

PAGE = Template((Path(__file__).parent / "page.html").read_text(encoding="utf-8"))
TOKEN = re.compile(r"\s+|\w+|[^\w\s]")
ALIKE = 0.5
LONGEST_SIDE = 1400
LABELS_PER_SIDE = 40


@dataclass(frozen=True, slots=True)
class Answer:
    source: str
    note: str
    value: Any


def render_page(title: str, body: str) -> str:
    return PAGE.substitute(title=escape(title), body=body)


def render_table(rows: Sequence[Sequence[str]]) -> str:
    header, *body = rows
    names = "".join(f"<th>{escape(name)}</th>" for name in header)
    lines = "".join(
        f"<tr><th>{escape(label)}</th>{''.join(f'<td>{escape(cell)}</td>' for cell in cells)}</tr>"
        for label, *cells in body
    )
    return f'<div class="scores"><table><tr>{names}</tr>{lines}</table></div>'


def render_example(
    key: str, name: str, image: Image.Image | None, expected: Any, answers: Sequence[Answer]
) -> str:
    sheet = ""
    if image is not None:
        picture = f'<image id="{key}" href="{_embedded(image)}" {_size(image)}/>'
        sheet = f'<div class="sheet">{_drawing(image, picture, expected, "expected")}</div>'
    readings = ""
    if expected is not None and not _has_boxes(expected):
        readings = _reading("Expected", "", f"<p>{escape(str(expected))}</p>")
    for answer in answers:
        if image is not None and _has_boxes(answer.value):
            kind = "expected" if expected is None else "found"
            content = _drawing(image, f'<use href="#{key}"/>', answer.value, kind)
        elif isinstance(expected, str):
            content = f"<p>{''.join(marked(expected, str(answer.value)))}</p>"
        else:
            content = f"<p>{escape(str(answer.value))}</p>"
        readings += _reading(answer.source, answer.note, content)
    return (
        f'<article><h2>{escape(name)}</h2>{sheet}<div class="readings">{readings}</div></article>'
    )


def marked(expected: Sequence[str], predicted: Sequence[str]) -> Iterator[str]:
    if isinstance(expected, str) and isinstance(predicted, str):
        expected, predicted = TOKEN.findall(expected), TOKEN.findall(predicted)
    matcher = SequenceMatcher(None, _keys(expected), _keys(predicted), autojunk=False)
    for change, start, end, first, last in matcher.get_opcodes():
        wanted, found = "".join(expected[start:end]), "".join(predicted[first:last])
        if change == "equal":
            yield escape(found)
        elif SequenceMatcher(None, wanted, found, autojunk=False).ratio() >= ALIKE:
            yield from marked(list(wanted), list(found))
        else:
            yield f"<del>{escape(found)}</del>" if found else ""
            yield f"<ins>{escape(wanted)}</ins>" if wanted else ""


def _keys(parts: Sequence[str]) -> list[str]:
    return [" " if part.isspace() else part for part in parts]


def _has_boxes(value: Any) -> bool:
    return isinstance(value, Mapping) and "boxes" in value


def _reading(source: str, note: str, content: str) -> str:
    return f"<section><h3>{escape(source)} <small>{escape(note)}</small></h3>{content}</section>"


def _size(image: Image.Image) -> str:
    return f'width="{image.width}" height="{image.height}"'


def _embedded(image: Image.Image) -> str:
    small = image.convert("RGB")
    small.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
    buffer = BytesIO()
    small.save(buffer, "JPEG", quality=80)
    return f"data:image/jpeg;base64,{b64encode(buffer.getvalue()).decode()}"


def _drawing(image: Image.Image, picture: str, value: Any, kind: str) -> str:
    boxes = ""
    letters = max(image.size) / LABELS_PER_SIDE
    if _has_boxes(value):
        for (left, top, right, bottom), label in zip(value["boxes"], value["labels"], strict=True):
            boxes += (
                f'<rect x="{left}" y="{top}" width="{right - left}" height="{bottom - top}"/>'
                f'<text x="{left}" y="{max(top - letters / 3, letters)}">{escape(label)}</text>'
            )
    return (
        f'<svg class="{kind}" viewBox="0 0 {image.width} {image.height}" role="img" '
        f'aria-label="The image" font-size="{letters:.1f}">'
        f"{picture}{boxes}</svg>"
    )
