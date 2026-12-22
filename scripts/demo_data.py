import argparse
import json
import random
from collections.abc import Iterator
from itertools import product
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from trainkit.records import CARD_FILE, RECORDS_FILE, DatasetCard, Split

ROOT = Path("data/demo")
RECORDS_PER_GROUP = 4
SYSTEM_FONTS = (
    "DejaVuSans.ttf",
    "NotoSans-Regular.ttf",
    "LiberationSans-Regular.ttf",
    "Arial.ttf",
)
SHAPES = ("circle", "square", "triangle")
VOCABULARY = (
    "zażółć gęślą jaźń łódź źródło żółw mąka pięść słońce księga dzień wąż świt "
    "śnieg żaba ćma ołówek gałąź sól kość róża miód pióro łąka"
)
GOODS = ("rower", "stół", "fotel", "żagiel", "czajnik", "plecak")
COLOURS = ("żółty", "zielony", "biały", "czarny", "czerwony", "błękitny")
CITIES = ("Łódź", "Kraków", "Gdańsk", "Poznań", "Wrocław", "Rzeszów")

type Fields = dict[str, Any]


def polish_font(requested: Path | None) -> Path:
    from tasks.ocr import POLISH_DIACRITICS
    from tasks.ocr.lines.synthetic import drawable_characters

    for name in [requested] if requested else SYSTEM_FONTS:
        try:
            path = Path(str(ImageFont.truetype(name).path))
        except OSError:
            continue
        if set(POLISH_DIACRITICS) <= drawable_characters(path, POLISH_DIACRITICS):
            return path
    raise SystemExit(
        "error: found no font with Polish letters: install fonts-dejavu-core or pass --font"
    )


def save(image: Image.Image, directory: Path, number: int) -> str:
    name = f"images/{number:04d}.png"
    image.save(directory / name)
    return name


def canvas(width: int, height: int) -> Image.Image:
    return Image.new("RGB", (width, height), tuple(random.randint(190, 255) for _ in range(3)))


def draw_shape(image: Image.Image, shape: str, left: int, top: int, size: int) -> list[int]:
    right, bottom = left + size, top + size
    colour = tuple(random.randint(0, 150) for _ in range(3))
    draw = ImageDraw.Draw(image)
    if shape == "circle":
        draw.ellipse((left, top, right - 1, bottom - 1), fill=colour)
    elif shape == "square":
        draw.rectangle((left, top, right - 1, bottom - 1), fill=colour)
    else:
        draw.polygon([(left, bottom), (left + size // 2, top), (right, bottom)], fill=colour)
    return [left, top, right, bottom]


def phrase(shortest: int, longest: int) -> str:
    count = random.randint(shortest, longest)
    return " ".join(random.sample(VOCABULARY.split(), count))


def ocr_lines(directory: Path, font: Path) -> Iterator[Fields]:
    from tasks.ocr.lines.synthetic import render

    for number in range(640):
        text = phrase(1, 2)
        size = random.randint(24, 64)
        face = ImageFont.truetype(font, size)
        above, below = (random.randint(0, size // 6) for _ in range(2))
        height = sum(face.getmetrics()) + above + below
        aspect = (face.getlength(text) + random.randint(2, size)) / height
        image = render(text, face, aspect, above, below)
        yield {"image": save(image, directory, number), "text": text}


def ocr_pages(directory: Path, font: Path) -> Iterator[Fields]:
    face = ImageFont.truetype(font, 28)
    for number in range(32):
        lines = [phrase(2, 4) for _ in range(8)]
        page = canvas(640, 480)
        for row, line in enumerate(lines):
            ImageDraw.Draw(page).text((40, 30 + 52 * row), line, font=face, fill="black")
        yield {"image": save(page, directory, number), "text": "\n".join(lines)}


def classification(directory: Path) -> Iterator[Fields]:
    for number in range(480):
        shape = SHAPES[number % len(SHAPES)]
        image = canvas(160, 160)
        size = random.randint(50, 120)
        draw_shape(image, shape, random.randint(0, 160 - size), random.randint(0, 160 - size), size)
        yield {"image": save(image, directory, number), "label": shape}


def detection(directory: Path) -> Iterator[Fields]:
    for number in range(256):
        image = canvas(160, 160)
        boxes, labels = [], []
        for column, row in random.sample(list(product(range(2), repeat=2)), random.randint(1, 3)):
            size = random.randint(32, 72)
            left = 80 * column + random.randint(0, 80 - size)
            top = 80 * row + random.randint(0, 80 - size)
            labels.append(random.choice(SHAPES))
            boxes.append(draw_shape(image, labels[-1], left, top, size))
        yield {"image": save(image, directory, number), "boxes": boxes, "labels": labels}


def embedding() -> Iterator[Fields]:
    for goods, colour, city in random.sample(list(product(GOODS, COLOURS, CITIES)), 192):
        other = random.choice([name for name in COLOURS if name != colour])
        offer = f"Sprzedam {{}} {goods}, odbiór w mieście {city}."
        yield {
            "query": f"{goods} {colour} {city}",
            "positive": offer.format(colour),
            "negatives": [offer.format(other)],
        }


def generate(task: str, directory: Path, font: Path | None) -> Iterator[Fields]:
    match task:
        case "classification":
            return classification(directory)
        case "detection":
            return detection(directory)
        case "embedding":
            return embedding()
        case "ocr_lines":
            return ocr_lines(directory, polish_font(font))
        case _:
            return ocr_pages(directory, polish_font(font))


def write(directory: Path, records: Iterator[Fields]) -> int:
    lines = []
    for number, fields in enumerate(records):
        group = number // RECORDS_PER_GROUP
        split = {0: Split.VAL, 1: Split.TEST}.get(group % 8, Split.TRAIN)
        record = {"id": f"{number:04d}", "group": f"group-{group:03d}", "split": split, **fields}
        lines.append(json.dumps(record, ensure_ascii=False))
    (directory / RECORDS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    card = DatasetCard(
        name=f"demo-{directory.name}", licence="CC0-1.0", origin="generated by scripts/demo_data.py"
    )
    (directory / CARD_FILE).write_text(card.model_dump_json(indent=2), encoding="utf-8")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="generate a small offline dataset for a task")
    parser.add_argument(
        "task", choices=["classification", "detection", "embedding", "ocr_lines", "ocr_pages"]
    )
    parser.add_argument("--font", type=Path, help="font with Polish letters for the OCR tasks")
    arguments = parser.parse_args()
    random.seed(0)
    directory = ROOT / arguments.task
    (directory / "images").mkdir(parents=True, exist_ok=True)
    count = write(directory, generate(arguments.task, directory, arguments.font))
    print(f"wrote {count} records to {directory}")


if __name__ == "__main__":
    main()
