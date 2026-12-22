import random
import string
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tasks.ocr import POLISH_DIACRITICS
from tasks.ocr.lines.charset import Charset
from tasks.ocr.text import normalize_text

FONT_SUFFIXES = {".ttf", ".otf", ".ttc"}
UNMAPPED_CHARACTER = "\U0010ffff"


def glyph(font: ImageFont.FreeTypeFont, character: str) -> bytes:
    canvas = Image.new("L", (64, 64))
    ImageDraw.Draw(canvas).text((8, 8), character, font=font, fill=255)
    return canvas.tobytes()


def drawable_characters(path: Path, characters: str) -> frozenset[str]:
    try:
        font = ImageFont.truetype(path, 32)
    except OSError:
        return frozenset()
    missing = glyph(font, UNMAPPED_CHARACTER)
    return frozenset(
        character
        for character in characters
        if character.isspace() or glyph(font, character) != missing
    )


def font_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.suffix.lower() in FONT_SUFFIXES)


def usable_fonts(directory: Path, charset: Charset) -> dict[Path, frozenset[str]]:
    basics = string.ascii_letters + string.digits + POLISH_DIACRITICS
    required = set(charset.characters) & set(basics)
    fonts = {path: drawable_characters(path, charset.characters) for path in font_files(directory)}
    usable = {
        path: drawable for path, drawable in fonts.items() if drawable and required <= drawable
    }
    if not usable:
        raise ValueError(
            f"none of the {len(fonts)} fonts in {directory} draws all of "
            f"{''.join(sorted(required))!r}; add .ttf or .otf fonts that do"
        )
    return usable


def corpus_lines(path: Path, charset: Charset) -> list[str]:
    normalized = map(normalize_text, path.read_text(encoding="utf-8").splitlines())
    lines = [line for line in normalized if line and not charset.unknown(line)]
    if not lines:
        raise ValueError(f"{path} has no line written only with charset characters")
    return lines


def random_code() -> str:
    letters = "".join(random.choices(string.ascii_uppercase, k=random.randint(1, 4)))
    digits = "".join(random.choices(string.digits, k=random.randint(2, 8)))
    return letters + random.choice("-/ ") + digits


def random_date() -> str:
    day = date(1950, 1, 1) + timedelta(days=random.randrange(36_500))
    return day.strftime(random.choice(["%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"]))


def random_amount() -> str:
    value = random.uniform(0, 10 ** random.randint(1, 6))
    amount = f"{value:,.2f}".replace(",", " ").replace(".", ",")
    return random.choice([amount, f"{amount} zł", f"{amount} PLN", f"€{amount}"])


def render(
    text: str, font: ImageFont.FreeTypeFont, aspect: float, above: int, below: int
) -> Image.Image:
    left, top, right, bottom = font.getbbox(text)
    top, bottom = min(top, 0), max(bottom, sum(font.getmetrics()))
    height = int(bottom - top) + above + below
    width = max(round(aspect * height), int(right - left) + 2)
    before = random.randint(1, min(width - int(right - left) - 1, height // 3))
    paper = tuple(random.randint(180, 255) for _ in range(3))
    ink = tuple(random.randint(0, 90) for _ in range(3))
    if random.random() < 0.1:
        paper, ink = ink, paper
    image = Image.new("RGB", (width, height), paper)
    ImageDraw.Draw(image).text((before - left, above - top), text, font=font, fill=ink)
    return image


class Synthesizer:
    def __init__(self, fonts: Path, corpus: Path, charset: Charset) -> None:
        self.fonts = usable_fonts(fonts, charset)
        self.lines = corpus_lines(corpus, charset)

    def __call__(self, aspect: float) -> tuple[Image.Image, str]:
        opening = self.piece()
        complete = [path for path, drawable in self.fonts.items() if set(opening) <= drawable]
        path = random.choice(complete or list(self.fonts))
        size = random.randint(24, 64)
        font = ImageFont.truetype(path, size)
        above, below = (random.randint(0, size // 6) for _ in range(2))
        height = sum(font.getmetrics()) + above + below
        text = self.fill(opening, font, self.fonts[path], (aspect - 0.25) * height)
        return render(text, font, aspect, above, below), text

    def fill(
        self, text: str, font: ImageFont.FreeTypeFont, drawable: frozenset[str], room: float
    ) -> str:
        while font.getlength(text) < room:
            text = f"{text} {self.piece()}"
        text = normalize_text("".join(character for character in text if character in drawable))
        while len(text) > 1 and font.getlength(text) > room:
            text = text[:-1].rstrip()
        return text

    def piece(self) -> str:
        compose = random.choices(
            [self.phrase, random_code, random_date, random_amount], weights=[7, 1, 1, 1]
        )[0]
        return compose()

    def phrase(self) -> str:
        words = random.choice(self.lines).split()
        start = random.randrange(len(words))
        phrase = " ".join(words[start : start + random.randint(1, 8)])
        return phrase.upper() if random.random() < 0.1 else phrase
