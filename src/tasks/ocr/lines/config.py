from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import Field, field_validator, model_validator

from tasks.ocr.lines.charset import DEFAULT_CHARSET, Charset
from tasks.ocr.lines.models.base import Recognizer
from tasks.ocr.lines.transforms import WIDTH_STEP
from tasks.ocr.records import TranscribedRecord
from trainkit.contract import Task, TaskConfig
from trainkit.records import DataConfig, Record
from trainkit.schema import Config

PPOCR_HEIGHT = 48


class CrnnConfig(Config):
    name: Literal["crnn"] = "crnn"
    channels: int = Field(64, ge=1)
    hidden: int = Field(256, ge=1)

    stride: ClassVar[int] = 4
    padded_width: ClassVar[int] = 0

    def build(self, charset: Charset, height: int) -> Recognizer:
        from tasks.ocr.lines.models.crnn import Crnn

        return Crnn(charset.classes, height, self.channels, self.hidden)


class SvtrConfig(Config):
    name: Literal["svtr"] = "svtr"
    size: Literal["tiny", "small", "base"] = "tiny"
    drop_path: float = Field(0.1, ge=0, lt=1)

    stride: ClassVar[int] = 4
    padded_width: ClassVar[int] = 0

    def build(self, charset: Charset, height: int) -> Recognizer:
        from tasks.ocr.lines.models.svtr import SIZES, Svtr

        return Svtr(charset.classes, SIZES[self.size], self.drop_path)


class PpOcrConfig(Config):
    name: Literal["ppocr"] = "ppocr"
    checkpoint: str = "PaddlePaddle/latin_PP-OCRv5_mobile_rec_safetensors"
    frozen_batch_norm: bool = True

    stride: ClassVar[int] = 8
    padded_width: ClassVar[int] = 320

    def build(self, charset: Charset, height: int) -> Recognizer:
        from tasks.ocr.lines.models.ppocr import load_ppocr

        return load_ppocr(self.checkpoint, charset, self.frozen_batch_norm)


class SyntheticConfig(Config):
    fonts: Path
    corpus: Path
    share: float = Field(0.5, gt=0, lt=1)


class OcrLinesConfig(TaskConfig):
    name: Literal["ocr_lines"] = "ocr_lines"
    record_type: ClassVar[type[Record]] = TranscribedRecord
    output_fields: ClassVar[tuple[str, ...]] = ("charset",)
    data: DataConfig
    model: Annotated[CrnnConfig | SvtrConfig | PpOcrConfig, Field(discriminator="name")] = (
        PpOcrConfig()
    )
    charset: str = DEFAULT_CHARSET
    height: int = Field(PPOCR_HEIGHT, ge=16, multiple_of=16)
    max_width: int = Field(1600, ge=WIDTH_STEP, multiple_of=WIDTH_STEP)
    augment: float = Field(0.4, ge=0, le=1)
    synthetic: SyntheticConfig | None = None

    @field_validator("charset")
    @classmethod
    def check_charset(cls, charset: str) -> str:
        repeated = sorted({character for character in charset if charset.count(character) > 1})
        if repeated:
            raise ValueError(f"charset lists these characters more than once: {repeated}")
        return charset

    @model_validator(mode="after")
    def check_height(self) -> Self:
        if isinstance(self.model, PpOcrConfig) and self.height != PPOCR_HEIGHT:
            raise ValueError(f"ppocr recognisers read {PPOCR_HEIGHT} px lines: set height to it")
        return self

    def extra_data_files(self) -> Sequence[Path]:
        if self.synthetic is None:
            return ()
        from tasks.ocr.lines.synthetic import font_files

        return self.synthetic.corpus, *font_files(self.synthetic.fonts)

    def build(self) -> Task[Any, Any, Any]:
        from tasks.ocr.lines.task import OcrLinesTask

        return OcrLinesTask(self)
