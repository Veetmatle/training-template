from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, PositiveFloat, PositiveInt

from tasks.ocr.lines.config import PpOcrConfig
from tasks.vision import ImageRecord
from trainkit.contract import Task, TaskConfig
from trainkit.records import DataConfig, Record
from trainkit.schema import Config


class PageRecord(ImageRecord):
    text: str


class LoraSettings(Config):
    rank: PositiveInt = 16
    alpha: PositiveInt = 32
    vision: bool = False


class VlmConfig(Config):
    name: Literal["vlm"] = "vlm"
    checkpoint: str = "lightonai/LightOnOCR-2-1B-base"
    instruction: str = ""
    max_image_side: PositiveInt = 1540
    max_target_tokens: PositiveInt = 4096
    lora: LoraSettings | None = LoraSettings()
    gradient_checkpointing: bool = True

    def build(self, data: DataConfig) -> Task[Any, Any, Any]:
        from tasks.ocr.pages.vlm import VlmPagesTask

        return VlmPagesTask(data, self)


class PipelineConfig(Config):
    name: Literal["pipeline"] = "pipeline"
    detector: str = "PaddlePaddle/PP-OCRv6_medium_det_safetensors"
    recognizer: str = PpOcrConfig().checkpoint
    pixel_threshold: float = Field(0.2, gt=0, lt=1)
    box_threshold: float = Field(0.45, gt=0, lt=1)
    unclip_ratio: PositiveFloat = 1.4

    def build(self, data: DataConfig) -> Task[Any, Any, Any]:
        from tasks.ocr.pages.pipeline import PipelinePagesTask

        return PipelinePagesTask(data, self)


class RapidOcrConfig(Config):
    name: Literal["rapidocr"] = "rapidocr"

    def build(self, data: DataConfig) -> Task[Any, Any, Any]:
        from tasks.ocr.pages.rapid import RapidOcrPagesTask

        return RapidOcrPagesTask(data)


class OcrPagesConfig(TaskConfig):
    name: Literal["ocr_pages"] = "ocr_pages"
    record_type: ClassVar[type[Record]] = PageRecord
    data: DataConfig
    model: Annotated[VlmConfig | PipelineConfig | RapidOcrConfig, Field(discriminator="name")] = (
        VlmConfig()
    )

    def build(self) -> Task[Any, Any, Any]:
        return self.model.build(self.data)
