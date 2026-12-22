from typing import Any, ClassVar, Literal

from pydantic import Field

from tasks.vision import ImageRecord, LabelledImageConfig
from trainkit.contract import Task
from trainkit.records import Record
from trainkit.schema import Config


class ClassificationRecord(ImageRecord):
    label: str


class TimmConfig(Config):
    checkpoint: str = "convnext_tiny.fb_in22k_ft_in1k"
    pretrained: bool = True


class ClassificationConfig(LabelledImageConfig):
    record_type: ClassVar[type[Record]] = ClassificationRecord
    name: Literal["classification"] = "classification"
    model: TimmConfig = TimmConfig()
    published_crop: bool = False
    min_crop_scale: float = Field(0.8, gt=0, le=1)
    trivial_augment: bool = True
    label_smoothing: float = Field(0.1, ge=0, lt=1)

    def build(self) -> Task[Any, Any, Any]:
        from tasks.classification.task import ClassificationTask

        return ClassificationTask(self)
