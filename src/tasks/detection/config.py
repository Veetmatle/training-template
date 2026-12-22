from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import Field, model_validator

from tasks.vision import ImageRecord, LabelledImageConfig
from trainkit.contract import Task
from trainkit.records import Record
from trainkit.schema import Config

type Box = tuple[float, float, float, float]
type Side = Annotated[int, Field(gt=0, multiple_of=32)]


class DetectionRecord(ImageRecord):
    boxes: tuple[Box, ...]
    labels: tuple[str, ...]

    @model_validator(mode="after")
    def check_lengths(self) -> Self:
        if len(self.boxes) != len(self.labels):
            raise ValueError(
                f"record {self.id!r} has {len(self.boxes)} boxes but {len(self.labels)} labels"
            )
        return self


class DetectorConfig(Config):
    checkpoint: str = "ustc-community/dfine-small-coco"
    pretrained: bool = True


class DetectionConfig(LabelledImageConfig):
    record_type: ClassVar[type[Record]] = DetectionRecord
    name: Literal["detection"] = "detection"
    model: DetectorConfig = DetectorConfig()
    image_size: tuple[Side, Side] = (640, 640)
    augment: bool = True
    score_threshold: float = Field(0.5, ge=0, le=1)

    def build(self) -> Task[Any, Any, Any]:
        from tasks.detection.task import DetectionTask

        return DetectionTask(self)
