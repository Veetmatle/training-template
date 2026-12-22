from typing import Annotated

from pydantic import Field

from tasks.classification.config import ClassificationConfig
from tasks.detection.config import DetectionConfig
from tasks.embedding.config import EmbeddingConfig
from tasks.ocr.lines.config import OcrLinesConfig
from tasks.ocr.pages.config import OcrPagesConfig
from trainkit import cli
from trainkit.config import RunConfig

type AnyTaskConfig = Annotated[
    ClassificationConfig | DetectionConfig | EmbeddingConfig | OcrLinesConfig | OcrPagesConfig,
    Field(discriminator="name"),
]

AnyRunConfig = RunConfig[AnyTaskConfig]


def main() -> None:
    cli.main(AnyRunConfig)
