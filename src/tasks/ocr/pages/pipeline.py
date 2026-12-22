from collections.abc import Sequence
from itertools import batched
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from tasks.hub import split_revision
from tasks.ocr.lines.charset import Charset
from tasks.ocr.lines.config import OcrLinesConfig, PpOcrConfig
from tasks.ocr.lines.data import pad_lines
from tasks.ocr.lines.transforms import LineTransform
from tasks.ocr.pages.config import PipelineConfig
from tasks.ocr.pages.evaluate_only import EvaluateOnlyPagesTask, LineReader, ReadLine
from tasks.ocr.pages.layout import Quad, crop_quad
from trainkit.checkpoint import CONFIG_FILE, load_best
from trainkit.config import RunConfig, load_config
from trainkit.records import DataConfig

MAX_BOXES = 3000
LINES_PER_BATCH = 32


def recognizer_setup(recognizer: str, data: DataConfig) -> tuple[OcrLinesConfig, Path | None]:
    run = Path(recognizer)
    if (run / CONFIG_FILE).is_file():
        return load_config(run / CONFIG_FILE, [], RunConfig[OcrLinesConfig]).task, run
    return OcrLinesConfig(data=data, model=PpOcrConfig(checkpoint=recognizer)), None


class PageReader(LineReader):
    def __init__(self, config: PipelineConfig, lines: OcrLinesConfig) -> None:
        super().__init__()
        self.config = config
        name, revision = split_revision(config.detector)
        self.detector = AutoModelForObjectDetection.from_pretrained(
            name, revision=revision, dtype=torch.float32
        )
        self.image_processor = AutoImageProcessor.from_pretrained(name, revision=revision)
        self.charset = Charset(lines.charset)
        self.recognizer = lines.model.build(self.charset, lines.height)
        self.line_transform = LineTransform(lines.height, lines.max_width, augment=0.0)
        self.padded_width = lines.model.padded_width

    def read_lines(self, image: Image.Image) -> list[ReadLine]:
        quads = self.detect(image)
        read = self.recognize([crop_quad(image, quad) for quad in quads])
        return [ReadLine(quad, *line) for quad, line in zip(quads, read, strict=True)]

    def detect(self, image: Image.Image) -> list[Quad]:
        inputs = self.image_processor(images=image, return_tensors="pt")
        device = next(self.detector.parameters()).device
        outputs = self.detector(pixel_values=inputs["pixel_values"].to(device))
        outputs.last_hidden_state = outputs.last_hidden_state.float()
        (found,) = self.image_processor.post_process_object_detection(
            outputs,
            threshold=self.config.pixel_threshold,
            box_threshold=self.config.box_threshold,
            unclip_ratio=self.config.unclip_ratio,
            max_candidates=MAX_BOXES,
            target_sizes=inputs["target_sizes"],
        )
        return found["boxes"].tolist()

    def recognize(self, crops: Sequence[Image.Image]) -> list[tuple[str, float]]:
        lines = [self.line_transform(crop) for crop in crops]
        device = next(self.recognizer.parameters()).device
        by_width = sorted(range(len(lines)), key=lambda index: lines[index].shape[-1])
        read = [("", 0.0)] * len(lines)
        for indices in batched(by_width, LINES_PER_BATCH):
            images, widths = pad_lines([lines[index] for index in indices], self.padded_width)
            found = self.charset.read(*self.recognizer(images.to(device), widths.to(device)))
            for index, line in zip(indices, found, strict=True):
                read[index] = line
        return read


class PipelinePagesTask(EvaluateOnlyPagesTask[PageReader]):
    def __init__(self, data: DataConfig, config: PipelineConfig) -> None:
        super().__init__(data)
        self.config = config

    def build_model(self) -> PageReader:
        lines, run = recognizer_setup(self.config.recognizer, self.data)
        reader = PageReader(self.config, lines)
        if run is not None:
            load_best(run, reader.recognizer, lines)
        return reader
