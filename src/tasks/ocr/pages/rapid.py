from typing import cast

from PIL import Image
from rapidocr import RapidOCR
from rapidocr.utils.output import RapidOCROutput

from tasks.ocr.pages.evaluate_only import EvaluateOnlyPagesTask, LineReader
from tasks.ocr.pages.layout import Quad


class RapidReader(LineReader):
    def __init__(self) -> None:
        super().__init__()
        self.engine = RapidOCR(params={"Global.log_level": "warning"})

    def read_lines(self, image: Image.Image) -> tuple[list[Quad], list[str]]:
        found = cast(RapidOCROutput, self.engine(image))
        if found.boxes is None or found.txts is None:
            return [], []
        return found.boxes.tolist(), list(found.txts)


class RapidOcrPagesTask(EvaluateOnlyPagesTask[RapidReader]):
    def build_model(self) -> RapidReader:
        return RapidReader()
