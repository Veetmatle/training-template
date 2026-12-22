from typing import cast

from PIL import Image
from rapidocr import RapidOCR
from rapidocr.utils.output import RapidOCROutput

from tasks.ocr.pages.evaluate_only import EvaluateOnlyPagesTask, LineReader, ReadLine


class RapidReader(LineReader):
    def __init__(self) -> None:
        super().__init__()
        self.engine = RapidOCR(params={"Global.log_level": "warning"})

    def read_lines(self, image: Image.Image) -> list[ReadLine]:
        found = cast(RapidOCROutput, self.engine(image))
        if found.boxes is None or found.txts is None or found.scores is None:
            return []
        lines = zip(found.boxes.tolist(), found.txts, found.scores, strict=True)
        return [ReadLine(quad, text, float(score)) for quad, text, score in lines]


class RapidOcrPagesTask(EvaluateOnlyPagesTask[RapidReader]):
    def build_model(self) -> RapidReader:
        return RapidReader()
