import argparse
from itertools import chain
from pathlib import Path

import torch
from dataset_import import dataset_parser, run, write_dataset

from tasks import AnyRunConfig
from tasks.ocr.pages.evaluate_only import LineReader
from tasks.ocr.pages.layout import crop_quad, reading_order
from tasks.ocr.records import TranscribedRecord
from trainkit.config import load_config
from trainkit.images import folder_images, open_image
from trainkit.records import require_no_records
from trainkit.runtime import session


def crop_lines(arguments: argparse.Namespace) -> None:
    require_no_records(arguments.output)
    config = load_config(arguments.config, [], AnyRunConfig)
    pages = folder_images(arguments.folder)
    _, reader = config.build()
    if not isinstance(reader, LineReader):
        raise ValueError(f"{arguments.config}: set task.model.name to pipeline or rapidocr")
    found: list[tuple[float, TranscribedRecord]] = []
    with session(config.runtime.device, config.runtime.deterministic) as device, torch.no_grad():
        reader.to(device).eval()
        for page in pages:
            image = open_image(arguments.folder / page)
            lines = reader.read_lines(image)
            order = chain.from_iterable(reading_order([line.quad for line in lines]))
            for number, line in enumerate(lines[index] for index in order):
                name = Path(f"{page.as_posix()}-{number:04}.png")
                (arguments.output / name).parent.mkdir(parents=True, exist_ok=True)
                crop_quad(image, line.quad).save(arguments.output / name)
                record = TranscribedRecord(
                    id=name.as_posix(), group=page.parts[0], image=name, text=line.text
                )
                found.append((line.confidence, record))
    found.sort(key=lambda item: item[0])
    write_dataset(arguments, arguments.output, [record for _, record in found])
    print("now correct the lines in its records.jsonl, the least certain come first")


def main() -> None:
    parser = dataset_parser(
        "cut the lines of page images into an ocr_lines dataset to correct by hand",
        "an ocr_pages config with pipeline or rapidocr",
    )
    parser.add_argument("folder", type=Path, help="page images, subfolders become groups")
    parser.add_argument("output", type=Path, help="directory of the new dataset")
    run(parser, crop_lines)


if __name__ == "__main__":
    main()
