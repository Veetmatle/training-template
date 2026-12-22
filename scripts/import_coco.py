import argparse
import json
import os
from collections import defaultdict
from math import cos, radians, sin
from pathlib import Path
from typing import Any

from dataset_import import import_parser, run_import

from trainkit.contract import TaskConfig
from trainkit.records import Record

SECTIONS = ("images", "annotations", "categories")


def corners(annotation: dict[str, Any], image: dict[str, Any]) -> tuple[float, ...]:
    left, top, width, height = annotation["bbox"]
    angle = radians(annotation.get("attributes", {}).get("rotation", 0))
    across = abs(width * cos(angle)) + abs(height * sin(angle))
    down = abs(width * sin(angle)) + abs(height * cos(angle))
    left, top = left + (width - across) / 2, top + (height - down) / 2
    right, bottom = min(left + across, image["width"]), min(top + down, image["height"])
    return max(left, 0), max(top, 0), right, bottom


def convert(arguments: argparse.Namespace, task: TaskConfig) -> list[Record]:
    coco = json.loads(arguments.annotations.read_text(encoding="utf-8"))
    if missing := [section for section in SECTIONS if section not in coco]:
        raise ValueError(f"{arguments.annotations} is not a COCO file: it has no {missing}")
    names = {category["id"]: category["name"] for category in coco["categories"]}
    objects = defaultdict(list)
    for annotation in coco["annotations"]:
        if not annotation.get("iscrowd"):
            objects[annotation["image_id"]].append(annotation)
    if crowds := len(coco["annotations"]) - sum(map(len, objects.values())):
        print(f"skipped {crowds} crowd annotations (CVAT writes brush masks as crowds)")
    shared = os.path.commonpath([Path(image["file_name"]).parent for image in coco["images"]])
    records = []
    for image in coco["images"]:
        path = Path(image["file_name"])
        found = objects[image["id"]]
        fields = {
            "id": path.as_posix(),
            "group": path.relative_to(shared).parts[0],
            "image": path,
            "boxes": [corners(annotation, image) for annotation in found],
            "labels": [names[annotation["category_id"]] for annotation in found],
        }
        records.append(task.record_type.model_validate(fields))
    return records


def main() -> None:
    parser = import_parser("convert a COCO annotation file into the dataset of a detection config")
    parser.add_argument(
        "annotations", type=Path, help="its file_name paths are relative to task.data.root"
    )
    run_import(parser, convert)


if __name__ == "__main__":
    main()
