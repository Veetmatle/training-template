import shlex
from pathlib import Path
from typing import Any

import torch

from trainkit.checkpoint import config_path
from trainkit.config import RunConfig
from trainkit.contract import Prediction
from trainkit.distributed import gather, rank, world_size
from trainkit.evaluate import load_target
from trainkit.images import folder_images
from trainkit.records import (
    CARD_FILE,
    RECORDS_FILE,
    require_no_records,
    write_records,
)
from trainkit.runtime import autocast, session, to_device
from trainkit.sampling import ordered_loader


def predict_folder(config: RunConfig[Any], target: Path, folder: Path) -> None:
    require_no_records(folder)
    images = folder_images(folder)
    with session(config.runtime.device, config.runtime.deterministic) as device:
        task, model = load_target(config, target, device)
        own = images[rank() :: world_size()]
        samples = task.unlabelled([(folder / image).absolute() for image in own])
        predictions: list[Prediction] = []
        model.eval()
        with torch.inference_mode(), autocast(device, config.runtime.precision):
            for batch in ordered_loader(samples, task.collate, range(len(own)), config):
                predictions += task.predict(model, to_device(batch, device))
        found = gather(list(zip(own, predictions, strict=True)))
        if rank() > 0:
            return
    ranked = all(prediction.confidence is not None for _, prediction in found)
    least_certain_first = sorted(found, key=lambda item: (item[1].confidence or 0.0, item[0]))
    records = [
        config.task.record_type.model_validate(
            {"id": image.as_posix(), "group": image.parts[0], "image": image, **prediction.fields}
        )
        for image, prediction in least_certain_first
    ]
    write_records(folder, records)
    command = ["trainkit", "check", str(config_path(target)), f"task.data.root={folder}"]
    print(
        f"wrote {len(records)} records to {folder / RECORDS_FILE}, "
        f"{'least certain first' if ranked else 'ordered by name'}; correct the labels, add "
        f"{folder / CARD_FILE}, then run: {shlex.join(command)}"
    )
