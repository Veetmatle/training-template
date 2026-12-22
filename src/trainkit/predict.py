import shlex
from pathlib import Path
from typing import Any

import torch

from trainkit.checkpoint import config_path
from trainkit.config import RunConfig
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
        labels = []
        model.eval()
        with torch.inference_mode(), autocast(device, config.runtime.precision):
            for batch in ordered_loader(samples, task.collate, range(len(own)), config):
                labels += task.predict(model, to_device(batch, device))
        found = gather(list(zip(own, labels, strict=True)))
        if rank() > 0:
            return
    records = [
        config.task.record_type.model_validate(
            {"id": image.as_posix(), "group": image.parts[0], "image": image, **fields}
        )
        for image, fields in sorted(found, key=lambda item: item[0])
    ]
    write_records(folder, records)
    command = ["trainkit", "check", str(config_path(target)), f"task.data.root={folder}"]
    print(
        f"wrote {len(records)} records to {folder / RECORDS_FILE}; correct the labels, add "
        f"{folder / CARD_FILE}, then run: {shlex.join(command)}"
    )
