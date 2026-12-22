import argparse
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch
import yaml

from trainkit.checkpoint import CONFIG_FILE, config_path
from trainkit.compare import compare_targets
from trainkit.config import RunConfig, load_config
from trainkit.demo import serve_demo
from trainkit.evaluate import evaluate_target, load_target
from trainkit.loop import train
from trainkit.predict import predict_folder
from trainkit.preflight import check
from trainkit.records import Split
from trainkit.runtime import one_line
from trainkit.sweep import sweep

USER_ERRORS = (ValueError, OSError, ImportError, FloatingPointError, yaml.YAMLError)

type RunType = type[RunConfig[Any]]


def main(run_type: RunType, argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    arguments, extra = parser.parse_known_args(argv)
    accepts_overrides = hasattr(arguments, "overrides")
    if extra and (not accepts_overrides or any(item.startswith("-") for item in extra)):
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if extra:
        arguments.overrides += extra
    try:
        arguments.command(arguments, run_type)
    except ModuleNotFoundError as error:
        raise SystemExit(f"error: {error}: run `uv sync --all-extras`") from error
    except KeyboardInterrupt as error:
        raise SystemExit(
            "interrupted: continue a run with `trainkit resume <run>`, a sweep with --resume"
        ) from error
    except USER_ERRORS as error:
        raise SystemExit(f"error: {one_line(error)}") from error


def _check(arguments: argparse.Namespace, run_type: RunType) -> None:
    config = load_config(arguments.config, arguments.overrides, run_type)
    if not check(config, arguments.price_per_hour, arguments.data_only):
        raise SystemExit(1)


def _train(arguments: argparse.Namespace, run_type: RunType) -> None:
    train(load_config(arguments.config, arguments.overrides, run_type))


def _resume(arguments: argparse.Namespace, run_type: RunType) -> None:
    train(load_config(arguments.run / CONFIG_FILE, [], run_type), arguments.run)


def _sweep(arguments: argparse.Namespace, run_type: RunType) -> None:
    load = partial(load_config, arguments.config, run_type=run_type)
    if not sweep(arguments.overrides, load, arguments.seeds, arguments.resume):
        raise SystemExit(1)


def _evaluate(arguments: argparse.Namespace, run_type: RunType) -> None:
    config = _target_config(arguments.target, arguments.overrides, run_type)
    evaluate_target(config, arguments.target, arguments.split)


def _listed_targets(
    arguments: argparse.Namespace, run_type: RunType
) -> tuple[list[Path], Callable[[Path], RunConfig[Any]]]:
    items = [*arguments.targets, *arguments.overrides]
    targets = [Path(item) for item in items if "=" not in item]
    if not targets:
        raise ValueError("name at least one run directory or config")
    overrides = [item for item in items if "=" in item]
    return targets, partial(_target_config, overrides=overrides, run_type=run_type)


def _compare(arguments: argparse.Namespace, run_type: RunType) -> None:
    if not compare_targets(*_listed_targets(arguments, run_type), arguments.split):
        raise SystemExit(1)


def _demo(arguments: argparse.Namespace, run_type: RunType) -> None:
    serve_demo(*_listed_targets(arguments, run_type), arguments.port)


def _predict(arguments: argparse.Namespace, run_type: RunType) -> None:
    config = _target_config(arguments.target, arguments.overrides, run_type)
    predict_folder(config, arguments.target, arguments.folder)


def _export(arguments: argparse.Namespace, run_type: RunType) -> None:
    config = load_config(arguments.run / CONFIG_FILE, [], run_type)
    task, model = load_target(config, arguments.run, torch.device("cpu"))
    output = arguments.output or arguments.run / "export"
    output.mkdir(parents=True, exist_ok=True)
    task.export(model.eval(), output)
    print(f"exported to {output}")


def _target_config(target: Path, overrides: Sequence[str], run_type: RunType) -> RunConfig[Any]:
    return load_config(config_path(target), overrides, run_type)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trainkit")
    commands = parser.add_subparsers(required=True)

    checking = commands.add_parser("check", help="verify data, model and speed before training")
    checking.add_argument("config", type=Path)
    checking.add_argument("--price-per-hour", type=float, help="adds a cost estimate")
    checking.add_argument("--data-only", action="store_true", help="stop before building a model")
    checking.set_defaults(command=_check)

    training = commands.add_parser("train", help="train from a YAML config")
    training.add_argument("config", type=Path)
    training.set_defaults(command=_train)

    resuming = commands.add_parser("resume", help="continue an interrupted run")
    resuming.add_argument("run", type=Path)
    resuming.set_defaults(command=_resume)

    sweeping = commands.add_parser(
        "sweep", help="train every combination of comma-separated settings and rank them"
    )
    sweeping.add_argument("config", type=Path)
    sweeping.add_argument("--seeds", type=int, default=1, help="trainings per combination")
    sweeping.add_argument(
        "--resume", action="store_true", help="continue an interrupted sweep with the same settings"
    )
    sweeping.set_defaults(command=_sweep)

    evaluating = commands.add_parser(
        "evaluate", help="score a trained run, or a config without any training"
    )
    evaluating.set_defaults(command=_evaluate)

    predicting = commands.add_parser("predict", help="label a folder of images for correction")
    predicting.set_defaults(command=_predict)

    for command in (evaluating, predicting):
        command.add_argument("target", type=Path, help="run directory or YAML config")
    predicting.add_argument("folder", type=Path, help="searched for images, gets records.jsonl")

    comparing = commands.add_parser("compare", help="score several targets on the same records")
    comparing.set_defaults(command=_compare, overrides=[])

    showing = commands.add_parser("demo", help="try one or more models on images in a browser")
    showing.add_argument("--port", type=int, default=8000)
    showing.set_defaults(command=_demo, overrides=[])

    for command in (comparing, showing):
        command.add_argument(
            "targets",
            nargs="+",
            metavar="TARGET",
            help="run directories or YAML configs, then key=value overrides applied to all of them",
        )

    for command in (evaluating, comparing):
        command.add_argument(
            "--split", type=Split, choices=[Split.VAL, Split.TEST], default=Split.VAL
        )

    exporting = commands.add_parser("export", help="write the best weights of a run for serving")
    exporting.add_argument("run", type=Path)
    exporting.add_argument("--output", type=Path)
    exporting.set_defaults(command=_export)

    for command in (checking, training, sweeping, evaluating, predicting):
        command.add_argument("overrides", nargs="*", metavar="key=value")
    return parser
