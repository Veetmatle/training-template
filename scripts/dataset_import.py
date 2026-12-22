import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from tasks import AnyRunConfig
from trainkit.config import load_config
from trainkit.contract import TaskConfig
from trainkit.records import CARD_FILE, DatasetCard, Record, write_records


def dataset_parser(description: str, config_help: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", type=Path, help=config_help)
    parser.add_argument("--licence", required=True)
    parser.add_argument("--origin", required=True, help="where the data comes from")
    return parser


def import_parser(description: str) -> argparse.ArgumentParser:
    return dataset_parser(description, "the data is written to its task.data.root")


def run(parser: argparse.ArgumentParser, command: Callable[[argparse.Namespace], None]) -> None:
    try:
        command(parser.parse_args())
    except (ValueError, OSError) as error:
        parser.error(str(error))


def write_dataset(arguments: argparse.Namespace, root: Path, records: Sequence[Record]) -> None:
    write_records(root, records)
    card = DatasetCard(name=root.name, licence=arguments.licence, origin=arguments.origin)
    (root / CARD_FILE).write_text(card.model_dump_json(indent=2), encoding="utf-8")
    print(f"wrote {len(records)} records to {root}")


def run_import(
    parser: argparse.ArgumentParser,
    convert: Callable[[argparse.Namespace, TaskConfig], Sequence[Record]],
) -> None:
    def import_records(arguments: argparse.Namespace) -> None:
        task = load_config(arguments.config, [], AnyRunConfig).task
        write_dataset(arguments, task.data.root, convert(arguments, task))
        print(f"now run: trainkit check {arguments.config}")

    run(parser, import_records)
