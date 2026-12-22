import argparse
import csv
from pathlib import Path

from dataset_import import import_parser, run_import

from trainkit.contract import TaskConfig
from trainkit.records import Record


def convert(arguments: argparse.Namespace, task: TaskConfig) -> list[Record]:
    if wrong := [pair for pair in arguments.columns if "=" not in pair]:
        raise ValueError(f"expected field=column, got {wrong}")
    columns = dict(pair.split("=", 1) for pair in arguments.columns)
    tabbed = arguments.table.suffix == ".tsv"
    with arguments.table.open(encoding="utf-8-sig", newline="") as table:
        reader = csv.DictReader(
            table,
            delimiter="\t" if tabbed else ",",
            quoting=csv.QUOTE_NONE if tabbed else csv.QUOTE_MINIMAL,
            strict=True,
        )
        try:
            header = reader.fieldnames or []
            rows = list(reader)
        except csv.Error as error:
            raise ValueError(
                f"{arguments.table}, line {reader.reader.line_num}: {error}"
            ) from error
    if missing := sorted(set(columns.values()) - set(header)):
        raise ValueError(f"{arguments.table} has no column {missing}, only {header}")
    records = []
    for number, row in enumerate(rows, start=1):
        fields = {field: row[column] for field, column in columns.items() if row[column]}
        try:
            records.append(task.record_type.model_validate({"id": str(number), **fields}))
        except ValueError as error:
            raise ValueError(f"{arguments.table}, row {number}: {error}") from error
    return records


def main() -> None:
    parser = import_parser("convert a CSV or TSV table with a header into the dataset of a config")
    parser.add_argument("table", type=Path, help="image paths are relative to task.data.root")
    parser.add_argument(
        "columns", nargs="+", metavar="field=column", help="for example image=file group=document"
    )
    run_import(parser, convert)


if __name__ == "__main__":
    main()
