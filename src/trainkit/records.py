import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from enum import StrEnum
from hashlib import sha256
from pathlib import Path

from PIL import Image
from pydantic import Field, ValidationError

from trainkit.schema import Config

RECORDS_FILE = "records.jsonl"
CARD_FILE = "dataset.json"


class Split(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class DatasetCard(Config):
    name: str
    licence: str
    origin: str


class Record(Config):
    id: str
    group: str
    source: str = "default"
    synthetic: bool = False
    split: Split | None = None

    def content(self, root: Path) -> bytes:
        return self.model_dump_json(exclude=set(Record.model_fields)).encode()

    def contents(self, root: Path) -> tuple[bytes, ...]:
        return (self.content(root),)

    def picture(self, root: Path) -> Image.Image | None:
        return None


class DataConfig(Config):
    root: Path
    val_fraction: float = Field(0.1, gt=0, lt=0.5)
    test_fraction: float = Field(0.1, gt=0, lt=0.5)

    def card(self) -> DatasetCard:
        return DatasetCard.model_validate_json((self.root / CARD_FILE).read_bytes())

    def fingerprint(self) -> str:
        return sha256((self.root / RECORDS_FILE).read_bytes()).hexdigest()

    def digest(self, record_type: type[Record], split: Split) -> str:
        rows = sorted(
            record.model_dump_json() + sha256(b"".join(record.contents(self.root))).hexdigest()
            for record in self.load(record_type, split)
        )
        return sha256("\n".join(rows).encode()).hexdigest()

    def split_of(self, record: Record) -> Split:
        if record.split is not None:
            return record.split
        if record.synthetic:
            return Split.TRAIN
        position = int.from_bytes(sha256(record.group.encode()).digest()[:8]) / 2**64
        if position < self.test_fraction:
            return Split.TEST
        if position < self.test_fraction + self.val_fraction:
            return Split.VAL
        return Split.TRAIN

    def read[R: Record](self, record_type: type[R]) -> list[R]:
        path = self.root / RECORDS_FILE
        records = []
        with path.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                try:
                    records.append(record_type.model_validate(json.loads(line)))
                except (json.JSONDecodeError, ValidationError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
        return records

    def load[R: Record](self, record_type: type[R], split: Split) -> list[R]:
        selected = [item for item in self.read(record_type) if self.split_of(item) is split]
        if not selected:
            raise ValueError(f"{self.root / RECORDS_FILE} has no records in the {split} split")
        return selected

    def problems(self, record_type: type[Record]) -> Iterator[str]:
        groups: defaultdict[str, set[Split]] = defaultdict(set)
        holders: defaultdict[bytes, dict[Split, str]] = defaultdict(dict)
        seen: set[str] = set()
        for record in self.read(record_type):
            split = self.split_of(record)
            if record.id in seen:
                yield f"duplicate id {record.id!r}"
            seen.add(record.id)
            if record.synthetic and split is not Split.TRAIN:
                yield f"synthetic record {record.id!r} is in the {split} split"
            groups[record.group].add(split)
            try:
                contents = record.contents(self.root)
            except OSError as error:
                yield f"record {record.id!r} is unreadable: {error}"
                continue
            for content in contents:
                holders[sha256(content).digest()].setdefault(split, record.id)
        for group, splits in groups.items():
            if len(splits) > 1:
                yield f"group {group!r} appears in {', '.join(sorted(splits))}"
        leaks = dict.fromkeys(
            " and ".join(f"{name!r} ({split})" for split, name in sorted(found.items()))
            for found in holders.values()
            if len(found) > 1
        )
        for records in leaks:
            yield f"records {records} share content: give them the same group (and split, if set)"


def require_no_records(root: Path) -> None:
    if (root / RECORDS_FILE).exists():
        raise ValueError(
            f"{root / RECORDS_FILE} exists and is never overwritten: move it away first"
        )


def write_records(root: Path, records: Iterable[Record]) -> None:
    require_no_records(root)
    root.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json(exclude_unset=True) + "\n" for record in records]
    (root / RECORDS_FILE).write_text("".join(lines), encoding="utf-8")
