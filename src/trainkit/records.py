import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from hashlib import file_digest, sha256
from itertools import batched, chain
from pathlib import Path

from PIL import Image
from pydantic import Field, ValidationError

from trainkit.schema import Config

RECORDS_FILE = "records.jsonl"
CARD_FILE = "dataset.json"
RECORDS_PER_READ = 1024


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

    def shareable_contents(self, root: Path) -> tuple[bytes, ...]:
        return ()

    def picture(self, root: Path) -> Image.Image | None:
        return None


type Hashes = tuple[list[bytes], list[bytes]] | OSError
type Entry = tuple[Record, Split, Hashes]


@dataclass(frozen=True, slots=True)
class Scan:
    fingerprint: str
    problems: list[str]


class DataConfig(Config):
    root: Path
    val_fraction: float = Field(0.1, gt=0, lt=0.5)
    test_fraction: float = Field(0.1, gt=0, lt=0.5)

    def card(self) -> DatasetCard:
        return DatasetCard.model_validate_json((self.root / CARD_FILE).read_bytes())

    def digest(self, record_type: type[Record], split: Split) -> str:
        rows = []
        for record in self.load(record_type, split):
            contents = record.contents(self.root) + record.shareable_contents(self.root)
            rows.append(record.model_dump_json() + sha256(b"".join(contents)).hexdigest())
        return sha256("\n".join(sorted(rows)).encode()).hexdigest()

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

    def scan(self, record_type: type[Record], extra_files: Iterable[Path] = ()) -> Scan:
        records = self.read(record_type)
        with ThreadPoolExecutor() as threads:
            hashes = [
                result
                for part in batched(records, RECORDS_PER_READ)
                for result in threads.map(partial(_hash_contents, root=self.root), part)
            ]
            extra = list(threads.map(_hash_file, extra_files))
        entries = list(zip(records, map(self.split_of, records), hashes, strict=True))
        fingerprint = sha256((self.root / RECORDS_FILE).read_bytes())
        for _, split, result in entries:
            digests = b"" if isinstance(result, OSError) else b"".join(chain(*result))
            fingerprint.update(f"{split} {digests.hex()}\n".encode())
        fingerprint.update(b"".join(extra))
        problems = [
            *_record_problems(entries),
            *_divided_groups(entries),
            *_shared_contents(entries),
        ]
        return Scan(fingerprint.hexdigest(), problems)


def _record_problems(entries: Iterable[Entry]) -> Iterator[str]:
    seen: set[str] = set()
    for record, split, result in entries:
        if record.id in seen:
            yield f"duplicate id {record.id!r}"
        seen.add(record.id)
        if record.synthetic and split is not Split.TRAIN:
            yield f"synthetic record {record.id!r} is in the {split} split"
        if isinstance(result, OSError):
            yield f"record {record.id!r} is unreadable: {result}"


def _divided_groups(entries: Iterable[Entry]) -> Iterator[str]:
    groups: defaultdict[str, set[Split]] = defaultdict(set)
    for record, split, _ in entries:
        groups[record.group].add(split)
    for group, splits in groups.items():
        if len(splits) > 1:
            yield f"group {group!r} appears in {', '.join(sorted(splits))}"


def _shared_contents(entries: Iterable[Entry]) -> Iterator[str]:
    holders: defaultdict[bytes, dict[Split, str]] = defaultdict(dict)
    for record, split, result in entries:
        if not isinstance(result, OSError):
            exclusive, _ = result
            for digest in exclusive:
                holders[digest].setdefault(split, record.id)
    leaks = dict.fromkeys(
        " and ".join(f"{name!r} ({split})" for split, name in sorted(found.items()))
        for found in holders.values()
        if len(found) > 1
    )
    for names in leaks:
        yield f"records {names} share content: give them the same group (and split, if set)"


def _hash_contents(record: Record, root: Path) -> Hashes:
    try:
        exclusive, shareable = record.contents(root), record.shareable_contents(root)
    except OSError as error:
        return error
    return (
        [sha256(content).digest() for content in exclusive],
        [sha256(content).digest() for content in shareable],
    )


def _hash_file(path: Path) -> bytes:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").digest()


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
