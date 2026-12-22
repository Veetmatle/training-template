import json
import re
from pathlib import Path

import pytest
import toy

from trainkit import cli
from trainkit.records import RECORDS_FILE


def test_compare_judges_the_ranked_metric_on_the_same_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = toy.write_project(tmp_path)
    with (tmp_path / RECORDS_FILE).open("a") as records:
        for number in range(100, 130):
            record = {"id": str(number), "group": str(number), "split": "val"}
            records.write(json.dumps(record | {"length": number % 6 + 1}) + "\n")
    monkeypatch.chdir(tmp_path)
    cli.main(toy.ToyRun, ["train", str(config), "loop.steps=300", "loop.evaluate_every=100"])
    [trained] = (tmp_path / "runs" / "toy").iterdir()
    copy = tmp_path / "copy.yaml"
    copy.write_bytes(config.read_bytes())
    capsys.readouterr()

    cli.main(toy.ToyRun, ["compare", str(trained), str(config), str(copy)])

    printed = capsys.readouterr().out
    best, untrained = (float(row.split()[1]) for row in printed.splitlines()[1:3])
    [first, second] = re.findall(r"error \+(\S+) .* clearly worse", printed)
    assert first == second
    assert float(first) == pytest.approx(untrained - best, rel=0.01)
    cli.main(toy.ToyRun, ["compare", str(config), str(copy)])
    assert "error +0 (+0 to +0), no clear difference" in capsys.readouterr().out
