import json
import os
import re
import signal
import socket
import subprocess
import sys
from dataclasses import astuple
from pathlib import Path

import pytest
import torch
import toy
from safetensors.torch import load_file
from torch import nn

from trainkit import cli
from trainkit.config import load_config
from trainkit.preflight import check
from trainkit.records import RECORDS_FILE, DataConfig, Record, Split
from trainkit.runtime import checkpointed
from trainkit.sampling import training_loader

LOOPBACK = "lo0" if sys.platform == "darwin" else "lo"


def launch(
    directory: Path, *arguments: object, processes: int = 1, kill_at: int = 0
) -> subprocess.CompletedProcess[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    environment = os.environ | {
        "PYTHONPATH": str(Path(toy.__file__).parent),
        "OMP_NUM_THREADS": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "WORLD_SIZE": str(processes),
        "GLOO_SOCKET_IFNAME": LOOPBACK,
        toy.KILL_AT_LOSS_CALL: str(kill_at),
    }
    command = [sys.executable, "-m", "toy", *map(str, arguments)]
    ranks = [
        subprocess.Popen(
            command,
            cwd=directory,
            env=environment | {"RANK": str(rank), "LOCAL_RANK": str(rank)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(processes)
    ]
    try:
        outputs, errors = zip(*(rank.communicate(timeout=120) for rank in ranks), strict=True)
    finally:
        for rank in ranks:
            rank.kill()
    code = next((rank.returncode for rank in ranks if rank.returncode), 0)
    return subprocess.CompletedProcess(command, code, outputs[0], "".join(errors))


def run_directory(root: Path, name: str) -> Path:
    [run] = (root / "runs" / name).iterdir()
    return run


def last_checkpoint(root: Path, name: str) -> Path:
    return sorted((run_directory(root, name) / "checkpoints").glob("step-*"))[-1]


def weights(root: Path, name: str) -> dict[str, torch.Tensor]:
    return load_file(last_checkpoint(root, name) / "model.safetensors")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def validation_lines(root: Path, name: str) -> list[str]:
    lines = (run_directory(root, name) / "metrics.jsonl").read_text().splitlines()
    return [line for line in lines if "val/mse" in line]


def test_killed_run_resumed_equals_uninterrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = toy.write_project(tmp_path)
    options = [
        "optimizer.name=muon",
        "task.model.dropout=0.3",
        "loop.steps=10",
        "loop.accumulate=2",
        "loop.ema_decay=0.9",
        "task.frozen=[head]",
    ]
    whole = launch(tmp_path, "train", config, "name=whole", *options)
    assert whole.returncode == 0, whole.stderr
    killed = launch(tmp_path, "train", config, "name=killed", *options, kill_at=15)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    with (run_directory(tmp_path, "killed") / "metrics.jsonl").open("a") as metrics:
        metrics.write('{"step": 9, "trai')
    resumed = launch(tmp_path, "resume", run_directory(tmp_path, "killed"))
    assert resumed.returncode == 0, resumed.stderr

    expected, actual = (last_checkpoint(tmp_path, name) for name in ("whole", "killed"))
    for file in ("model.safetensors", "ema.safetensors", "progress.json"):
        assert (actual / file).read_bytes() == (expected / file).read_bytes(), file
    states = [
        [optimizer["state"] for optimizer in torch.load(path / "optimizer.pt", weights_only=True)]
        for path in (expected, actual)
    ]
    assert len(states[0]) == 2
    torch.testing.assert_close(states[1], states[0], rtol=0, atol=0)
    assert validation_lines(tmp_path, "killed") == validation_lines(tmp_path, "whole")
    once = load_file(run_directory(tmp_path, "whole") / "frozen.safetensors")
    assert set(once) == {"head.weight", "head.bias", "tied_head.weight", "tied_head.bias"}
    assert not set(once) & set(weights(tmp_path, "whole"))

    monkeypatch.chdir(tmp_path)
    origin = f"init_from={run_directory(tmp_path, 'whole')}"
    cli.main(toy.ToyRun, ["train", str(config), "name=next", origin, "task.frozen=[body]"])
    best = json.loads((expected / "progress.json").read_bytes())["best_step"]
    learned = load_file(expected.parent / f"step-{best:08d}" / "ema.safetensors")["body.0.weight"]
    kept = load_file(run_directory(tmp_path, "next") / "frozen.safetensors")["body.0.weight"]
    assert torch.equal(kept, learned)


class PairRecord(Record):
    query: str
    positive: str

    def contents(self, root: Path) -> tuple[bytes, ...]:
        return self.query.encode(), self.positive.encode()


def test_splits_follow_groups_and_leaks_are_reported(tmp_path: Path) -> None:
    data = DataConfig(root=tmp_path, val_fraction=0.3, test_fraction=0.3)
    records = [Record(id=str(number), group=f"g{number // 2}") for number in range(40)]
    splits = [data.split_of(record) for record in records]
    assert splits[::2] == splits[1::2]
    assert splits[:12:2] == ["train", "val", "val", "test", "train", "test"]
    synthetic = [record.model_copy(update={"synthetic": True}) for record in records]
    assert {data.split_of(record) for record in synthetic} == {Split.TRAIN}

    def problems(**changes: object) -> list[str]:
        first = {"id": "a", "group": "x", "query": "q", "positive": "p", "split": "train"}
        second = {"id": "b", "group": "y", "query": "r", "positive": "s", "split": "test"}
        rows = (json.dumps(row) for row in (first, second | changes))
        (tmp_path / RECORDS_FILE).write_text("\n".join(rows))
        return data.scan(PairRecord).problems

    assert not problems()
    for shared in ({"query": "q"}, {"positive": "p"}):
        [leak] = problems(**shared)
        assert "'b' (test) and 'a' (train) share content" in leak
    assert problems(group="x") == ["group 'x' appears in test, train"]
    assert problems(synthetic=True) == ["synthetic record 'b' is in the test split"]

    unassigned = (
        json.dumps({"id": item.id, "group": item.group, "query": item.id, "positive": item.group})
        for item in records
    )
    (tmp_path / RECORDS_FILE).write_text("\n".join(unassigned))
    moved = data.model_copy(update={"val_fraction": 0.1})
    assert moved.scan(PairRecord).fingerprint != data.scan(PairRecord).fingerprint


def test_train_refuses_leaks_and_resume_refuses_changed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = str(toy.write_project(tmp_path))
    records = rows(tmp_path / RECORDS_FILE)
    for row in records:
        row["image"] = f"{row['id']}.bin"
        (tmp_path / row["image"]).write_text(row["id"])
    (tmp_path / RECORDS_FILE).write_text("".join(json.dumps(row) + "\n" for row in records))
    monkeypatch.chdir(tmp_path)
    copied = tmp_path / records[-1]["image"]
    copied.write_text(records[0]["id"])
    with pytest.raises(SystemExit, match=r"'0' \(train\) share content"):
        cli.main(toy.ToyRun, ["train", config])
    assert not (tmp_path / "runs").exists()

    copied.write_text(records[-1]["id"])
    cli.main(toy.ToyRun, ["train", config])
    run = run_directory(tmp_path, "toy")
    cli.main(toy.ToyRun, ["resume", str(run)])

    (tmp_path / records[0]["image"]).write_text("other pixels")
    refused = launch(tmp_path, "resume", run, processes=2)
    assert refused.returncode == 1, refused.stderr
    assert refused.stderr.count("the dataset changed") == 2

    for row in records[: toy.SPLIT_SIZES[Split.TRAIN]]:
        (tmp_path / row["image"]).unlink()
    cli.main(toy.ToyRun, ["evaluate", str(run), "--split", "test"])


def test_accumulation_matches_full_batch_and_runs_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(toy.write_project(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name, accumulate in (("full", 1), ("accumulated", 4)):
        cli.main(toy.ToyRun, ["train", config, f"name={name}", f"loop.accumulate={accumulate}"])
    assert not (run_directory(tmp_path, "full") / "frozen.safetensors").exists()
    torch.testing.assert_close(
        weights(tmp_path, "accumulated"), weights(tmp_path, "full"), rtol=0, atol=1e-5
    )

    full, accumulated = (str(run_directory(tmp_path, name)) for name in ("full", "accumulated"))
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(toy.ToyRun, ["compare", full, "missing.yaml", accumulated, "--split", "test"])
    header, *rows, difference, failed = capsys.readouterr().out.splitlines()[-5:]
    assert header.split() == ["target", "mse", "samples", "params", "samples/s"]
    assert {row.split()[0] for row in rows} == {full, accumulated}
    assert difference.endswith("too few groups to tell (20 needed)")
    assert failed.startswith("failed  missing.yaml: FileNotFoundError")

    (other := tmp_path / "other").mkdir()
    shorter = toy.write_project(other)
    lines = (other / RECORDS_FILE).read_text().splitlines()
    (other / RECORDS_FILE).write_text("\n".join(lines[:-1]))
    with pytest.raises(SystemExit, match="different test records"):
        cli.main(toy.ToyRun, ["compare", config, str(shorter), "--split", "test"])


@pytest.mark.parametrize(("contrastive", "accumulate"), [(False, 2), (True, 1)])
def test_two_processes_match_one(tmp_path: Path, contrastive: bool, accumulate: int) -> None:
    config = toy.write_project(tmp_path)
    task = f"task.contrastive={contrastive}"
    one = launch(tmp_path, "train", config, "name=one", task)
    assert one.returncode == 0, one.stderr
    shared = f"loop.accumulate={accumulate}"
    two = launch(tmp_path, "train", config, "name=two", task, shared, processes=2)
    assert two.returncode == 0, two.stderr

    torch.testing.assert_close(
        weights(tmp_path, "two"), weights(tmp_path, "one"), rtol=0, atol=1e-5
    )
    expected, actual = (
        [json.loads(line) for line in validation_lines(tmp_path, name)] for name in ("one", "two")
    )
    assert actual[-1]["val/samples"] == toy.SPLIT_SIZES[Split.VAL]
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)


def test_batches_depend_on_neither_workers_nor_restarts(tmp_path: Path) -> None:
    path = toy.write_project(tmp_path)

    def batches(workers: int, start: int = 0) -> list[tuple[torch.Tensor, ...]]:
        overrides = [f"runtime.workers={workers}", "loop.steps=8"]
        config = load_config(path, overrides, toy.ToyRun)
        return [astuple(batch) for batch in training_loader(config.task.build(), config, start)[1]]

    whole = batches(workers=0)
    torch.testing.assert_close(batches(workers=2), whole, rtol=0, atol=0)
    torch.testing.assert_close(batches(workers=0, start=5), whole[5:], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def test_checkpointed_matches_plain_with_dropout(device: str) -> None:
    layers = nn.Sequential(nn.Linear(8, 32), nn.Dropout(0.5), nn.Linear(32, 8)).to(device)
    inputs = torch.randn(16, 8, device=device)

    def gradients(forward) -> list[torch.Tensor | None]:
        layers.zero_grad()
        torch.manual_seed(0)
        torch.cat([forward(part) for part in inputs.split(4)]).square().sum().backward()
        after = torch.rand(4, device=device)
        return [after, *(parameter.grad for parameter in layers.parameters())]

    plain = gradients(layers)
    torch.testing.assert_close(
        gradients(lambda part: checkpointed(layers, part)), plain, rtol=0, atol=0
    )


def test_typos_are_named_and_a_new_name_replaces_its_section(tmp_path: Path) -> None:
    path = toy.write_project(tmp_path)
    with pytest.raises(ValueError, match=r"loop\.batchsize: Extra inputs"):
        load_config(path, ["loop.batchsize=4"], toy.ToyRun)
    replaced = load_config(path, ["task.model.width=32", "task.model.name=linear"], toy.ToyRun)
    assert replaced.task.model == toy.LinearModel(name="linear")
    optimizer = ["optimizer.name=adamw", "optimizer.lr=0.5", "optimizer.name=muon"]
    switched = load_config(path, optimizer, toy.ToyRun)
    assert (switched.optimizer.name, switched.optimizer.lr) == ("muon", 0.5)
    overrides = ["init_from=query: ", "task.frozen=[a, b]", "loop.ema_decay=null"]
    parsed = load_config(path, overrides, toy.ToyRun)
    assert parsed.init_from == Path("query: ")
    assert (parsed.task.frozen, parsed.loop.ema_decay) == (("a", "b"), None)


def test_check_reports_a_disconnected_parameter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = toy.write_project(tmp_path)
    assert check(load_config(path, [], toy.ToyRun))
    output = capsys.readouterr().out
    assert "ok    batch memorized" in output
    assert "ok    a training step on the 8 longest samples fits in memory" in output
    broken = load_config(path, ["task.disconnected=true"], toy.ToyRun)
    assert check(broken, data_only=True)
    assert not check(broken)
    assert "FAIL  no gradient reaches unused.weight" in capsys.readouterr().out


def test_predict_writes_a_dataset_to_correct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = str(toy.write_project(tmp_path))
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "new scans"
    sizes = {"b.png": 3, "doc/2.JPG": 5, "doc/1.png": 2, "doc/notes.txt": 1, ".cache/c.png": 1}
    for name, size in sizes.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(bytes(size))
    command = ["predict", config, str(folder), "loop.batch_size=2"]
    cli.main(toy.ToyRun, command)
    assert rows(folder / RECORDS_FILE) == [
        {"id": name, "group": group, "image": name, "length": sizes[name]}
        for name, group in (("doc/2.JPG", "doc"), ("b.png", "b.png"), ("doc/1.png", "doc"))
    ]
    with pytest.raises(SystemExit, match="never overwritten"):
        cli.main(toy.ToyRun, command)
    with pytest.raises(SystemExit, match="no images"):
        cli.main(toy.ToyRun, ["predict", config, str(tmp_path / "runs")])


def test_evaluate_lists_worst_errors_and_tells_test_sets_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(toy.write_project(tmp_path))
    monkeypatch.chdir(tmp_path)
    cli.main(toy.ToyRun, ["train", config])
    run = run_directory(tmp_path, "toy")
    listed = run / "mistakes.jsonl"

    cli.main(toy.ToyRun, ["evaluate", str(run)])
    alone = rows(listed)
    errors = [row["error"] for row in alone]
    assert errors == sorted(errors, reverse=True)
    records = rows(tmp_path / RECORDS_FILE)
    validation = {row["id"]: row["length"] for row in records if row["split"] == "val"}
    assert {row["id"]: row["expected"] for row in alone} == validation

    listed.unlink()
    two = launch(tmp_path, "evaluate", run, processes=2)
    assert two.returncode == 0, two.stderr
    assert [row["id"] for row in rows(listed)] == [row["id"] for row in alone]

    listed.unlink()
    (other := tmp_path / "other").mkdir()
    toy.write_project(other)
    records[-1]["length"] += 1
    (other / RECORDS_FILE).write_text("".join(json.dumps(row) + "\n" for row in records))
    capsys.readouterr()
    for root in (tmp_path, other, tmp_path):
        cli.main(toy.ToyRun, ["evaluate", str(run), "--split", "test", f"task.data.root={root}"])
    assert re.findall(r"used (\d+) time", capsys.readouterr().out) == ["1", "1", "2"]
    assert not listed.exists()

    reordered = "task.labels=[b,a]"
    retraining = ["train", config, "name=next", f"init_from={run}"]
    for command in (["evaluate", str(run), reordered], [*retraining, reordered]):
        with pytest.raises(SystemExit, match=r"another task\.labels"):
            cli.main(toy.ToyRun, command)

    cli.main(toy.ToyRun, ["evaluate", config])
    assert len(rows(tmp_path / "runs" / "toy" / "mistakes.jsonl")) == len(validation)
