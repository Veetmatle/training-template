from functools import partial
from pathlib import Path

import pytest
import toy

from trainkit import cli
from trainkit.checkpoint import latest_checkpoint
from trainkit.config import load_config
from trainkit.sweep import listed_values, sweep


def test_sweep_stops_stalled_runs_ranks_variants_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(toy.write_project(tmp_path))
    monkeypatch.chdir(tmp_path)
    stopping = ["loop.steps=12", "loop.evaluate_every=1", "loop.patience=2", "task.frozen=[tied,b]"]
    varied = ["optimizer.lr=1e-12,0.02", "loop.batch_size=8,1000"]
    command = ["sweep", config, "--seeds", "2", *stopping, *varied]

    with pytest.raises(SystemExit):
        cli.main(toy.ToyRun, command)
    *_, header, better, worse, failed, _, _, _ = capsys.readouterr().out.splitlines()
    assert header.split() == ["variant", "val/mse", "std", "runs", "best", "run"]
    assert better.startswith("optimizer.lr=0.02 loop.batch_size=8 ")
    assert worse.startswith("optimizer.lr=1e-12 loop.batch_size=8 ")
    assert (better.split()[-2], worse.split()[-2]) == ("2", "2")
    assert failed.startswith("failed  optimizer.lr=1e-12 loop.batch_size=1000 seed=0: ValueError")
    stalled = latest_checkpoint(tmp_path / worse.split()[-1])
    assert stalled is not None
    assert stalled.name == "step-00000003"

    runs = set((tmp_path / "runs" / "toy").iterdir())
    with pytest.raises(SystemExit):
        cli.main(toy.ToyRun, [*command, "--resume"])
    assert capsys.readouterr().out.splitlines()[-6:-4] == [better, worse]
    assert set((tmp_path / "runs" / "toy").iterdir()) == runs


def test_sweep_splits_only_between_values(tmp_path: Path) -> None:
    listed = ["1e-4,3e-4", "[a,b],[c]", "'0123,.'", "[[1,2],[3]]", "{a: 1, b: 2}", "query: "]
    values = [["1e-4", "3e-4"], ["[a,b]", "[c]"], *([text] for text in listed[2:])]
    assert [listed_values(text) for text in listed] == values
    path = toy.write_project(tmp_path)
    load = partial(load_config, path, run_type=toy.ToyRun)
    with pytest.raises(ValueError, match="hold for a whole sweep"):
        sweep(["runtime.device=cpu,cuda"], load, seeds=1, resume=False)
