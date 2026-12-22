from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest
import toy
from PIL import Image

from trainkit import cli
from trainkit.config import load_config
from trainkit.demo import Reader, demo_server
from trainkit.report import Answer, render_example


def test_mistakes_are_marked_and_text_cannot_become_html() -> None:
    image = Image.new("RGB", (40, 20))
    reading = render_example("a", "<1>", image, "kość sól\n<b>", [Answer("x", "", "kość ól <b>")])
    assert "<h2>&lt;1&gt;</h2>" in reading
    assert "<p>kość <ins>s</ins>ól &lt;b&gt;</p>" in reading

    label = render_example("b", "2", None, "invoice", [Answer("x", "", "letter")])
    assert "<p><del>letter</del><ins>invoice</ins></p>" in label

    boxes = {"boxes": [[5.0, 6.0, 15.0, 9.0]], "labels": ["<i>"]}
    drawn = render_example("c", "3", image, boxes, [Answer("x", "", boxes)])
    assert drawn.count('<rect x="5.0" y="6.0" width="10.0" height="3.0"/>') == 2
    assert "&lt;i&gt;</text>" in drawn


def test_reports_and_the_demo_work_for_a_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = toy.write_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(toy.ToyRun, ["evaluate", str(config)])
    cli.main(toy.ToyRun, ["compare", str(config)])
    assert "7 of 7 validation samples" in (tmp_path / "runs" / "toy" / "report.html").read_text()
    assert (tmp_path / "runs" / "comparison.html").exists()

    Image.new("L", (8, 8)).save(tmp_path / "image.png")
    server = demo_server([Reader(load_config(config, [], toy.ToyRun), config)], port=0)
    Thread(target=server.serve_forever, daemon=True).start()

    def send(content: bytes) -> tuple[int, str]:
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request("POST", "/?name=scan.png", content)
        response = connection.getresponse()
        return response.status, response.read().decode()

    status, answer = send((tmp_path / "image.png").read_bytes())
    assert (status, "scan.png" in answer) == (200, True)
    assert send(b"text") == (400, "scan.png is not an image")
    server.shutdown()
    server.server_close()
