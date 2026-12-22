from collections.abc import Callable, Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import torch
from PIL import UnidentifiedImageError
from torch import nn

from trainkit.config import RunConfig
from trainkit.contract import Task
from trainkit.evaluate import load_target
from trainkit.images import open_image
from trainkit.report import Answer, render_example, render_page
from trainkit.runtime import autocast, one_line, resolve_device, set_determinism, to_device

HOST = "127.0.0.1"
LARGEST_UPLOAD = 100 * 2**20
BODY = (Path(__file__).parent / "demo.html").read_text(encoding="utf-8")


class Reader:
    def __init__(self, config: RunConfig[Any], target: Path) -> None:
        set_determinism(config.runtime.deterministic)
        self.device = resolve_device(config.runtime.device)
        self.precision = config.runtime.precision
        self.source = str(target)
        self.task: Task[Any, Any, Any]
        self.model: nn.Module
        self.task, self.model = load_target(config, target, self.device)
        self.model.eval()

    def answer(self, path: Path) -> Answer:
        started = perf_counter()
        batch = self.task.collate([self.task.unlabelled([path])[0]])
        with torch.inference_mode(), autocast(self.device, self.precision):
            [prediction] = self.task.predict(self.model, to_device(batch, self.device))
        return Answer(self.source, f"{perf_counter() - started:.2f} s", _shown(prediction.fields))


def _shown(fields: Mapping[str, Any]) -> Any:
    return next(iter(fields.values())) if len(fields) == 1 else fields


def demo_server(readers: Sequence[Reader], port: int) -> ThreadingHTTPServer:
    page = render_page("Try the models on your own image", BODY)
    one_at_a_time = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.respond(HTTPStatus.OK, page)

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", 0))
            if size > LARGEST_UPLOAD:
                self.close_connection = True
                self.respond(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The file is larger than 100 MB")
                return
            content = self.rfile.read(size)
            [name] = parse_qs(urlsplit(self.path).query).get("name", ["image"])
            try:
                with TemporaryDirectory() as directory, one_at_a_time:
                    path = Path(directory) / "image"
                    path.write_bytes(content)
                    image = open_image(path)
                    answers = [reader.answer(path) for reader in readers]
            except UnidentifiedImageError:
                self.respond(HTTPStatus.BAD_REQUEST, f"{name} is not an image")
                return
            except Exception as error:
                self.respond(HTTPStatus.BAD_REQUEST, f"Could not read {name}: {one_line(error)}")
                return
            example = render_example(uuid4().hex, name, image, None, answers)
            self.respond(HTTPStatus.OK, example)

        def respond(self, status: HTTPStatus, text: str) -> None:
            content = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((HOST, port), Handler)


def serve_demo(targets: Sequence[Path], load: Callable[[Path], RunConfig[Any]], port: int) -> None:
    server = demo_server([Reader(load(target), target) for target in targets], port)
    print(f"open http://{HOST}:{server.server_port} in a browser, stop with Ctrl-C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
