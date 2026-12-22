from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from importlib import import_module
from typing import Any

type Track = Callable[[Mapping[str, float], int], None]


@contextmanager
def tracker(backend: str, project: str, run: str, config: dict[str, Any]) -> Generator[Track]:
    if backend == "none":
        yield lambda *_: None
        return
    library = import_module(backend)
    identity = {"id": run} if backend == "wandb" else {}
    library.init(project=project, name=run, config=config, resume="allow", **identity)
    try:
        yield lambda metrics, step: library.log(dict(metrics), step=step)
    finally:
        library.finish()
