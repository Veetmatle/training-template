import re
from pathlib import Path

import pytest

from tasks import AnyRunConfig
from trainkit.config import load_config

CONFIGS = Path(__file__).parent.parent / "configs"
PINNED = re.compile(r".+@[0-9a-f]{40}")


@pytest.mark.parametrize(
    "path", sorted(CONFIGS.rglob("*.yaml")), ids=lambda path: str(path.relative_to(CONFIGS))
)
def test_config_is_valid_and_pins_published_models(path: Path) -> None:
    model = load_config(path, [], AnyRunConfig).task.model
    if getattr(model, "pretrained", True):
        for field in ("checkpoint", "detector", "recognizer"):
            name = getattr(model, field, None)
            assert name is None or PINNED.fullmatch(name)
