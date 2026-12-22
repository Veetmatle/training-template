from pathlib import Path

import pytest

from tasks import AnyRunConfig
from trainkit.config import load_config

CONFIGS = Path(__file__).parent.parent / "configs"


@pytest.mark.parametrize(
    "path", sorted(CONFIGS.rglob("*.yaml")), ids=lambda path: str(path.relative_to(CONFIGS))
)
def test_config_is_valid(path: Path) -> None:
    load_config(path, [], AnyRunConfig)
