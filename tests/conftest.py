import pytest
import torch


def pytest_configure() -> None:
    torch.set_num_threads(2)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if torch.backends.mps.is_available():
        return
    skip = pytest.mark.skip(reason="no Apple GPU")
    for item in items:
        if "mps" in item.keywords:
            item.add_marker(skip)
