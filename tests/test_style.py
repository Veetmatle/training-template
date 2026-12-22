import ast
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SOURCES = sorted(
    path for name in ("src", "scripts", "tests") for path in (ROOT / name).rglob("*.py")
)
SETTINGS = sorted(
    [
        ROOT / "pyproject.toml",
        *(ROOT / "configs").rglob("*.yaml"),
        *(ROOT / ".github").rglob("*.yml"),
    ]
)
DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


@pytest.mark.parametrize("path", SOURCES, ids=relative)
def test_source_has_no_comments_or_docstrings(path: Path) -> None:
    with path.open("rb") as stream:
        comments = [
            token.start[0]
            for token in tokenize.tokenize(stream.readline)
            if token.type == tokenize.COMMENT
        ]
    docstrings = [
        node
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, DOCUMENTED) and ast.get_docstring(node)
    ]
    assert not comments
    assert not docstrings


@pytest.mark.parametrize("path", SETTINGS, ids=relative)
def test_settings_have_no_comments(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    assert not [line for line in lines if line.lstrip().startswith("#") or " #" in line]


def test_engine_does_not_import_tasks() -> None:
    for path in (ROOT / "src" / "trainkit").rglob("*.py"):
        assert not {name for name in imported_modules(path) if name.split(".")[0] == "tasks"}


def test_task_packages_do_not_import_each_other() -> None:
    packages = {path.name for path in (ROOT / "src" / "tasks").iterdir() if path.is_dir()}
    for package in packages:
        for path in (ROOT / "src" / "tasks" / package).rglob("*.py"):
            targets = {
                name.split(".")[1] for name in imported_modules(path) if name.startswith("tasks.")
            }
            assert not targets & (packages - {package})
