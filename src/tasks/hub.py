from pathlib import Path


def split_revision(checkpoint: str) -> tuple[str, str | None]:
    name, separator, revision = checkpoint.rpartition("@")
    if not separator or Path(checkpoint).exists():
        return checkpoint, None
    return name, revision
