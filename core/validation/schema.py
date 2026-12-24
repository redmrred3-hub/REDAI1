"""Shared path-containment validation helper."""
from pathlib import Path


def _is_within(candidate: Path, root: Path) -> bool:
    candidate = Path(candidate).resolve()
    root = Path(root).resolve()
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False
