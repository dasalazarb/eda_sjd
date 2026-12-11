"""Validate local comparator artifacts and fingerprints."""

from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
import sys

from _internal.visit_review import fingerprint


class Blocked(RuntimeError):
    """A missing or unusable prerequisite for comparator publication."""


def checked_output(root: Path, destination: Path) -> Path:
    """Require owner-only comparator files within the intended root."""
    relative = destination.relative_to(root)
    if ".." in relative.parts or not relative.parts:
        raise ValueError("Comparator destination must remain inside its output root")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Comparator destinations cannot traverse symlinks: {current}")
    if current.exists() and (not current.is_file() or current.stat().st_mode & 0o077):
        raise ValueError(f"Comparator destination must be an owner-only regular file: {current}")
    return current


def read_manifest(path: Path) -> dict:
    """Read a local manifest if available and structurally valid."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def hashes_match(paths: dict[str, Path], expected: object) -> bool:
    """Verify artifacts against a complete set of recorded content hashes."""
    actual = fingerprint(paths)
    return bool(actual) and all(actual.values()) and expected == actual


def write_manifest(path: Path, payload: dict) -> None:
    """Serialize a machine-readable comparator manifest."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def runtime_versions(*packages: str) -> dict[str, str]:
    """Record interpreter and dependency versions affecting reuse."""
    return {"python": sys.version.split()[0], **{package: version(package) for package in packages}}
