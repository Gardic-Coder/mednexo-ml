from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from mednexo_ml.config import config_hash

_PACKAGES = (
    "mednexo-ml",
    "huggingface_hub",
    "numpy",
    "pillow",
    "pyyaml",
    "jsonschema",
    "onnx",
)


def _run_git(args: list[str], cwd: str | Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def git_sha(cwd: str | Path | None = None) -> str | None:
    return _run_git(["rev-parse", "HEAD"], cwd)


def git_dirty(cwd: str | Path | None = None) -> bool | None:
    output = _run_git(["status", "--porcelain"], cwd)
    if output is None:
        return None
    return bool(output)


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_run(
    config: dict[str, Any],
    *,
    metrics: dict[str, Any] | None = None,
    dataset_revision: str | None = None,
    notes: str | None = None,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Construye el registro de procedencia de una ejecución."""
    return {
        "schema": 1,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(cwd),
        "git_dirty": git_dirty(cwd),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "config_hash": config_hash(config),
        "config": config,
        "dataset_revision": dataset_revision,
        "metrics": metrics or {},
        "notes": notes,
    }


def write_run(path: str | Path, run: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(run, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return p
