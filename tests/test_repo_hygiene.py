from __future__ import annotations

from pathlib import Path

FORBIDDEN = {
    ".onnx",
    ".onnx.data",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".ckpt",
    ".pkl",
    ".npz",
    ".wav",
    ".mp3",
    ".m4a",
    ".ogg",
    ".flac",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
}

IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _walk(root: Path):
    for path in root.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file():
            yield path


def test_no_artifacts_committed(repo_root: Path) -> None:
    offenders = [path for path in _walk(repo_root) if path.suffix.lower() in FORBIDDEN]
    assert not offenders, f"artefactos prohibidos en el repo: {offenders}"


def test_no_env_file(repo_root: Path) -> None:
    assert not (repo_root / ".env").exists(), "no se commitea .env"
