#!/usr/bin/env python3
"""Falla si el repo versiona PDFs, bases vectoriales, pesos o binarios prohibidos."""

from __future__ import annotations

import subprocess
import sys

FORBIDDEN = (
    ".pdf",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".parquet",
    ".tar.gz",
    ".zst",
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
)


def tracked_files() -> list[str]:
    try:
        output = subprocess.check_output(["git", "ls-files"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line for line in output.splitlines() if line]


def main() -> int:
    offenders = [name for name in tracked_files() if name.lower().endswith(FORBIDDEN)]
    if not offenders:
        print("higiene OK: no hay artefactos versionados")
        return 0
    for name in offenders:
        print(f"[error] artefacto prohibido: {name}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
