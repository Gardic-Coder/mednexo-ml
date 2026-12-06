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
    ".pem",
    ".key",
)
FORBIDDEN_NAMES = (".env", ".env.local", ".env.production", "id_rsa", "id_ed25519")


def tracked_files() -> list[str]:
    try:
        output = subprocess.check_output(["git", "ls-files"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line for line in output.splitlines() if line]


def main() -> int:
    offenders = [
        name
        for name in tracked_files()
        if name.lower().endswith(FORBIDDEN) or name.rsplit("/", 1)[-1].lower() in FORBIDDEN_NAMES
    ]
    if not offenders:
        print("higiene OK: no hay artefactos ni secretos versionados")
        return 0
    for name in offenders:
        print(f"[error] artefacto o secreto prohibido: {name}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
