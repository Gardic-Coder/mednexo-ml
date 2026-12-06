#!/usr/bin/env python3
"""Sincroniza `rag_artifacts/` hacia el repositorio privado de Hugging Face."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "sync-hf", *sys.argv[1:]]))
