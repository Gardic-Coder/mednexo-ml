#!/usr/bin/env python3
"""Fase 4B (#224): empaquetado SQLite `rag_ligero.db`, compresión y firma Ed25519."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "pack", *sys.argv[1:]]))
