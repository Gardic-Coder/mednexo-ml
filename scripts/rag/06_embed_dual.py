#!/usr/bin/env python3
"""Fase 4A (#223): vectorización dual (BAAI/bge-m3 + intfloat/multilingual-e5-small)."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "embed", *sys.argv[1:]]))
