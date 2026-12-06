#!/usr/bin/env python3
"""Fase 0 (#221): valida/repara PDFs digitales y limpia MaterialRAG/cie-10.csv."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "validate", *sys.argv[1:]]))
