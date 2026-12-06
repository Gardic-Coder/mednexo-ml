#!/usr/bin/env python3
"""Fase 3 (#222): curación Batch/Async de chunks clínicos con OpenRouter."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "curate", *sys.argv[1:]]))
