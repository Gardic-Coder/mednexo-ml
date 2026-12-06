#!/usr/bin/env python3
"""Fase 2 (#221): limpia Markdown, poda ruido y genera chunks JSONL + SHA256SUMS."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "chunk", *sys.argv[1:]]))
