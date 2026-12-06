#!/usr/bin/env python3
"""Gate de calidad (#225): evalúa Recall@5, MRR, citas, rechazo seguro y 0 PII del RAG."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "eval", *sys.argv[1:]]))
