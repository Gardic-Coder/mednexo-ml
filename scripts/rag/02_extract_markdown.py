#!/usr/bin/env python3
"""Fase 1 (#221): extrae PDFs validados a Markdown usando PyMuPDF4LLM."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "extract", *sys.argv[1:]]))
