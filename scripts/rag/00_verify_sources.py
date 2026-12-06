#!/usr/bin/env python3
"""Fase 0A (#220): valida el registro de fuentes/licencias y genera ATTRIBUTIONS.md."""

from __future__ import annotations

import sys

from mednexo_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["rag", "sources", *sys.argv[1:]]))
