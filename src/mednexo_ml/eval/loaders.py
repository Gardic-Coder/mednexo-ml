"""Lectura y validación de sets golden y predicciones (JSONL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EvalError(ValueError):
    """Entrada de evaluación inválida."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    try:
        raw = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvalError(f"no se pudo leer {source}: {exc}") from exc

    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise EvalError(f"{source}:{lineno}: JSON inválido: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise EvalError(f"{source}:{lineno}: se esperaba un objeto JSON")
        rows.append(row)

    if not rows:
        raise EvalError(f"{source}: no contiene filas")
    return rows


def index_by_id(rows: list[dict[str, Any]], source: str | Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for position, row in enumerate(rows, start=1):
        identifier = row.get("id")
        if identifier is None or str(identifier).strip() == "":
            raise EvalError(f"{source}: fila {position} sin 'id'")
        key = str(identifier)
        if key in indexed:
            raise EvalError(f"{source}: 'id' duplicado: {key}")
        indexed[key] = row
    return indexed


def load_task(
    golden_path: str | Path,
    candidates: dict[str, str | Path],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    """Carga el golden y todas las predicciones, validando los ids."""
    golden = read_jsonl(golden_path)
    golden_index = index_by_id(golden, golden_path)

    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    for name, path in candidates.items():
        indexed = index_by_id(read_jsonl(path), path)
        unknown = sorted(set(indexed) - set(golden_index))
        if unknown:
            preview = ", ".join(unknown[:5])
            raise EvalError(f"{path}: ids que no están en el golden: {preview}")
        predictions[name] = indexed
    return golden, predictions
