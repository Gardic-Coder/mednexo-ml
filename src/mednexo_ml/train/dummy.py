"""Entrenador simulado para validar la plomería sin GPU.

El entrenamiento real de cada tarea llega en los issues #60 (campos),
#61 (OCR) y #62 (ASR). Este módulo existe para que el pipeline completo
—corpus, shards, manifiesto, métricas y procedencia— se pueda probar hoy.
"""

from __future__ import annotations

from typing import Any


def train_from_manifest(records: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Devuelve métricas deterministas a partir de los shards completados."""
    done = [record for record in records if record["status"] == "done"]
    rows = sum(int(record.get("rows", 0)) for record in done)
    if rows <= 0:
        raise ValueError("no hay shards 'done' con filas para entrenar")

    epochs = int(config.get("epochs", 1))
    if epochs <= 0:
        raise ValueError("epochs debe ser > 0")

    # Pérdida ficticia pero monótona: sirve para comprobar que el pipeline
    # propaga métricas y no para afirmar nada sobre calidad.
    loss = round(1.0 / rows, 6)
    return {
        "mode": "dummy",
        "rows": rows,
        "shards": len(done),
        "epochs": epochs,
        "loss": loss,
    }
