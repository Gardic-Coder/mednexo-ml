from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema


class CatalogError(ValueError):
    """Catálogo de modelos inválido."""


def load_schema() -> dict[str, Any]:
    """Carga el JSON Schema que comparten el repo ML, la API y la app."""
    path = Path(__file__).with_name("schema.json")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_catalog(data: dict[str, Any]) -> None:
    try:
        jsonschema.validate(instance=data, schema=load_schema())
    except jsonschema.ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "<raíz>"
        raise CatalogError(f"catálogo inválido en {location}: {exc.message}") from exc
