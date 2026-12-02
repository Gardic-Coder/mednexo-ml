from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Configuración inválida."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Carga un YAML de configuración y valida lo mínimo indispensable."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"no existe el fichero de configuración: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML inválido en {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"la configuración de {p} debe ser un objeto")
    task = data.get("task")
    if not isinstance(task, str) or not task:
        raise ConfigError(f"falta 'task' en {p}")
    return data


def config_hash(config: dict[str, Any]) -> str:
    """Hash estable de la configuración, independiente del orden de claves."""
    payload = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
