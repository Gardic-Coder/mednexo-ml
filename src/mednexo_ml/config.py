from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml


def load_dotenv(path: str | Path = ".env") -> bool:
    """Carga variables KEY=VALUE desde un `.env` local sin sobrescribir el entorno actual."""
    env_path = Path(path)
    if not env_path.is_file():
        return False
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)
    return True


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
