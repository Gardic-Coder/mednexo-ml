"""Fase 0A (#220): registro de fuentes, validación de licencias y reporte de atribuciones."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from mednexo_ml.hashing import sha256_file

_SCHEMA_PATH = Path(__file__).with_name("sources_schema.json")

COMMERCIAL_LICENSES = frozenset(
    {
        "CC-BY-4.0",
        "CC-BY-3.0-IGO",
        "CC0-1.0",
        "PUBLIC-DOMAIN",
        "OMS-OPEN",
        "COMMERCIAL-LICENSED",
    }
)


class SourcesError(ValueError):
    """Error de validación en el registro de fuentes y licencias."""


def load_sources_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el registro de fuentes: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SourcesError(f"El registro {path} debe ser un objeto YAML/JSON.")
    return data


def validate_sources_registry(
    registry_path: Path,
    *,
    profile: str = "dev",
    verify_files_dir: Path | None = None,
) -> dict[str, Any]:
    """Valida esquema, unicidad, licencias, 0 PHI y opcionalmente checksums en disco."""
    if profile not in ("dev", "production"):
        raise SourcesError(f"Perfil inválido: {profile} (usa 'dev' o 'production').")

    data = load_sources_registry(registry_path)
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    try:
        jsonschema.validate(instance=data, schema=schema)
    except jsonschema.ValidationError as exc:
        raise SourcesError(f"Esquema de fuentes inválido: {exc.message}") from exc

    seen_ids: set[str] = set()
    non_commercial: list[dict[str, str]] = []
    checksum_mismatches: list[str] = []

    for src in data["sources"]:
        doc_id = src["doc_id"]
        if doc_id in seen_ids:
            raise SourcesError(f"doc_id duplicado en registro: {doc_id}")
        seen_ids.add(doc_id)

        if src["contains_phi"] is not False:
            raise SourcesError(f"Fuente con PHI prohibida: {doc_id}")

        is_commercial = (
            src["allowed_use"] == "commercial_ok" and src["license"] in COMMERCIAL_LICENSES
        )
        if not is_commercial:
            non_commercial.append(
                {
                    "doc_id": doc_id,
                    "filename": src["filename"],
                    "license": src["license"],
                    "allowed_use": src["allowed_use"],
                }
            )

        if verify_files_dir is not None:
            candidate = verify_files_dir / src["filename"]
            if candidate.is_file():
                actual = sha256_file(candidate)
                if actual != src["sha256"]:
                    checksum_mismatches.append(f"{src['filename']}: {actual} != {src['sha256']}")

    if checksum_mismatches:
        raise SourcesError(f"Checksums SHA-256 no coinciden: {checksum_mismatches}")

    if profile == "production" and non_commercial:
        blocked = ", ".join(item["doc_id"] for item in non_commercial)
        raise SourcesError(
            f"Perfil 'production' rechazado: {len(non_commercial)} fuente(s) sin licencia "
            f"comercial compatible ({blocked})."
        )

    return {
        "schema": 1,
        "profile": profile,
        "contains_phi": False,
        "total_sources": len(data["sources"]),
        "commercial_ok_count": len(data["sources"]) - len(non_commercial),
        "non_commercial_count": len(non_commercial),
        "non_commercial_warnings": non_commercial,
        "by_target": {
            "movil+servidor": sum(1 for s in data["sources"] if s["target"] == "movil+servidor"),
            "solo_servidor": sum(1 for s in data["sources"] if s["target"] == "solo_servidor"),
            "cie10": sum(1 for s in data["sources"] if s["target"] == "cie10"),
        },
    }


def generate_attributions_markdown(registry_path: Path, out_path: Path) -> Path:
    """Genera `ATTRIBUTIONS.md` con trazabilidad legal de todas las fuentes del corpus."""
    data = load_sources_registry(registry_path)
    lines = [
        "# Atribuciones y Licencias del Corpus Clínico — MedNexo RAG",
        "",
        f"- **Última actualización**: `{data.get('updated_at', '')}`",
        "- **Garantía de privacidad**: `contains_phi = false` (cero datos de pacientes).",
        "",
        "| Fuente (`doc_id`) | Título | Editorial / Autor | Licencia | Uso permitido | Destino | SHA-256 (prefijo) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for src in sorted(data["sources"], key=lambda s: s["doc_id"]):
        lines.append(
            f"| `{src['doc_id']}` | {src['title']} | {src['publisher']} | "
            f"`{src['license']}` | `{src['allowed_use']}` | `{src['target']}` | "
            f"`{src['sha256'][:12]}` |"
        )
    lines.extend(["", "## Créditos completos", ""])
    for src in sorted(data["sources"], key=lambda s: s["doc_id"]):
        lines.append(f"- **{src['title']}**: {src['attribution']} ({src['url']})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
