"""QA del dataset sintético: spans, cobertura, duplicados, leakage y PII."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from mednexo_ml.eval.metrics import normalize, soft_normalize
from mednexo_ml.synth.templates import TemplateSpec
from mednexo_ml.synth.values import valid_record_id

SPAN_STATUSES = frozenset({"exact", "uncertain", "missing", "empty"})
SPLITS = ("train", "valid", "test")

_SPANISH_MARKERS = (
    "paciente",
    "fecha",
    "diagnostico",
    "tratamiento",
    "medicamento",
    "consulta",
    "hospital",
    "servicio",
    "evolucion",
    "de",
    "la",
    "el",
    "con",
    "sin",
    "para",
    "por",
    "del",
    "los",
    "las",
    "en",
    "y",
)

_PHONE_RE = re.compile(r"^0412-\d{3}\.\d{2}\.\d{2}$")


class SyntheticDataError(ValueError):
    """El dataset no cumple el contrato de calidad."""


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def looks_spanish(text: str) -> bool:
    normalized = soft_normalize(text)
    token_hits = sum(
        1 for marker in _SPANISH_MARKERS if re.search(rf"\b{re.escape(marker)}\b", normalized)
    )
    if token_hits >= 2:
        return True
    # El ruido OCR puede romper palabras ("Paci.ente"): se acepta una segunda
    # señal más laxa, escalada al tamaño del documento para no dar falsos
    # positivos en notas largas ni exigir de más en una línea corta.
    minimum = max(2, min(5, len(normalized) // 120))
    return sum(1 for marker in _SPANISH_MARKERS if marker in normalized) >= minimum


def _span_of(payload: Any) -> tuple[int, int] | None:
    if payload is None:
        return None
    if (
        not isinstance(payload, (list, tuple))
        or len(payload) != 2
        or not all(isinstance(item, int) for item in payload)
    ):
        raise SyntheticDataError(f"span inválido: {payload!r}")
    return int(payload[0]), int(payload[1])


def validate_record(record: dict[str, Any], template: TemplateSpec) -> list[str]:
    """Valida un registro contra su plantilla. Devuelve errores, no lanza."""
    errors: list[str] = []
    prefix = str(record.get("id") or "<sin id>")
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        return [f"{prefix}: 'text' vacío"]
    if not looks_spanish(text):
        errors.append(f"{prefix}: el texto no parece español")

    fields = record.get("fields")
    if not isinstance(fields, dict):
        return [f"{prefix}: 'fields' debe ser un objeto"]

    expected_ids = set(template.field_ids)
    got_ids = set(fields)
    if expected_ids != got_ids:
        missing = sorted(expected_ids - got_ids)
        extra = sorted(got_ids - expected_ids)
        if missing:
            errors.append(f"{prefix}: faltan campos {missing[:5]}")
        if extra:
            errors.append(f"{prefix}: campos desconocidos {extra[:5]}")

    empty_fields = set(record.get("empty_fields") or [])
    pii_expected = {field.field_id for field in template.fields if field.pii}
    pii_got = set(record.get("pii_fields") or [])
    if pii_expected != pii_got:
        errors.append(f"{prefix}: pii_fields no coincide con la plantilla")

    field_map = template.field_map()
    for field_id, payload in fields.items():
        spec = field_map.get(field_id)
        if spec is None or not isinstance(payload, dict):
            continue
        status = payload.get("status")
        value = payload.get("value")
        if status not in SPAN_STATUSES:
            errors.append(f"{prefix}.{field_id}: estado inválido {status!r}")
            continue
        if not isinstance(value, str):
            errors.append(f"{prefix}.{field_id}: 'value' debe ser texto")
            continue

        if status in {"empty", "missing"}:
            if value:
                errors.append(f"{prefix}.{field_id}: estado {status} con valor no vacío")
            if payload.get("span") is not None:
                errors.append(f"{prefix}.{field_id}: estado {status} con span")
            if status == "empty" and field_id not in empty_fields:
                errors.append(f"{prefix}.{field_id}: vacío no declarado en empty_fields")
            if spec.required and status == "missing":
                errors.append(f"{prefix}.{field_id}: campo obligatorio marcado missing")
            continue

        if not value:
            errors.append(f"{prefix}.{field_id}: estado {status} con valor vacío")
            continue
        try:
            span = _span_of(payload.get("span"))
        except SyntheticDataError as exc:
            errors.append(f"{prefix}.{field_id}: {exc}")
            continue
        if span is None:
            errors.append(f"{prefix}.{field_id}: estado {status} sin span")
            continue
        start, end = span
        if not (0 <= start <= end <= len(text)):
            errors.append(f"{prefix}.{field_id}: span fuera de rango {span}")
        elif text[start:end] != value:
            errors.append(f"{prefix}.{field_id}: text[start:end] != value")
        is_identifier = spec.type == "identifier" or spec.role == "patient_id"
        if status == "exact" and is_identifier and not valid_record_id(value):
            errors.append(f"{prefix}.{field_id}: identificador con checksum inválido")
        if status == "exact" and spec.role == "patient_phone" and not _PHONE_RE.match(value):
            errors.append(f"{prefix}.{field_id}: teléfono sintético inválido")

    expected_sha = record.get("text_sha256")
    if expected_sha and expected_sha != text_sha256(text):
        errors.append(f"{prefix}: text_sha256 no coincide")

    return errors


def audit_records(
    records: list[dict[str, Any]],
    templates: list[TemplateSpec],
) -> dict[str, Any]:
    """Audita el dataset completo y devuelve un informe serializable."""
    by_id = {template.template_id: template for template in templates}
    errors: list[str] = []
    statuses: Counter[str] = Counter()
    coverage_templates: Counter[str] = Counter()
    coverage_fields: Counter[str] = Counter()
    coverage_types: Counter[str] = Counter()
    spans_total = 0

    hashes_by_split: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    templates_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    seen_ids: set[str] = set()
    pii_fields: set[str] = set()
    language_ok = 0

    for record in records:
        identifier = str(record.get("id") or "")
        if not identifier:
            errors.append("registro sin id")
            continue
        if identifier in seen_ids:
            errors.append(f"{identifier}: id duplicado")
        seen_ids.add(identifier)

        template = by_id.get(str(record.get("template_id")))
        if template is None:
            errors.append(f"{identifier}: plantilla desconocida {record.get('template_id')!r}")
            continue

        split = str(record.get("split"))
        if split not in SPLITS:
            errors.append(f"{identifier}: split inválido {split!r}")
        else:
            templates_by_split[split].add(template.template_id)
            hashes_by_split[split][text_sha256(str(record.get("text") or ""))] += 1

        coverage_templates[template.template_id] += 1
        for field in template.fields:
            payload = (record.get("fields") or {}).get(field.field_id) or {}
            status = payload.get("status")
            statuses[str(status)] += 1
            if status in {"exact", "uncertain"}:
                coverage_fields[field.field_id] += 1
                coverage_types[field.type] += 1
                spans_total += 1
            if field.pii:
                pii_fields.add(field.field_id)

        if looks_spanish(str(record.get("text") or "")):
            language_ok += 1

        errors.extend(validate_record(record, template))

    for template in templates:
        if coverage_templates[template.template_id] == 0:
            errors.append(f"plantilla sin documentos: {template.template_id}")
        for field in template.fields:
            if field.required and coverage_fields[field.field_id] == 0:
                errors.append(f"campo obligatorio sin cobertura: {field.field_id}")

    duplicates_within = {
        split: sum(count - 1 for count in counter.values() if count > 1)
        for split, counter in hashes_by_split.items()
    }
    cross_split: dict[str, list[str]] = {}
    for left in SPLITS:
        for right in SPLITS:
            if left >= right:
                continue
            shared = set(hashes_by_split[left]) & set(hashes_by_split[right])
            if shared:
                cross_split[f"{left}-{right}"] = sorted(shared)[:10]
                errors.append(f"texto duplicado entre {left} y {right}: {len(shared)}")

    for left in SPLITS:
        for right in SPLITS:
            if left >= right:
                continue
            shared = templates_by_split[left] & templates_by_split[right]
            if shared:
                errors.append(f"plantilla compartida entre {left} y {right}: {sorted(shared)}")

    total_duplicates = sum(duplicates_within.values())
    if records and total_duplicates / len(records) > 0.01:
        errors.append(f"demasiados duplicados dentro de un split: {total_duplicates}")

    return {
        "ok": not errors,
        "errors": errors[:100],
        "documents": len(records),
        "spans": {
            "total": spans_total,
            "exact": statuses.get("exact", 0),
            "uncertain": statuses.get("uncertain", 0),
            "missing": statuses.get("missing", 0),
            "empty": statuses.get("empty", 0),
        },
        "coverage": {
            "templates": dict(sorted(coverage_templates.items())),
            "fields": dict(sorted(coverage_fields.items())),
            "types": dict(sorted(coverage_types.items())),
        },
        "duplicates": {
            "within_split": duplicates_within,
            "cross_split": cross_split,
        },
        "leakage": {
            "templates_by_split": {
                split: sorted(values) for split, values in templates_by_split.items()
            }
        },
        "language": {
            "spanish": language_ok,
            "total": len(records),
        },
        "pii": {
            "synthetic_only": True,
            "fields": sorted(pii_fields),
        },
    }


def assert_clean(audit: dict[str, Any]) -> None:
    if audit.get("ok"):
        return
    errors = audit.get("errors") or ["QA falló"]
    raise SyntheticDataError("; ".join(errors[:5]))


def soft_hash(text: str) -> str:
    """Hash laxo para comparar textos ignorando tildes y mayúsculas."""
    return hashlib.sha256(soft_normalize(text).encode("utf-8")).hexdigest()
