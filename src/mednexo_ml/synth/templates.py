"""Carga y validación del esquema de plantillas clínicas v0."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "templates"
SCHEMA_PATH = PACKAGE_DIR / "schema" / "template.schema.json"

FIELD_TYPES = frozenset({"text", "integer", "decimal", "date", "datetime", "identifier", "enum"})


class TemplateError(ValueError):
    """Plantilla inválida."""


@dataclass(frozen=True)
class FieldSpec:
    field_id: str
    label: str
    description: str
    type: str
    cardinality: str = "one"
    required: bool = True
    enum: tuple[str, ...] | None = None
    role: str | None = None
    group: str | None = None
    pii: bool = False
    unit: str | None = None


@dataclass(frozen=True)
class SectionSpec:
    section_id: str
    title: str
    fields: tuple[FieldSpec, ...]
    style: str = "narrative"
    fixed: bool = False


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    name: str
    version: str
    sections: tuple[SectionSpec, ...]
    description: str = ""
    language: str = "es"

    @property
    def fields(self) -> tuple[FieldSpec, ...]:
        return tuple(field for section in self.sections for field in section.fields)

    @property
    def field_ids(self) -> tuple[str, ...]:
        return tuple(field.field_id for field in self.fields)

    def field_map(self) -> dict[str, FieldSpec]:
        return {field.field_id: field for field in self.fields}


def _schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _parse_field(raw: dict[str, Any], source: str) -> FieldSpec:
    if raw.get("cardinality", "one") != "one":
        raise TemplateError(
            f"{source}: '{raw.get('field_id')}': cardinality='many' no está soportada en v0"
        )
    enum = raw.get("enum")
    if raw["type"] == "enum" and not enum:
        raise TemplateError(f"{source}: '{raw['field_id']}': type=enum requiere 'enum'")
    return FieldSpec(
        field_id=raw["field_id"],
        label=raw["label"],
        description=raw["description"],
        type=raw["type"],
        cardinality=raw.get("cardinality", "one"),
        required=raw.get("required", True),
        enum=tuple(enum) if enum else None,
        role=raw.get("role"),
        group=raw.get("group"),
        pii=raw.get("pii", False),
        unit=raw.get("unit"),
    )


def validate_template_data(data: Any, source: str = "<memoria>") -> None:
    """Valida contra el JSON Schema y las reglas que el esquema no expresa."""
    try:
        jsonschema.validate(data, _schema())
    except jsonschema.ValidationError as exc:
        raise TemplateError(f"{source}: {exc.message}") from exc

    section_ids = [section["section_id"] for section in data["sections"]]
    if len(set(section_ids)) != len(section_ids):
        raise TemplateError(f"{source}: section_id duplicado")

    field_ids = [field["field_id"] for section in data["sections"] for field in section["fields"]]
    if len(set(field_ids)) != len(field_ids):
        raise TemplateError(f"{source}: field_id duplicado")

    for section in data["sections"]:
        for field in section["fields"]:
            if field.get("cardinality", "one") != "one":
                raise TemplateError(
                    f"{source}: '{field['field_id']}': cardinality='many' no está soportada en v0"
                )
            if field["type"] == "enum" and not field.get("enum"):
                raise TemplateError(f"{source}: '{field['field_id']}': type=enum requiere 'enum'")


def parse_template(data: dict[str, Any], source: str = "<memoria>") -> TemplateSpec:
    validate_template_data(data, source)
    sections = tuple(
        SectionSpec(
            section_id=section["section_id"],
            title=section["title"],
            fields=tuple(_parse_field(field, source) for field in section["fields"]),
            style=section.get("style", "narrative"),
            fixed=section.get("fixed", False),
        )
        for section in data["sections"]
    )
    return TemplateSpec(
        template_id=data["template_id"],
        name=data["name"],
        version=data["version"],
        sections=sections,
        description=data.get("description", ""),
        language=data["language"],
    )


def load_template(path: str | Path) -> TemplateSpec:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TemplateError(f"{source}: JSON inválido: {exc.msg}") from exc
    return parse_template(data, str(source))


def load_templates(directory: str | Path | None = None) -> list[TemplateSpec]:
    """Carga todas las plantillas de un directorio, ordenadas por id."""
    root = Path(directory) if directory is not None else TEMPLATE_DIR
    if not root.is_dir():
        raise TemplateError(f"no existe el directorio de plantillas: {root}")

    templates = [load_template(path) for path in sorted(root.glob("*.json"))]
    if not templates:
        raise TemplateError(f"no hay plantillas en {root}")

    ids = [template.template_id for template in templates]
    if len(set(ids)) != len(ids):
        raise TemplateError(f"{root}: template_id duplicado")
    return sorted(templates, key=lambda template: template.template_id)


@lru_cache(maxsize=64)
def template_to_dict(template: TemplateSpec) -> dict[str, Any]:
    """Serializa una plantilla validada al mismo contrato JSON de entrada."""
    sections: list[dict[str, Any]] = []
    for section in template.sections:
        fields: list[dict[str, Any]] = []
        for field in section.fields:
            item: dict[str, Any] = {
                "field_id": field.field_id,
                "label": field.label,
                "description": field.description,
                "type": field.type,
                "cardinality": field.cardinality,
                "required": field.required,
            }
            if field.enum:
                item["enum"] = list(field.enum)
            if field.role:
                item["role"] = field.role
            if field.group:
                item["group"] = field.group
            if field.pii:
                item["pii"] = True
            if field.unit:
                item["unit"] = field.unit
            fields.append(item)
        payload: dict[str, Any] = {
            "section_id": section.section_id,
            "title": section.title,
            "style": section.style,
            "fields": fields,
        }
        if section.fixed:
            payload["fixed"] = True
        sections.append(payload)

    payload = {
        "template_id": template.template_id,
        "name": template.name,
        "description": template.description,
        "version": template.version,
        "language": template.language,
        "sections": sections,
    }
    validate_template_data(payload, template.template_id)
    return payload


def total_fields(templates: list[TemplateSpec]) -> int:
    return sum(len(template.fields) for template in templates)
