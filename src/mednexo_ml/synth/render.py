"""Renderizador multi-layout con proyección exacta de spans."""

from __future__ import annotations

import random
from dataclasses import dataclass

from mednexo_ml.synth.templates import FieldSpec, SectionSpec, TemplateSpec


class RenderError(ValueError):
    """No se pudo renderizar el documento sin perder la alineación."""


@dataclass(frozen=True)
class RenderedDocument:
    text: str
    spans: dict[str, tuple[int, int]]
    empty_fields: tuple[str, ...]
    layout: str


class _Builder:
    def __init__(self) -> None:
        self._parts: list[str] = []
        self._length = 0

    def literal(self, text: str) -> None:
        self._parts.append(text)
        self._length += len(text)

    def value(self, field: FieldSpec, text: str) -> tuple[int, int]:
        start = self._length
        self._parts.append(text)
        self._length += len(text)
        return start, self._length

    def text(self) -> str:
        return "".join(self._parts)


def _section_order(template: TemplateSpec, rng: random.Random) -> list[SectionSpec]:
    fixed = [section for section in template.sections if section.fixed]
    movable = [section for section in template.sections if not section.fixed]
    rng.shuffle(movable)
    return fixed + movable


def _style_for(section: SectionSpec, layout: str) -> str:
    if layout == "narrative":
        return "narrative"
    if layout == "table":
        return "table"
    return section.style


def _render_table(
    builder: _Builder,
    section: SectionSpec,
    values: dict[str, str],
    empties: set[str],
    spans: dict[str, tuple[int, int]],
) -> None:
    builder.literal(f"| {section.title} | |\n")
    builder.literal("| --- | --- |\n")
    for field in section.fields:
        builder.literal(f"| {field.label} | ")
        if field.field_id in empties:
            builder.literal("No registrado |\n")
        else:
            spans[field.field_id] = builder.value(field, values[field.field_id])
            builder.literal(" |\n")


def _render_bullets(
    builder: _Builder,
    section: SectionSpec,
    values: dict[str, str],
    empties: set[str],
    spans: dict[str, tuple[int, int]],
) -> None:
    builder.literal(f"{section.title.upper()}\n")
    for field in section.fields:
        builder.literal(f"- {field.label}: ")
        if field.field_id in empties:
            builder.literal("No registrado\n")
        else:
            spans[field.field_id] = builder.value(field, values[field.field_id])
            builder.literal("\n")


def _render_narrative(
    builder: _Builder,
    section: SectionSpec,
    values: dict[str, str],
    empties: set[str],
    spans: dict[str, tuple[int, int]],
) -> None:
    builder.literal(f"{section.title.upper()}. ")
    for index, field in enumerate(section.fields):
        if index:
            builder.literal(" ")
        builder.literal(f"{field.label}: ")
        if field.field_id in empties:
            builder.literal("No registrado.")
        else:
            spans[field.field_id] = builder.value(field, values[field.field_id])
            builder.literal(".")
    builder.literal("\n")


def render_document(
    template: TemplateSpec,
    values: dict[str, str],
    *,
    layout: str = "mixed",
    rng: random.Random | None = None,
    empty_fields: set[str] | None = None,
) -> RenderedDocument:
    """Renderiza un documento y devuelve los spans de cada campo.

    `layout` es `narrative`, `table` o `mixed`. En `mixed` se respeta el estilo
    declarado por cada sección; en los otros dos se fuerza uno solo.
    """
    if layout not in {"narrative", "table", "mixed"}:
        raise RenderError(f"layout desconocido: {layout}")
    rng = rng or random.Random(0)
    empties = set(empty_fields or ())

    required = {field.field_id for field in template.fields if field.required}
    missing = required - {field_id for field_id, value in values.items() if value}
    if missing:
        raise RenderError(f"faltan campos obligatorios: {', '.join(sorted(missing))}")

    for field_id in empties:
        field = template.field_map().get(field_id)
        if field is None:
            raise RenderError(f"campo vacío desconocido: {field_id}")
        if field.required:
            raise RenderError(f"no se puede vaciar un campo obligatorio: {field_id}")

    builder = _Builder()
    builder.literal(f"{template.name.upper()}\n")
    spans: dict[str, tuple[int, int]] = {}

    for section in _section_order(template, rng):
        style = _style_for(section, layout)
        if style == "table":
            _render_table(builder, section, values, empties, spans)
        elif style == "bullets":
            _render_bullets(builder, section, values, empties, spans)
        else:
            _render_narrative(builder, section, values, empties, spans)
        builder.literal("\n")

    builder.literal(
        "---\n"
        "Documento sintético generado para investigación. "
        "No contiene datos reales de pacientes.\n"
    )

    text = builder.text()
    for field_id, (start, end) in spans.items():
        if text[start:end] != values[field_id]:
            raise RenderError(f"span desalineado para '{field_id}'")

    return RenderedDocument(
        text=text,
        spans=spans,
        empty_fields=tuple(sorted(empties)),
        layout=layout,
    )
