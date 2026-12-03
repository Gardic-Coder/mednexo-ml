"""Generación de dataset clínico sintético con spans exactos."""

from mednexo_ml.synth.templates import (
    FieldSpec,
    SectionSpec,
    TemplateError,
    TemplateSpec,
    load_templates,
    total_fields,
)

__all__ = [
    "FieldSpec",
    "SectionSpec",
    "TemplateError",
    "TemplateSpec",
    "load_templates",
    "total_fields",
]
