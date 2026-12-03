"""Términos clínicos usados para medir recall en OCR y ASR.

La lista es deliberadamente corta y estable: sirve como smoke y como base para
ampliarla por especialidad en los sets golden.
"""

from __future__ import annotations

CLINICAL_TERMS = (
    "cefalea",
    "disnea",
    "fiebre",
    "tos seca",
    "dolor abdominal",
    "hipertensión arterial",
    "diabetes mellitus",
    "migraña",
    "losartán",
    "metformina",
    "omeprazol",
    "acetaminofén",
    "ibuprofeno",
    "penicilina",
    "hemoglobina",
    "hematocrito",
    "leucocitos",
    "plaquetas",
    "glicemia",
    "creatinina",
    "colesterol",
    "triglicéridos",
    "potasio",
    "sodio",
)
