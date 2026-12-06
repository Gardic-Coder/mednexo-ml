"""Pipeline de construcción, curación, vectorización y evaluación del RAG clínico.

Los módulos de cada fase se implementan según la Épica 4 de Proyecto-Clinico:
- #220 (E4-01): registro de fuentes y licencias del corpus clínico.
- #221 (E4-02): validación, extracción a Markdown, limpieza y chunking semántico.
- #222 (E4-03): curación Batch con OpenRouter y metadatos JSON.
- #223 (E4-04): vectorización dual (servidor + ONNX ligero) y manifiesto.
- #224 (E4-05): empaquetado, firma y publicación del RAG ligero y dump pgvector.
- #225 (E4-06): evaluación de recuperación y seguridad del RAG.
"""

from __future__ import annotations

from mednexo_ml.rag.chunk import chunk_corpus, chunk_markdown
from mednexo_ml.rag.curate import (
    CurationError,
    OpenRouterClient,
    compare_models_pilot,
    curate_corpus,
    estimate_curation_cost,
)
from mednexo_ml.rag.extract import extract_corpus, extract_pdf_to_markdown
from mednexo_ml.rag.sync import collect_artifact_files, sync_artifacts_to_hf
from mednexo_ml.rag.validate import (
    classify_target,
    clean_cie10,
    inspect_pdf,
    make_doc_id,
    repair_pdf,
    validate_corpus,
)

__all__ = [
    "CurationError",
    "OpenRouterClient",
    "chunk_corpus",
    "chunk_markdown",
    "classify_target",
    "clean_cie10",
    "collect_artifact_files",
    "compare_models_pilot",
    "curate_corpus",
    "estimate_curation_cost",
    "extract_corpus",
    "extract_pdf_to_markdown",
    "inspect_pdf",
    "make_doc_id",
    "repair_pdf",
    "sync_artifacts_to_hf",
    "validate_corpus",
]
