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
from mednexo_ml.rag.embed import (
    EmbedError,
    embed_corpus,
    l2_normalize,
    render_pgvector_schema,
    verify_vector_parity,
)
from mednexo_ml.rag.evaluate import (
    evaluate_rag,
    load_golden_set,
    make_sqlite_fts5_retriever,
    scan_pii_leaks,
    write_eval_reports,
)
from mednexo_ml.rag.extract import extract_corpus, extract_pdf_to_markdown
from mednexo_ml.rag.field_mapper import (
    build_anchor_index,
    evaluate_field_mapper,
    extract_vitals_regex,
    load_test_cases,
    map_clinical_text,
    segment_clinical_text,
)
from mednexo_ml.rag.pack import (
    PackageError,
    build_sqlite_rag,
    generate_ed25519_keypair,
    pack_release,
    query_sqlite_rag,
    sign_manifest,
    verify_manifest_signature,
    verify_release,
)
from mednexo_ml.rag.sources import (
    SourcesError,
    generate_attributions_markdown,
    load_sources_registry,
    validate_sources_registry,
)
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
    "EmbedError",
    "OpenRouterClient",
    "PackageError",
    "SourcesError",
    "build_anchor_index",
    "build_sqlite_rag",
    "chunk_corpus",
    "chunk_markdown",
    "classify_target",
    "clean_cie10",
    "collect_artifact_files",
    "compare_models_pilot",
    "curate_corpus",
    "embed_corpus",
    "estimate_curation_cost",
    "evaluate_field_mapper",
    "evaluate_rag",
    "extract_corpus",
    "extract_pdf_to_markdown",
    "extract_vitals_regex",
    "generate_attributions_markdown",
    "generate_ed25519_keypair",
    "inspect_pdf",
    "l2_normalize",
    "load_golden_set",
    "load_sources_registry",
    "load_test_cases",
    "make_doc_id",
    "make_sqlite_fts5_retriever",
    "map_clinical_text",
    "pack_release",
    "query_sqlite_rag",
    "render_pgvector_schema",
    "repair_pdf",
    "scan_pii_leaks",
    "segment_clinical_text",
    "sign_manifest",
    "sync_artifacts_to_hf",
    "validate_corpus",
    "validate_sources_registry",
    "verify_manifest_signature",
    "verify_release",
    "verify_vector_parity",
    "write_eval_reports",
]
