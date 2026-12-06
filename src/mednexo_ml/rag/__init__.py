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
