"""Fase 4A (#223): vectorización dual (servidor pgvector + móvil E5) y paridad de IDs."""

from __future__ import annotations

import csv
import gzip
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mednexo_ml.hashing import sha256_file


class EmbedError(RuntimeError):
    """Error durante la vectorización dual."""


class Embedder(Protocol):
    model_id: str
    dimensions: int

    def encode(self, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
        """Devuelve una matriz float32 de forma (N, dimensions) normalizada en L2."""


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def verify_vector_parity(
    vectors_a: np.ndarray,
    vectors_b: np.ndarray,
    *,
    min_mean_cosine: float = 0.99,
    min_worst_cosine: float = 0.95,
) -> dict[str, Any]:
    """Valida la paridad coseno entre dos backends (ej. GPU FP16 vs ONNX INT8)."""
    a = l2_normalize(vectors_a)
    b = l2_normalize(vectors_b)
    if a.shape != b.shape:
        raise EmbedError(f"Dimensiones incompatibles en paridad: {a.shape} != {b.shape}")
    cosines = np.sum(a * b, axis=1)
    mean_cos = float(np.mean(cosines))
    min_cos = float(np.min(cosines))
    passed = mean_cos >= min_mean_cosine and min_cos >= min_worst_cosine
    report = {
        "samples": int(a.shape[0]),
        "dimensions": int(a.shape[1]),
        "mean_cosine": round(mean_cos, 6),
        "min_cosine": round(min_cos, 6),
        "min_mean_threshold": min_mean_cosine,
        "min_worst_threshold": min_worst_cosine,
        "passed": passed,
    }
    if not passed:
        raise EmbedError(
            f"Paridad vectorial insuficiente: mean={mean_cos:.4f} (min {min_mean_cosine}), "
            f"worst={min_cos:.4f} (min {min_worst_cosine})"
        )
    return report


class SentenceTransformerEmbedder:
    """Wrapper sobre `sentence-transformers` para Colab GPU T4 o CPU."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        fp16: bool = True,
        local_files_only: bool = False,
    ) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - solo en entorno Colab/GPU
            raise ImportError(
                "Se requieren `sentence-transformers` y `torch` (`make install-colab`)."
            ) from exc

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.device = resolved_device
        model_kwargs: dict[str, Any] = {}
        if fp16 and resolved_device.startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.float16
        self._model = SentenceTransformer(
            model_id,
            device=resolved_device,
            model_kwargs=model_kwargs,
            local_files_only=local_files_only,
        )
        self.dimensions = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return l2_normalize(vecs)


class CachedEmbedder:
    """Wrapper LRU ligero sobre cualquier `Embedder` para evitar re-vectorizar frases repetidas."""

    def __init__(self, inner: Embedder, *, max_size: int = 1024) -> None:
        self._inner = inner
        self.model_id = inner.model_id
        self.dimensions = inner.dimensions
        self.max_size = max(1, max_size)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def encode(self, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)

        missing_texts: list[str] = []
        missing_seen: set[str] = set()
        for t in texts:
            if t in self._cache:
                self._cache.move_to_end(t)
                self.hits += 1
            else:
                self.misses += 1
                if t not in missing_seen:
                    missing_seen.add(t)
                    missing_texts.append(t)

        if missing_texts:
            new_vecs = self._inner.encode(missing_texts, batch_size=batch_size)
            for t, vec in zip(missing_texts, new_vecs, strict=True):
                self._cache[t] = vec
                self._cache.move_to_end(t)
                while len(self._cache) > self.max_size:
                    self._cache.popitem(last=False)

        return np.vstack([self._cache[t] for t in texts]).astype(np.float32)

    def clear_cache(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0


def render_pgvector_schema(server_dims: int = 1024) -> str:
    """Genera el DDL SQL para PostgreSQL + pgvector en el VPS."""
    return f"""-- Esquema PostgreSQL + pgvector para el RAG clínico de MedNexo (#223)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    target TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    section TEXT NOT NULL,
    specialty TEXT,
    content_type TEXT,
    metadata JSONB NOT NULL,
    text TEXT NOT NULL,
    embedding vector({server_dims}) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_hnsw
    ON rag_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_specialty
    ON rag_chunks (specialty);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_metadata_gin
    ON rag_chunks USING gin (metadata);

CREATE TABLE IF NOT EXISTS rag_cie10 (
    code TEXT PRIMARY KEY,
    code_0 TEXT,
    code_1 TEXT,
    code_2 TEXT,
    description TEXT NOT NULL,
    level INTEGER,
    source TEXT,
    embedding vector({server_dims}) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rag_cie10_hnsw
    ON rag_cie10 USING hnsw (embedding vector_cosine_ops);
"""


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero la Fase 3 (curate).")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _read_cie10(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero la Fase 0 (validate).")
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _format_chunk_for_embedding(chunk: dict[str, Any], prefix: str = "") -> str:
    meta = chunk.get("metadata") or {}
    spec = meta.get("specialty") or ""
    sec = chunk.get("section") or ""
    header = " | ".join(p for p in (spec, sec) if p)
    body = f"{header}\n{chunk['text']}" if header else chunk["text"]
    return f"{prefix}{body}"


def _format_cie10_for_embedding(row: dict[str, str], prefix: str = "") -> str:
    return f"{prefix}{row['code']} - {row['description']}"


def embed_corpus(
    artifacts_dir: Path,
    *,
    server_model: str = "BAAI/bge-m3",
    mobile_model: str = "intfloat/multilingual-e5-small",
    mobile_passage_prefix: str = "passage: ",
    server_batch_size: int = 64,
    mobile_batch_size: int = 128,
    include_cie10_server: bool = True,
    device: str | None = None,
    limit: int | None = None,
    skip_server: bool = False,
    skip_mobile: bool = False,
    server_embedder: Embedder | None = None,
    mobile_embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Ejecuta la Fase 4A: vectorización dual con los mismos `chunk_id`."""
    started = time.monotonic()
    curated_dir = artifacts_dir / "03_curated"
    cie10_path = artifacts_dir / "00_validated" / "cie-10.clean.csv"

    server_chunks = _read_jsonl(curated_dir / "curated_all.jsonl", limit=limit)
    mobile_chunks = _read_jsonl(curated_dir / "curated_movil_servidor.jsonl", limit=limit)
    cie10_rows = _read_cie10(cie10_path, limit=limit)

    # Garantizar paridad exacta de chunk_id entre móvil y servidor.
    server_id_set = {c["chunk_id"] for c in server_chunks}
    missing_in_server = [c["chunk_id"] for c in mobile_chunks if c["chunk_id"] not in server_id_set]
    if missing_in_server:
        raise EmbedError(
            f"{len(missing_in_server)} chunk_ids móviles no existen en curated_all.jsonl"
        )

    out_root = artifacts_dir / "04_vectors"
    server_dir = out_root / "server"
    mobile_dir = out_root / "mobile"
    server_dir.mkdir(parents=True, exist_ok=True)
    mobile_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": 1,
        "phase": "04_vectors",
        "chunk_id_parity_ok": True,
        "server": None,
        "mobile": None,
    }

    if not skip_server:
        s_emb = server_embedder or SentenceTransformerEmbedder(server_model, device=device)
        s_texts = [_format_chunk_for_embedding(c) for c in server_chunks]
        s_vecs = l2_normalize(s_emb.encode(s_texts, batch_size=server_batch_size))

        dump_path = server_dir / "rag_servidor_pgvector.jsonl.gz"
        tmp_dump = dump_path.with_suffix(".gz.tmp")
        with gzip.open(tmp_dump, "wt", encoding="utf-8") as gz:
            for chunk, vec in zip(server_chunks, s_vecs, strict=True):
                record = {
                    "type": "chunk",
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "source_file": chunk["source_file"],
                    "target": chunk["target"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "section": chunk["section"],
                    "metadata": chunk.get("metadata", {}),
                    "text": chunk["text"],
                    "embedding": [round(float(x), 6) for x in vec.tolist()],
                }
                gz.write(json.dumps(record, ensure_ascii=False) + "\n")

            if include_cie10_server and cie10_rows:
                cie_texts = [_format_cie10_for_embedding(r) for r in cie10_rows]
                cie_vecs = l2_normalize(s_emb.encode(cie_texts, batch_size=server_batch_size))
                for row, vec in zip(cie10_rows, cie_vecs, strict=True):
                    record = {
                        "type": "cie10",
                        "code": row["code"],
                        "code_0": row.get("code_0", ""),
                        "code_1": row.get("code_1", ""),
                        "code_2": row.get("code_2", ""),
                        "description": row["description"],
                        "level": int(row["level"]) if row.get("level") else None,
                        "source": row.get("source", ""),
                        "embedding": [round(float(x), 6) for x in vec.tolist()],
                    }
                    gz.write(json.dumps(record, ensure_ascii=False) + "\n")

        tmp_dump.replace(dump_path)
        schema_path = server_dir / "schema_pgvector.sql"
        schema_path.write_text(render_pgvector_schema(s_emb.dimensions), encoding="utf-8")

        report["server"] = {
            "model": s_emb.model_id,
            "dimensions": s_emb.dimensions,
            "normalization": "l2",
            "chunks_count": len(server_chunks),
            "cie10_count": len(cie10_rows) if include_cie10_server else 0,
            "dump_path": str(dump_path),
            "dump_sha256": sha256_file(dump_path),
            "dump_bytes": dump_path.stat().st_size,
            "schema_path": str(schema_path),
        }

    if not skip_mobile:
        m_emb = mobile_embedder or SentenceTransformerEmbedder(mobile_model, device=device)
        m_chunk_texts = [
            _format_chunk_for_embedding(c, prefix=mobile_passage_prefix) for c in mobile_chunks
        ]
        m_chunk_vecs = l2_normalize(m_emb.encode(m_chunk_texts, batch_size=mobile_batch_size))

        m_cie_texts = [
            _format_cie10_for_embedding(r, prefix=mobile_passage_prefix) for r in cie10_rows
        ]
        m_cie_vecs = l2_normalize(m_emb.encode(m_cie_texts, batch_size=mobile_batch_size))

        chunk_npy = mobile_dir / "embeddings_chunks.npy"
        cie_npy = mobile_dir / "embeddings_cie10.npy"
        np.save(chunk_npy, m_chunk_vecs.astype(np.float32))
        np.save(cie_npy, m_cie_vecs.astype(np.float32))

        (mobile_dir / "chunk_ids.json").write_text(
            json.dumps([c["chunk_id"] for c in mobile_chunks], ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (mobile_dir / "cie10_codes.json").write_text(
            json.dumps([r["code"] for r in cie10_rows], ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        report["mobile"] = {
            "model": m_emb.model_id,
            "dimensions": m_emb.dimensions,
            "normalization": "l2",
            "dtype": "float32",
            "passage_prefix": mobile_passage_prefix,
            "chunks_count": len(mobile_chunks),
            "cie10_count": len(cie10_rows),
            "chunks_npy": str(chunk_npy),
            "chunks_npy_sha256": sha256_file(chunk_npy),
            "cie10_npy": str(cie_npy),
            "cie10_npy_sha256": sha256_file(cie_npy),
        }

    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    (out_root / "embed_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
