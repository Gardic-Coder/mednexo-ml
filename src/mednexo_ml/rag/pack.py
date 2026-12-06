"""Fase 4B–5 (#224): empaquetado SQLite `rag_ligero.db`, firma Ed25519, verificación y rollback."""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import sqlite3
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from mednexo_ml.hashing import sha256_file
from mednexo_ml.provenance.run import git_sha

_MANIFEST_SCHEMA_PATH = Path(__file__).with_name("manifest_schema.json")


class PackageError(RuntimeError):
    """Error de empaquetado, firma o verificación del RAG ligero."""


def _parse_semver(version: str) -> tuple[int, int, int]:
    parts = version.strip().lstrip("v").split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise PackageError(f"Versión SemVer inválida: {version}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def generate_ed25519_keypair() -> tuple[str, str]:
    """Genera un par de claves Ed25519 en formato PEM (privada, pública)."""
    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    public_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    return private_pem, public_pem


def _canonical_manifest_bytes(manifest: dict[str, Any]) -> bytes:
    unsigned = {k: v for k, v in manifest.items() if k != "signature_ed25519"}
    return json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sign_manifest(manifest: dict[str, Any], private_key_pem: str) -> str:
    """Firma el manifiesto canónico con Ed25519 y devuelve la firma en Base64."""
    key = serialization.load_pem_private_key(private_key_pem.encode("utf-8"), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise PackageError("La clave privada debe ser Ed25519.")
    sig = key.sign(_canonical_manifest_bytes(manifest))
    return base64.b64encode(sig).decode("ascii")


def verify_manifest_signature(manifest: dict[str, Any], public_key_pem: str) -> None:
    sig_b64 = manifest.get("signature_ed25519")
    if not isinstance(sig_b64, str) or not sig_b64:
        raise PackageError("El manifiesto no contiene firma Ed25519.")
    key = serialization.load_pem_public_key(public_key_pem.encode("utf-8"))
    if not isinstance(key, Ed25519PublicKey):
        raise PackageError("La clave pública debe ser Ed25519.")
    try:
        key.verify(base64.b64decode(sig_b64), _canonical_manifest_bytes(manifest))
    except (InvalidSignature, ValueError) as exc:
        raise PackageError("Firma Ed25519 inválida para manifest.json.") from exc


def validate_manifest_schema(manifest: dict[str, Any]) -> None:
    schema = json.loads(_MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=schema)


def build_sqlite_rag(
    db_path: Path,
    *,
    chunks: list[dict[str, Any]],
    chunk_vectors: np.ndarray,
    cie10_rows: list[dict[str, str]],
    cie10_vectors: np.ndarray,
    meta: dict[str, str],
) -> Path:
    """Construye `rag_ligero.db` con vectores float32 L2-normalizados + índices FTS5."""
    if len(chunks) != chunk_vectors.shape[0]:
        raise PackageError(f"Desajuste chunks/vectores: {len(chunks)} != {chunk_vectors.shape[0]}")
    if len(cie10_rows) != cie10_vectors.shape[0]:
        raise PackageError(
            f"Desajuste CIE-10/vectores: {len(cie10_rows)} != {cie10_vectors.shape[0]}"
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    try:
        conn.execute("PRAGMA page_size = 4096;")
        conn.execute("PRAGMA journal_mode = OFF;")
        conn.execute("PRAGMA synchronous = OFF;")

        conn.executescript(
            """
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                source_file TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                section TEXT NOT NULL,
                specialty TEXT,
                pathology_json TEXT NOT NULL,
                content_type TEXT,
                entities_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL
            );

            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                section,
                summary,
                text,
                entities_json,
                tokenize = 'unicode61 remove_diacritics 2'
            );

            CREATE TABLE cie10 (
                code TEXT PRIMARY KEY,
                code_0 TEXT,
                code_1 TEXT,
                code_2 TEXT,
                description TEXT NOT NULL,
                level INTEGER,
                source TEXT,
                embedding BLOB NOT NULL
            );

            CREATE VIRTUAL TABLE cie10_fts USING fts5(
                code,
                description,
                tokenize = 'unicode61 remove_diacritics 2'
            );

            CREATE INDEX idx_chunks_specialty ON chunks(specialty);
            CREATE INDEX idx_chunks_doc_id ON chunks(doc_id);
            """
        )

        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [(k, str(v)) for k, v in sorted(meta.items())],
        )

        chunk_records = []
        fts_records = []
        for chunk, vec in zip(chunks, chunk_vectors, strict=True):
            md = chunk.get("metadata") or {}
            pathology_json = json.dumps(md.get("pathology") or [], ensure_ascii=False)
            entities_json = json.dumps(md.get("entities") or [], ensure_ascii=False)
            summary = str(md.get("summary") or "")
            blob = np.asarray(vec, dtype="<f4").tobytes()
            chunk_records.append(
                (
                    chunk["chunk_id"],
                    chunk["doc_id"],
                    chunk["source_file"],
                    int(chunk["page_start"]),
                    int(chunk["page_end"]),
                    chunk["section"],
                    md.get("specialty"),
                    pathology_json,
                    md.get("content_type"),
                    entities_json,
                    summary,
                    chunk["text"],
                    blob,
                )
            )
            fts_records.append(
                (chunk["chunk_id"], chunk["section"], summary, chunk["text"], entities_json)
            )

        conn.executemany(
            """
            INSERT INTO chunks (
                chunk_id, doc_id, source_file, page_start, page_end, section,
                specialty, pathology_json, content_type, entities_json,
                summary, text, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            chunk_records,
        )
        conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, section, summary, text, entities_json) "
            "VALUES (?, ?, ?, ?, ?)",
            fts_records,
        )

        cie_records = []
        cie_fts = []
        for row, vec in zip(cie10_rows, cie10_vectors, strict=True):
            blob = np.asarray(vec, dtype="<f4").tobytes()
            level = int(row["level"]) if row.get("level") else None
            cie_records.append(
                (
                    row["code"],
                    row.get("code_0", ""),
                    row.get("code_1", ""),
                    row.get("code_2", ""),
                    row["description"],
                    level,
                    row.get("source", ""),
                    blob,
                )
            )
            cie_fts.append((row["code"], row["description"]))

        conn.executemany(
            """
            INSERT INTO cie10 (
                code, code_0, code_1, code_2, description, level, source, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            cie_records,
        )
        conn.executemany("INSERT INTO cie10_fts (code, description) VALUES (?, ?)", cie_fts)

        conn.commit()
        conn.execute("VACUUM;")
    finally:
        conn.close()

    tmp_db.replace(db_path)
    return db_path


def query_sqlite_rag(
    db_path: Path,
    query_vector: np.ndarray,
    *,
    top_k: int = 5,
    specialty: str | None = None,
) -> list[dict[str, Any]]:
    """Consulta vectorial por coseno sobre `rag_ligero.db` para verificación y eval."""
    q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(q))
    if norm > 0:
        q = q / norm

    conn = sqlite3.connect(db_path)
    try:
        sql = (
            "SELECT chunk_id, doc_id, source_file, page_start, page_end, section, "
            "specialty, summary, text, embedding FROM chunks"
        )
        params: tuple[Any, ...] = ()
        if specialty:
            sql += " WHERE specialty = ?"
            params = (specialty,)
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    if not rows:
        return []

    matrix = np.vstack([np.frombuffer(r[9], dtype="<f4") for r in rows])
    scores = matrix @ q
    top_indices = np.argsort(-scores)[:top_k]

    results = []
    for idx in top_indices:
        r = rows[int(idx)]
        results.append(
            {
                "chunk_id": r[0],
                "doc_id": r[1],
                "source_file": r[2],
                "page_start": r[3],
                "page_end": r[4],
                "section": r[5],
                "specialty": r[6],
                "summary": r[7],
                "text": r[8],
                "score": round(float(scores[int(idx)]), 6),
            }
        )
    return results


_FTS_STOPWORDS = frozenset(
    {
        "con",
        "como",
        "cual",
        "cuales",
        "del",
        "desde",
        "donde",
        "entre",
        "esta",
        "este",
        "estos",
        "estas",
        "hay",
        "las",
        "los",
        "mas",
        "para",
        "pero",
        "por",
        "que",
        "sin",
        "sobre",
        "sus",
        "una",
        "uno",
        "unos",
        "unas",
    }
)


def _build_fts_or_query(query_text: str, max_tokens: int = 8) -> str:
    tokens = [
        t
        for t in re.findall(r"[A-Za-zÁÉÍÓÚÜáéíóúüÑñ0-9]+", query_text.lower())
        if len(t) >= 3 and t not in _FTS_STOPWORDS
    ]
    if not tokens:
        return ""
    # Mantener orden de aparición sin duplicados
    unique_tokens = list(dict.fromkeys(tokens))[:max_tokens]
    return " OR ".join(f'"{t}"' for t in unique_tokens)


class SqliteRagIndex:
    """Índice en memoria sobre `chunks` + FTS5 BM25 en `rag_ligero.db` para búsqueda híbrida RRF."""

    def __init__(self, db_path: Path) -> None:
        if not db_path.is_file():
            raise FileNotFoundError(f"No existe la base SQLite: {db_path}")
        self.db_path = db_path
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, source_file, page_start, page_end, section, "
                "specialty, summary, text, embedding FROM chunks"
            ).fetchall()
        finally:
            conn.close()

        self._rows: list[dict[str, Any]] = []
        self._id_to_idx: dict[str, int] = {}
        vecs: list[np.ndarray] = []
        for idx, r in enumerate(rows):
            self._rows.append(
                {
                    "chunk_id": r[0],
                    "doc_id": r[1],
                    "source_file": r[2],
                    "page_start": r[3],
                    "page_end": r[4],
                    "section": r[5],
                    "specialty": r[6],
                    "summary": r[7],
                    "text": r[8],
                }
            )
            self._id_to_idx[r[0]] = idx
            vecs.append(np.frombuffer(r[9], dtype="<f4"))

        if vecs:
            mat = np.vstack(vecs).astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            self.matrix = (mat / norms).astype(np.float32)
        else:
            self.matrix = np.zeros((0, 0), dtype=np.float32)

    def _normalize_query(self, query_vector: np.ndarray) -> np.ndarray:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        return q

    def query_dense(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        specialty: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self._rows:
            return []
        q = self._normalize_query(query_vector)
        scores = self.matrix @ q
        if specialty:
            mask = np.array([r["specialty"] == specialty for r in self._rows], dtype=bool)
            if not np.any(mask):
                return []
            scores = np.where(mask, scores, -np.inf)

        k = min(top_k, len(self._rows))
        top_indices = np.argsort(-scores)[:k]
        results = []
        for idx in top_indices:
            i = int(idx)
            if not np.isfinite(scores[i]):
                continue
            results.append({**self._rows[i], "score": round(float(scores[i]), 6)})
        return results

    def _query_fts_ids(
        self, query_text: str, *, limit: int = 20, specialty: str | None = None
    ) -> list[str]:
        fts_q = _build_fts_or_query(query_text)
        if not fts_q:
            return []
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts) LIMIT ?",
                (fts_q, limit * 2 if specialty else limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

        ids = [r[0] for r in rows if r[0] in self._id_to_idx]
        if specialty:
            ids = [cid for cid in ids if self._rows[self._id_to_idx[cid]]["specialty"] == specialty]
        return ids[:limit]

    def query_hybrid(
        self,
        query_text: str,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
        dense_weight: float = 0.65,
        fts_weight: float = 0.35,
        specialty: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fusión híbrida RRF (coseno denso + SQLite FTS5 BM25) preservando `score` coseno real."""
        if not self._rows:
            return []

        q = self._normalize_query(query_vector)
        all_dense_scores = self.matrix @ q
        pool_k = min(len(self._rows), max(20, top_k * 4))

        if specialty:
            mask = np.array([r["specialty"] == specialty for r in self._rows], dtype=bool)
            if not np.any(mask):
                return []
            masked_scores = np.where(mask, all_dense_scores, -np.inf)
        else:
            masked_scores = all_dense_scores

        dense_indices = [
            int(i)
            for i in np.argsort(-masked_scores)[:pool_k]
            if np.isfinite(masked_scores[int(i)])
        ]
        fts_ids = self._query_fts_ids(query_text, limit=pool_k, specialty=specialty)

        rrf_scores: dict[int, float] = {}
        fts_ranks: dict[int, int] = {}
        for rank, idx in enumerate(dense_indices, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + dense_weight / (rrf_k + rank)

        for rank, cid in enumerate(fts_ids, 1):
            idx = self._id_to_idx[cid]
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + fts_weight / (rrf_k + rank)
            fts_ranks[idx] = rank

        ranked = sorted(
            rrf_scores.items(),
            key=lambda item: (item[1], float(all_dense_scores[item[0]])),
            reverse=True,
        )[:top_k]

        results = []
        for idx, rrf_val in ranked:
            results.append(
                {
                    **self._rows[idx],
                    "score": round(float(all_dense_scores[idx]), 6),
                    "rrf_score": round(float(rrf_val), 6),
                    "fts_rank": fts_ranks.get(idx),
                }
            )
        return results


def query_sqlite_rag_hybrid(
    db_path: Path,
    query_text: str,
    query_vector: np.ndarray,
    *,
    top_k: int = 5,
    rrf_k: int = 60,
    dense_weight: float = 0.65,
    fts_weight: float = 0.35,
    specialty: str | None = None,
) -> list[dict[str, Any]]:
    """Consulta híbrida RRF (denso + FTS5 BM25) de conveniencia sobre `rag_ligero.db`."""
    return SqliteRagIndex(db_path).query_hybrid(
        query_text,
        query_vector,
        top_k=top_k,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        fts_weight=fts_weight,
        specialty=specialty,
    )


def pack_release(
    artifacts_dir: Path,
    *,
    version: str = "0.1.0",
    previous_version: str | None = None,
    min_app: str = "0.2.0",
    max_compressed_mb: float = 150.0,
    private_key_pem: str | None = None,
    query_prefix: str = "query: ",
    passage_prefix: str = "passage: ",
    onnx_model_path: Path | None = None,
) -> dict[str, Any]:
    """Construye `rag_ligero.db`, lo comprime en `.tar.gz`, firma `manifest.json` y valida límites."""
    embed_report_path = artifacts_dir / "04_vectors" / "embed_report.json"
    if not embed_report_path.is_file():
        raise FileNotFoundError(
            f"No existe {embed_report_path}. Ejecuta primero la Fase 4A (embed)."
        )
    embed_report = json.loads(embed_report_path.read_text(encoding="utf-8"))
    if not embed_report.get("mobile"):
        raise PackageError("embed_report.json no contiene vectores móviles.")

    mobile_dir = artifacts_dir / "04_vectors" / "mobile"
    chunk_ids = json.loads((mobile_dir / "chunk_ids.json").read_text(encoding="utf-8"))
    cie10_codes = json.loads((mobile_dir / "cie10_codes.json").read_text(encoding="utf-8"))
    chunk_vectors = np.load(mobile_dir / "embeddings_chunks.npy")
    cie10_vectors = np.load(mobile_dir / "embeddings_cie10.npy")

    curated_map: dict[str, dict[str, Any]] = {}
    with (artifacts_dir / "03_curated" / "curated_movil_servidor.jsonl").open(
        "r", encoding="utf-8"
    ) as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                curated_map[row["chunk_id"]] = row
    chunks = [curated_map[cid] for cid in chunk_ids]

    cie_map: dict[str, dict[str, str]] = {}
    with (artifacts_dir / "00_validated" / "cie-10.clean.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        for row in csv.DictReader(fh):
            cie_map[row["code"]] = row
    cie10_rows = [cie_map[code] for code in cie10_codes]

    release_dir = artifacts_dir / "05_release" / f"v{version.lstrip('v')}"
    release_dir.mkdir(parents=True, exist_ok=True)
    db_path = release_dir / "rag_ligero.db"

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    meta = {
        "schema": "1",
        "version": version.lstrip("v"),
        "created_at": created_at,
        "mobile_model": embed_report["mobile"]["model"],
        "dimensions": str(embed_report["mobile"]["dimensions"]),
        "dtype": "float32",
        "normalization": "l2",
        "passage_prefix": passage_prefix,
        "query_prefix": query_prefix,
        "chunks_count": str(len(chunks)),
        "cie10_count": str(len(cie10_rows)),
    }
    build_sqlite_rag(
        db_path,
        chunks=chunks,
        chunk_vectors=chunk_vectors,
        cie10_rows=cie10_rows,
        cie10_vectors=cie10_vectors,
        meta=meta,
    )

    tar_name = f"rag_ligero_v{version.lstrip('v')}.tar.gz"
    tar_path = release_dir / tar_name
    tmp_tar = tar_path.with_suffix(".gz.tmp")
    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tar:
        tar.add(db_path, arcname="rag_ligero.db")
    tmp_tar.replace(tar_path)

    compressed_bytes = tar_path.stat().st_size
    max_bytes = int(max_compressed_mb * 1024 * 1024)
    if compressed_bytes > max_bytes:
        raise PackageError(
            f"El paquete ({compressed_bytes / (1024 * 1024):.1f} MB) supera el límite de "
            f"{max_compressed_mb} MB comprimidos."
        )

    onnx_artifact: dict[str, Any] | None = None
    if onnx_model_path is not None and onnx_model_path.is_file():
        onnx_artifact = {
            "filename": onnx_model_path.name,
            "sha256": sha256_file(onnx_model_path),
            "bytes": onnx_model_path.stat().st_size,
        }

    server_info = embed_report.get("server") or {
        "model": "BAAI/bge-m3",
        "dimensions": 1024,
        "normalization": "l2",
        "chunks_count": 0,
    }

    manifest: dict[str, Any] = {
        "schema": 1,
        "version": version.lstrip("v"),
        "previous_version": previous_version.lstrip("v") if previous_version else None,
        "created_at": created_at,
        "git_sha": git_sha(),
        "min_app": min_app,
        "platforms": ["android", "ios"],
        "pwa_uses_server": True,
        "models": {
            "server": {
                "id": server_info["model"],
                "dimensions": int(server_info["dimensions"]),
                "normalization": server_info.get("normalization", "l2"),
            },
            "mobile": {
                "id": embed_report["mobile"]["model"],
                "dimensions": int(embed_report["mobile"]["dimensions"]),
                "normalization": "l2",
                "dtype": "float32",
                "quantization": "int8",
                "passage_prefix": passage_prefix,
                "query_prefix": query_prefix,
            },
        },
        "counts": {
            "chunks_server": int(server_info.get("chunks_count", 0)),
            "chunks_mobile": len(chunks),
            "cie10_rows": len(cie10_rows),
        },
        "artifacts": {
            "rag_ligero_tarball": {
                "filename": tar_name,
                "sha256": sha256_file(tar_path),
                "bytes": compressed_bytes,
                "uncompressed_db_bytes": db_path.stat().st_size,
            },
            "onnx_model": onnx_artifact,
        },
        "signature_ed25519": None,
    }

    priv_pem = private_key_pem or os.environ.get("RAG_SIGNING_PRIVATE_KEY")
    if priv_pem:
        manifest["signature_ed25519"] = sign_manifest(manifest, priv_pem)

    validate_manifest_schema(manifest)
    manifest_path = release_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Actualizar índice de releases para rollback.
    index_path = artifacts_dir / "05_release" / "release_index.json"
    index = (
        json.loads(index_path.read_text(encoding="utf-8"))
        if index_path.is_file()
        else {"latest": None, "history": []}
    )
    if (
        index["latest"]
        and index["latest"] != manifest["version"]
        and index["latest"] not in index["history"]
    ):
        index["history"].append(index["latest"])
    index["latest"] = manifest["version"]
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    checksum_lines = [
        f"{sha256_file(p)}  {p.name}"
        for p in sorted([db_path, tar_path, manifest_path], key=lambda x: x.name)
    ]
    (release_dir / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    return {
        "release_dir": str(release_dir),
        "version": manifest["version"],
        "tarball": str(tar_path),
        "compressed_mb": round(compressed_bytes / (1024 * 1024), 2),
        "db_mb": round(db_path.stat().st_size / (1024 * 1024), 2),
        "signed": manifest["signature_ed25519"] is not None,
        "manifest": str(manifest_path),
    }


def verify_release(
    release_dir: Path,
    *,
    platform: str = "android",
    app_version: str = "0.2.0",
    public_key_pem: str | None = None,
    max_compressed_mb: float = 150.0,
) -> dict[str, Any]:
    """Verifica plataforma, `min_app`, firma Ed25519, SHA-256, tamaño e integridad SQLite."""
    norm_platform = platform.strip().lower()
    if norm_platform == "pwa":
        raise PackageError("La PWA no descarga el RAG ligero (DLC); debe usar el RAG de servidor.")

    manifest_path = release_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No existe {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest_schema(manifest)

    if norm_platform not in manifest["platforms"]:
        raise PackageError(
            f"Plataforma '{norm_platform}' no soportada por este paquete ({manifest['platforms']})."
        )

    if _parse_semver(app_version) < _parse_semver(manifest["min_app"]):
        raise PackageError(
            f"Versión de app {app_version} incompatible con min_app {manifest['min_app']}."
        )

    pub_pem = public_key_pem or os.environ.get("RAG_SIGNING_PUBLIC_KEY")
    if pub_pem:
        verify_manifest_signature(manifest, pub_pem)

    tar_meta = manifest["artifacts"]["rag_ligero_tarball"]
    tar_path = release_dir / tar_meta["filename"]
    if not tar_path.is_file():
        raise PackageError(f"Falta el paquete comprimido: {tar_path}")

    actual_bytes = tar_path.stat().st_size
    if actual_bytes > int(max_compressed_mb * 1024 * 1024):
        raise PackageError(f"Paquete supera {max_compressed_mb} MB.")

    actual_sha = sha256_file(tar_path)
    if actual_sha != tar_meta["sha256"]:
        raise PackageError(f"SHA-256 inválido: {actual_sha} != {tar_meta['sha256']}")

    db_path = release_dir / "rag_ligero.db"
    if db_path.is_file():
        conn = sqlite3.connect(db_path)
        try:
            integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
            if integrity != "ok":
                raise PackageError(f"SQLite corrupto: {integrity}")
            n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            n_cie10 = conn.execute("SELECT COUNT(*) FROM cie10").fetchone()[0]
            if n_chunks != manifest["counts"]["chunks_mobile"]:
                raise PackageError("Conteo de chunks en SQLite no coincide con manifest.json.")
            if n_cie10 != manifest["counts"]["cie10_rows"]:
                raise PackageError("Conteo de CIE-10 en SQLite no coincide con manifest.json.")
        finally:
            conn.close()

    return {
        "verified": True,
        "version": manifest["version"],
        "platform": norm_platform,
        "app_version": app_version,
        "signature_checked": pub_pem is not None,
        "sha256": actual_sha,
    }
