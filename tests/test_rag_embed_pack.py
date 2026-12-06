from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from mednexo_ml.rag.embed import EmbedError, embed_corpus, l2_normalize, verify_vector_parity
from mednexo_ml.rag.pack import (
    PackageError,
    generate_ed25519_keypair,
    pack_release,
    query_sqlite_rag,
    verify_release,
)


class _DeterministicEmbedder:
    """Embedder determinista en CPU basado en hashing de texto para tests rápidos."""

    def __init__(self, model_id: str, dimensions: int) -> None:
        self.model_id = model_id
        self.dimensions = dimensions
        self.seen_texts: list[str] = []

    def encode(self, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
        self.seen_texts.extend(texts)
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")
            rng = np.random.default_rng(seed)
            rows.append(rng.standard_normal(self.dimensions, dtype=np.float32))
        return l2_normalize(np.vstack(rows))


def _seed_curated_artifacts(artifacts_dir: Path) -> None:
    (artifacts_dir / "00_validated").mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "03_curated").mkdir(parents=True, exist_ok=True)

    (artifacts_dir / "00_validated" / "cie-10.clean.csv").write_text(
        "code,code_0,code_1,code_2,code_3,code_4,description,level,source\n"
        "B50.0,A00-B99,B50-B64,B50,B50.0,,Paludismo cerebral por Plasmodium falciparum,3,icd\n"
        "U07.1,U00-U99,U00-U49,U07,U07.1,,COVID-19 virus identificado,3,oms-post-2019\n",
        encoding="utf-8",
    )

    c_movil = {
        "chunk_id": "aaa1111122223333",
        "doc_id": "guia_malaria",
        "source_file": "guia_malaria.pdf",
        "source_sha256": "abc",
        "target": "movil+servidor",
        "page_start": 4,
        "page_end": 4,
        "section": "Tratamiento",
        "chunk_index": 0,
        "token_count": 120,
        "has_table": False,
        "text": "El artesunato intravenoso es el tratamiento de primera línea en malaria grave.",
        "metadata": {
            "specialty": "infectologia",
            "pathology": ["malaria grave"],
            "content_type": "tratamiento",
            "entities": ["artesunato", "Plasmodium falciparum"],
            "summary": "Artesunato IV como primera línea en malaria grave.",
        },
    }
    c_solo = {
        "chunk_id": "bbb4444455556666",
        "doc_id": "farreras",
        "source_file": "Farreras.pdf",
        "source_sha256": "def",
        "target": "solo_servidor",
        "page_start": 100,
        "page_end": 101,
        "section": "Cardiología",
        "chunk_index": 0,
        "token_count": 200,
        "has_table": False,
        "text": "Insuficiencia cardíaca con fracción de eyección reducida.",
        "metadata": {
            "specialty": "cardiologia",
            "pathology": ["insuficiencia cardiaca"],
            "content_type": "diagnostico",
            "entities": ["IECA", "betabloqueantes"],
            "summary": "Manejo de insuficiencia cardíaca.",
        },
    }

    (artifacts_dir / "03_curated" / "curated_all.jsonl").write_text(
        json.dumps(c_movil, ensure_ascii=False)
        + "\n"
        + json.dumps(c_solo, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (artifacts_dir / "03_curated" / "curated_movil_servidor.jsonl").write_text(
        json.dumps(c_movil, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def test_vector_parity_check() -> None:
    rng = np.random.default_rng(7)
    base = l2_normalize(rng.standard_normal((16, 384)).astype(np.float32))
    tiny_noise = l2_normalize(base + rng.normal(0, 0.002, base.shape).astype(np.float32))
    res = verify_vector_parity(base, tiny_noise, min_mean_cosine=0.99, min_worst_cosine=0.95)
    assert res["passed"] is True

    bad = l2_normalize(rng.standard_normal((16, 384)).astype(np.float32))
    with pytest.raises(EmbedError):
        verify_vector_parity(base, bad)


def test_embed_pack_sign_query_and_verify_end_to_end(tmp_path: Path) -> None:
    _seed_curated_artifacts(tmp_path)
    srv_emb = _DeterministicEmbedder("BAAI/bge-m3", 64)
    mob_emb = _DeterministicEmbedder("intfloat/multilingual-e5-small", 32)

    emb_report = embed_corpus(
        tmp_path,
        server_embedder=srv_emb,
        mobile_embedder=mob_emb,
    )
    assert emb_report["chunk_id_parity_ok"] is True
    assert emb_report["server"]["chunks_count"] == 2
    assert emb_report["server"]["cie10_count"] == 2
    assert emb_report["mobile"]["chunks_count"] == 1
    assert emb_report["mobile"]["cie10_count"] == 2
    assert all(t.startswith("passage: ") for t in mob_emb.seen_texts)

    # Verificar que el dump pgvector se descomprime y contiene chunks + CIE-10.
    with gzip.open(emb_report["server"]["dump_path"], "rt", encoding="utf-8") as gz:
        server_rows = [json.loads(line) for line in gz]
    assert len(server_rows) == 4
    assert (tmp_path / "04_vectors" / "server" / "schema_pgvector.sql").is_file()

    # Empaquetar y firmar con Ed25519.
    priv_pem, pub_pem = generate_ed25519_keypair()
    rel = pack_release(
        tmp_path,
        version="0.1.0",
        min_app="0.2.0",
        private_key_pem=priv_pem,
    )
    release_dir = Path(rel["release_dir"])
    assert rel["signed"] is True

    # Verificar consulta vectorial real sobre rag_ligero.db.
    q_vec = mob_emb.encode(
        [
            "passage: infectologia | Tratamiento\nEl artesunato intravenoso es el tratamiento de primera línea en malaria grave."
        ]
    )[0]
    hits = query_sqlite_rag(release_dir / "rag_ligero.db", q_vec, top_k=1)
    assert hits[0]["chunk_id"] == "aaa1111122223333"
    assert hits[0]["score"] > 0.99

    # Verificación válida en Android e iOS.
    v_android = verify_release(
        release_dir, platform="android", app_version="0.2.0", public_key_pem=pub_pem
    )
    assert v_android["verified"] is True
    assert v_android["signature_checked"] is True

    # Rechazar PWA explícitamente (#224 Épica 7).
    with pytest.raises(PackageError, match="PWA"):
        verify_release(release_dir, platform="pwa", app_version="0.2.0", public_key_pem=pub_pem)

    # Rechazar versión de app incompatible con min_app.
    with pytest.raises(PackageError, match="min_app"):
        verify_release(release_dir, platform="android", app_version="0.1.9", public_key_pem=pub_pem)

    # Rechazar paquete alterado (hash inválido).
    tar_path = Path(rel["tarball"])
    tar_path.write_bytes(tar_path.read_bytes() + b"tampered")
    with pytest.raises(PackageError, match="SHA-256"):
        verify_release(release_dir, platform="android", app_version="0.2.0", public_key_pem=pub_pem)
