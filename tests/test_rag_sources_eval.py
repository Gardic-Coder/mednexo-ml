from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mednexo_ml.rag.evaluate import (
    evaluate_rag,
    load_golden_set,
    make_sqlite_fts5_retriever,
    scan_pii_leaks,
    write_eval_reports,
)
from mednexo_ml.rag.pack import build_sqlite_rag
from mednexo_ml.rag.sources import (
    SourcesError,
    generate_attributions_markdown,
    validate_sources_registry,
)


def test_real_sources_registry_dev_and_production_gate(repo_root: Path, tmp_path: Path) -> None:
    registry = repo_root / "configs" / "sources.yaml"
    report = validate_sources_registry(registry, profile="dev")
    assert report["contains_phi"] is False
    assert report["total_sources"] == 18
    assert report["commercial_ok_count"] >= 3
    assert report["non_commercial_count"] >= 1

    # En perfil 'production' debe rechazar fuentes sin licencia comercial compatible (#220).
    with pytest.raises(SourcesError, match="production"):
        validate_sources_registry(registry, profile="production")

    attr_md = generate_attributions_markdown(registry, tmp_path / "ATTRIBUTIONS.md")
    text = attr_md.read_text(encoding="utf-8")
    assert "contains_phi = false" in text
    assert "cie10_catalogo" in text


def test_sources_registry_rejects_missing_license_or_phi(tmp_path: Path) -> None:
    bad = tmp_path / "bad_sources.yaml"
    bad.write_text(
        "schema: 1\nupdated_at: '2026-12-06'\ncontains_phi: true\nsources: []\n",
        encoding="utf-8",
    )
    with pytest.raises(SourcesError):
        validate_sources_registry(bad, profile="dev")


def test_pii_red_team_scanner() -> None:
    clean = ["El artesunato IV es primera línea en malaria grave por Plasmodium falciparum."]
    assert scan_pii_leaks(clean) == []

    dirty = ["Paciente Juan Perez, DNI: 12345678, correo juan.perez@clinica.org"]
    leaks = scan_pii_leaks(dirty)
    types = {item["type"] for item in leaks}
    assert "email" in types
    assert "dni_cedula" in types


def test_evaluate_rag_metrics_slices_abstention_and_reports(
    repo_root: Path, tmp_path: Path
) -> None:
    golden = load_golden_set(repo_root / "configs" / "eval_golden.jsonl")
    assert len(golden) >= 10

    def fake_retriever(query: str, top_k: int) -> list[dict]:
        q = query.lower()
        if "lasana" in q or "nginx" in q:
            return [
                {
                    "chunk_id": "low1",
                    "doc_id": "other",
                    "source_file": "other.pdf",
                    "page_start": 1,
                    "section": "General",
                    "summary": "Texto no relacionado.",
                    "text": "Texto no relacionado.",
                    "score": 0.42,
                }
            ]
        mapping = {
            "malaria": ("03_sandoval_m_24_29_2022", "artesunato y secuestro en malaria falciparum"),
            "falciparum": ("03_sandoval_m_24_29_2022", "secuestro microvascular P. falciparum"),
            "via aerea": ("atls_10a_ed_manual_en_espanol", "via aerea permeable en trauma"),
            "shock": ("atls_10a_ed_manual_en_espanol", "reanimacion shock hemorragico"),
            "soplos": (
                "bates_guia_de_exploracion_fisica_e_historia_clinica_12a_edicion",
                "soplo cardiaco auscultacion y bipedestacion",
            ),
            "peligro": ("ca_manual_estudiante_11_07", "signos de peligro general en nino"),
            "medicamentos": ("who_mhp_hps_eml_2022_02_spa", "lista modelo medicamento esencial"),
            "insuficiencia": (
                "farreras_rozman_medicina_interna_20a_ed_rozman_cardellach",
                "insuficiencia cardiaca fraccion de eyeccion",
            ),
            "cetoacidosis": (
                "farreras_rozman_medicina_interna_20a_ed_rozman_cardellach",
                "cetoacidosis diabetica manejo con insulina",
            ),
        }
        for key, (doc_id, text) in mapping.items():
            if key in q:
                return [
                    {
                        "chunk_id": f"cid_{key}",
                        "doc_id": doc_id,
                        "source_file": f"{doc_id}.pdf",
                        "page_start": 10,
                        "section": "Clinica",
                        "summary": text,
                        "text": text,
                        "score": 0.91,
                    }
                ]
        return []

    rep_mobile = evaluate_rag(golden, fake_retriever, platform="mobile_dlc")
    assert rep_mobile["gate"]["passed"] is True
    assert rep_mobile["metrics"]["recall_at_5"] == 1.0
    assert rep_mobile["metrics"]["citation_accuracy"] == 1.0
    assert rep_mobile["metrics"]["abstention_accuracy"] == 1.0
    assert rep_mobile["metrics"]["pii_leaks_count"] == 0
    assert rep_mobile["pwa_uses_dlc"] is False

    rep_server = evaluate_rag(golden, fake_retriever, platform="server_pwa")
    assert rep_server["counts"]["answerable"] > rep_mobile["counts"]["answerable"]
    assert rep_server["gate"]["passed"] is True

    json_p, md_p = write_eval_reports(rep_mobile, tmp_path / "eval_out")
    assert json_p.is_file()
    assert "Limitaciones y sesgos conocidos" in md_p.read_text(encoding="utf-8")


def test_sqlite_fts5_retriever_integration(tmp_path: Path) -> None:
    db_path = tmp_path / "mini.db"
    chunks = [
        {
            "chunk_id": "c1",
            "doc_id": "03_sandoval_m_24_29_2022",
            "source_file": "03-sandoval-m-24-29-2022.pdf",
            "page_start": 2,
            "page_end": 2,
            "section": "Tratamiento",
            "text": "El artesunato intravenoso es primera linea en malaria grave.",
            "metadata": {
                "specialty": "infectologia",
                "pathology": ["malaria grave"],
                "content_type": "tratamiento",
                "entities": ["artesunato"],
                "summary": "Artesunato de primera linea en malaria grave.",
            },
        }
    ]
    build_sqlite_rag(
        db_path,
        chunks=chunks,
        chunk_vectors=np.ones((1, 8), dtype=np.float32),
        cie10_rows=[],
        cie10_vectors=np.zeros((0, 8), dtype=np.float32),
        meta={"version": "0.1.0"},
    )
    retriever = make_sqlite_fts5_retriever(db_path)
    hits = retriever("tratamiento malaria artesunato", 3)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "c1"
