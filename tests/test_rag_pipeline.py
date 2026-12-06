from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from mednexo_ml.hub import HubClient
from mednexo_ml.rag.chunk import chunk_corpus, chunk_markdown
from mednexo_ml.rag.sync import collect_artifact_files, sync_artifacts_to_hf
from mednexo_ml.rag.validate import classify_target, clean_cie10, make_doc_id


def test_make_doc_id_and_routing() -> None:
    assert make_doc_id("ATLS 10a Ed Manual en español.pdf") == "atls_10a_ed_manual_en_espanol"
    assert (
        classify_target("Farreras_Rozman_Medicina_Interna_20a_ed.pdf", ["*Farreras*"])
        == "solo_servidor"
    )
    assert classify_target("Bates_Guia_12a.pdf", ["*Farreras*"]) == "movil+servidor"
    assert classify_target("WHO-MHP-HPS-EML-2022.02-spa.pdf", ["*Farreras*"]) == "movil+servidor"


def test_clean_cie10_deduplicates_and_adds_recent_codes(tmp_path: Path) -> None:
    src = tmp_path / "cie-10.csv"
    src.write_text(
        "code,code_0,code_1,code_2,code_3,code_4,description,level,source\n"
        "A00,A00-B99,A00-A09,A00,,,Cólera,2,icdcode.info\n"
        "A00,A00-B99,A00-A09,A00,,,Cólera duplicado,2,icdcode.info\n"
        ",,,,,,,0,icdcode.info\n",
        encoding="utf-8",
    )
    dst = tmp_path / "cie-10.clean.csv"
    summary = clean_cie10(src, dst)

    assert summary["duplicates_removed"] == 1
    assert summary["empty_skipped"] == 1
    assert "U07.1" in summary["added_recent_codes"]
    assert "U07.2" in summary["added_recent_codes"]

    with dst.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    codes = {row["code"] for row in rows}
    assert "A00" in codes
    assert "U07.1" in codes


def test_chunk_markdown_cleans_prunes_and_is_deterministic() -> None:
    md = "\n".join(
        [
            "<!-- source_sha256:abc123 -->",
            "<!-- page:1 -->",
            "Manual Clínico Encabezado Repetido",
            "# Índice general",
            "Capítulo 1 .......... 10",
            "Capítulo 2 .......... 25",
            "1",
            "<!-- page:2 -->",
            "Manual Clínico Encabezado Repetido",
            "# Capítulo 1: Hipertensión Arterial",
            "La hipertensión arte-",
            "rial sistémica es uno de los principales factores de riesgo cardio-",
            "vascular modificables en adultos y requiere valoración clínica integral.",
            "",
            "| Estadio | PAS (mmHg) | PAD (mmHg) |",
            "| --- | --- | --- |",
            "| Normal | < 120 | < 80 |",
            "| Grado 1 | 140-159 | 90-99 |",
            "2",
            "<!-- page:3 -->",
            "Manual Clínico Encabezado Repetido",
            "## Tratamiento farmacológico",
            "Los IECA, ARA-II, calcioantagonistas y diuréticos tiazídicos constituyen "
            "fármacos de primera línea en el manejo de la hipertensión esencial no complicada. "
            "La elección depende de comorbilidades como diabetes, nefropatía o insuficiencia.",
            "3",
            "<!-- page:4 -->",
            "Manual Clínico Encabezado Repetido",
            "# Bibliografía",
            "1. Organización Mundial de la Salud. Guía técnica 2021.",
            "2. Sociedad Europea de Cardiología. Consenso 2023.",
            "4",
        ]
    )

    chunks_a, stats_a = chunk_markdown(
        md,
        doc_id="guia_hta",
        source_file="guia_hta.pdf",
        source_sha256="abc123",
        target="movil+servidor",
        target_tokens=80,
        max_tokens=120,
        overlap_tokens=15,
        min_chunk_tokens=15,
    )
    chunks_b, _ = chunk_markdown(
        md,
        doc_id="guia_hta",
        source_file="guia_hta.pdf",
        source_sha256="abc123",
        target="movil+servidor",
        target_tokens=80,
        max_tokens=120,
        overlap_tokens=15,
        min_chunk_tokens=15,
    )

    assert chunks_a == chunks_b
    assert len(chunks_a) >= 2
    assert stats_a["pruned_sections_count"] == 2
    full_text = "\n".join(c["text"] for c in chunks_a)
    assert "arterial" in full_text
    assert "cardiovascular" in full_text
    assert "Encabezado Repetido" not in full_text
    assert "Consenso 2023" not in full_text
    assert any(c["has_table"] for c in chunks_a)
    assert all(c["target"] == "movil+servidor" for c in chunks_a)
    assert chunks_a[0]["page_start"] == 2


def test_chunk_corpus_splits_targets_and_writes_checksums(tmp_path: Path) -> None:
    md_dir = tmp_path / "01_markdown"
    md_dir.mkdir(parents=True)
    md1 = md_dir / "bates.md"
    md2 = md_dir / "farreras.md"
    md1.write_text(
        "<!-- page:1 -->\n# Exploración física\n"
        "La anamnesis y la exploración física estructurada permiten orientar "
        "el diagnóstico diferencial en atención primaria y urgencias clínicas.\n",
        encoding="utf-8",
    )
    md2.write_text(
        "<!-- page:10 -->\n# Medicina interna\n"
        "El abordaje diagnóstico de las enfermedades sistémicas complejas exige "
        "integrar hallazgos clínicos, bioquímicos e imagenológicos secuenciales.\n",
        encoding="utf-8",
    )
    (md_dir / "extraction_report.json").write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "doc_id": "bates",
                        "source_file": "Bates.pdf",
                        "source_sha256": "111",
                        "target": "movil+servidor",
                        "markdown_path": str(md1),
                    },
                    {
                        "doc_id": "farreras",
                        "source_file": "Farreras.pdf",
                        "source_sha256": "222",
                        "target": "solo_servidor",
                        "markdown_path": str(md2),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    report = chunk_corpus(tmp_path, min_chunk_tokens=15)
    assert report["totals"]["chunks_movil_servidor"] == 1
    assert report["totals"]["chunks_solo_servidor"] == 1
    assert (tmp_path / "02_chunks" / "SHA256SUMS").is_file()


def test_sync_artifacts_excludes_repaired_pdfs_by_default(tmp_path: Path) -> None:
    (tmp_path / "00_validated" / "pdfs_repaired").mkdir(parents=True)
    (tmp_path / "00_validated" / "pdfs_repaired" / "big.pdf").write_bytes(b"%PDF")
    (tmp_path / "00_validated" / "cie-10.clean.csv").write_text("code\nU07.1\n", encoding="utf-8")
    (tmp_path / "02_chunks").mkdir(parents=True)
    (tmp_path / "02_chunks" / "chunks_all.jsonl").write_text("{}\n", encoding="utf-8")

    default_files = collect_artifact_files(tmp_path, include_repaired_pdfs=False)
    assert all(p.suffix != ".pdf" for p in default_files)

    all_files = collect_artifact_files(tmp_path, include_repaired_pdfs=True)
    assert any(p.name == "big.pdf" for p in all_files)

    class _FakeApi:
        def __init__(self) -> None:
            self.uploaded: list[str] = []

        def create_repo(self, **kwargs: object) -> dict:
            return {"ok": True}

        def upload_file(self, **kwargs: object) -> dict:
            self.uploaded.append(str(kwargs["path_in_repo"]))
            return {"ok": True}

    api = _FakeApi()
    hub = HubClient(token="x", api=api)
    res = sync_artifacts_to_hf(tmp_path, repo_id="Gardic/mednexo-rag", version_prefix="v1", hub=hub)
    assert res["files_count"] == 2
    assert "v1/02_chunks/chunks_all.jsonl" in api.uploaded


def test_synthetic_pdf_validation_and_extraction(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("pymupdf4llm")

    from mednexo_ml.rag.extract import extract_pdf_to_markdown
    from mednexo_ml.rag.validate import inspect_pdf

    pdf_path = tmp_path / "sample_clinico.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Guia Clinica de Urgencias\n\n"
        "Evaluacion inicial de la via aerea, ventilacion y circulacion en trauma agudo.",
    )
    doc.new_page()  # Página 2 vacía (simula página sin texto/escaneada)
    doc.save(pdf_path)
    doc.close()

    info = inspect_pdf(pdf_path, min_chars_per_page=20, auto_repair=False)
    assert info["total_pages"] == 2
    assert info["text_pages"] == 1
    assert info["empty_pages"] == [2]
    assert info["needs_ocr"] is True

    out_md = tmp_path / "sample_clinico.md"
    ext = extract_pdf_to_markdown(
        pdf_path,
        out_md,
        doc_id=info["doc_id"],
        source_file=info["source_file"],
        source_sha256=info["source_sha256"],
        min_chars_per_page=20,
    )
    assert ext["total_pages"] == 2
    assert ext["empty_pages"] == [2]
    content = out_md.read_text(encoding="utf-8")
    assert "<!-- page:1 -->" in content
    assert "<!-- page:2 -->" in content

    # Verificar que --resume salta la re-extracción.
    ext2 = extract_pdf_to_markdown(
        pdf_path,
        out_md,
        doc_id=info["doc_id"],
        source_file=info["source_file"],
        source_sha256=info["source_sha256"],
        resume=True,
    )
    assert ext2["skipped_resume"] is True
