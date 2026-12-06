"""Fase 1: extracción determinista de PDFs digitales a Markdown con PyMuPDF4LLM."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from mednexo_ml.hashing import sha256_file
from mednexo_ml.rag.validate import make_doc_id


def _has_matching_header(md_path: Path, expected_sha256: str) -> bool:
    if not md_path.is_file():
        return False
    try:
        with md_path.open("r", encoding="utf-8") as fh:
            first_line = fh.readline().strip()
    except OSError:
        return False
    return first_line == f"<!-- source_sha256:{expected_sha256} -->"


def extract_pdf_to_markdown(
    pdf_path: Path,
    out_md: Path,
    *,
    doc_id: str,
    source_file: str,
    source_sha256: str,
    batch_pages: int = 25,
    min_chars_per_page: int = 40,
    resume: bool = True,
) -> dict[str, Any]:
    """Extrae un PDF a Markdown en bloques de páginas para mantener bajo consumo de RAM."""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    if resume and _has_matching_header(out_md, source_sha256):
        return {
            "doc_id": doc_id,
            "source_file": source_file,
            "source_sha256": source_sha256,
            "markdown_path": str(out_md),
            "markdown_sha256": sha256_file(out_md),
            "skipped_resume": True,
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }

    try:
        import pymupdf
        import pymupdf4llm
    except ImportError as exc:  # pragma: no cover - solo si falta [local]
        raise ImportError(
            "Se requieren `pymupdf` y `pymupdf4llm` (`make install-local`) para la Fase 1."
        ) from exc

    empty_pages: list[int] = []
    tmp_md = out_md.with_suffix(".md.tmp")

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        with tmp_md.open("w", encoding="utf-8") as fh:
            fh.write(f"<!-- source_sha256:{source_sha256} -->\n")
            fh.write(f"<!-- doc_id:{doc_id} -->\n")
            fh.write(f"<!-- source_file:{source_file} -->\n\n")

            for start in range(0, total_pages, batch_pages):
                end = min(start + batch_pages, total_pages)
                page_indices = list(range(start, end))
                chunks = pymupdf4llm.to_markdown(
                    doc,
                    pages=page_indices,
                    page_chunks=True,
                    show_progress=False,
                    use_ocr=False,
                )
                for offset, chunk in enumerate(chunks):
                    page_num = start + offset + 1
                    text = (chunk.get("text") or "").strip() if isinstance(chunk, dict) else ""
                    if len(text) < min_chars_per_page:
                        empty_pages.append(page_num)
                    fh.write(f"<!-- page:{page_num} -->\n")
                    if text:
                        fh.write(text)
                        fh.write("\n")
                    fh.write("\n")
                gc.collect()

    tmp_md.replace(out_md)

    return {
        "doc_id": doc_id,
        "source_file": source_file,
        "source_sha256": source_sha256,
        "markdown_path": str(out_md),
        "markdown_sha256": sha256_file(out_md),
        "total_pages": total_pages,
        "empty_pages_count": len(empty_pages),
        "empty_pages": empty_pages,
        "skipped_resume": False,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


def extract_corpus(
    artifacts_dir: Path,
    *,
    batch_pages: int = 25,
    min_chars_per_page: int = 40,
    resume: bool = True,
    only: list[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Ejecuta la Fase 1 leyendo los documentos validados de `validation_report.json`."""
    validation_path = artifacts_dir / "00_validated" / "validation_report.json"
    if not validation_path.is_file():
        raise FileNotFoundError(
            f"No existe {validation_path}. Ejecuta primero la Fase 0 (validate)."
        )

    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    docs = validation.get("documents", [])

    if only:
        wanted = {item.lower() for item in only}
        docs = [
            d
            for d in docs
            if d["source_file"].lower() in wanted
            or d["doc_id"].lower() in wanted
            or make_doc_id(d["source_file"]) in wanted
        ]
    if limit is not None:
        docs = docs[:limit]

    md_dir = artifacts_dir / "01_markdown"
    md_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for doc_meta in docs:
        effective_pdf = Path(doc_meta["effective_pdf"])
        doc_id = doc_meta["doc_id"]
        out_md = md_dir / f"{doc_id}.md"
        info = extract_pdf_to_markdown(
            effective_pdf,
            out_md,
            doc_id=doc_id,
            source_file=doc_meta["source_file"],
            source_sha256=doc_meta["source_sha256"],
            batch_pages=batch_pages,
            min_chars_per_page=min_chars_per_page,
            resume=resume,
        )
        info["target"] = doc_meta["target"]
        results.append(info)

    report = {
        "schema": 1,
        "phase": "01_markdown",
        "totals": {
            "documents": len(results),
            "skipped_resume": sum(1 for r in results if r.get("skipped_resume")),
            "empty_pages": sum(r.get("empty_pages_count", 0) for r in results),
            "elapsed_seconds": round(sum(r.get("elapsed_seconds", 0.0) for r in results), 2),
        },
        "documents": results,
    }
    report_path = md_dir / "extraction_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
