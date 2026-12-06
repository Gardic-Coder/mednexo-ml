"""Fase 0: validación, reparación de PDFs digitales y limpieza del catálogo CIE-10."""

from __future__ import annotations

import csv
import fnmatch
import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

from mednexo_ml.hashing import sha256_file

# Códigos OMS post-2019 (COVID-19) que suelen faltar en tablas CIE-10 anteriores a 2020.
RECENT_CIE10_CODES: tuple[dict[str, str], ...] = (
    {
        "code": "U07.1",
        "code_0": "U00-U99",
        "code_1": "U00-U49",
        "code_2": "U07",
        "code_3": "U07.1",
        "code_4": "",
        "description": "COVID-19, virus identificado",
        "level": "3",
        "source": "oms-post-2019",
    },
    {
        "code": "U07.2",
        "code_0": "U00-U99",
        "code_1": "U00-U49",
        "code_2": "U07",
        "code_3": "U07.2",
        "code_4": "",
        "description": "COVID-19, virus no identificado",
        "level": "3",
        "source": "oms-post-2019",
    },
    {
        "code": "U09.9",
        "code_0": "U00-U99",
        "code_1": "U00-U49",
        "code_2": "U09",
        "code_3": "U09.9",
        "code_4": "",
        "description": "Condición de salud posterior a COVID-19, no especificada",
        "level": "3",
        "source": "oms-post-2019",
    },
    {
        "code": "U10.9",
        "code_0": "U00-U99",
        "code_1": "U00-U49",
        "code_2": "U10",
        "code_3": "U10.9",
        "code_4": "",
        "description": "Síndrome inflamatorio multisistémico asociado con COVID-19, no especificado",
        "level": "3",
        "source": "oms-post-2019",
    },
    {
        "code": "U12.9",
        "code_0": "U00-U99",
        "code_1": "U00-U49",
        "code_2": "U12",
        "code_3": "U12.9",
        "code_4": "",
        "description": "Vacunas contra la COVID-19 causantes de efectos adversos en su uso terapéutico",
        "level": "3",
        "source": "oms-post-2019",
    },
)


def make_doc_id(filename: str) -> str:
    """Genera un identificador ASCII determinista y estable a partir del nombre del archivo."""
    stem = Path(filename).stem
    normalized = unicodedata.normalize("NFKD", stem)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only).strip("_")
    return slug or "document"


def classify_target(
    filename: str,
    solo_servidor_patterns: list[str] | tuple[str, ...] | None = None,
    default_target: str = "movil+servidor",
) -> str:
    """Clasifica un PDF en 'solo_servidor' o 'movil+servidor' según patrones configurables."""
    patterns = solo_servidor_patterns or ("*Farreras*",)
    lower_name = filename.lower()
    for pattern in patterns:
        if fnmatch.fnmatchcase(lower_name, pattern.lower()):
            return "solo_servidor"
    return default_target


def check_pdf_syntax_warnings(pdf_path: Path) -> list[str]:
    """Usa `pdfinfo` (si existe en el sistema) para detectar advertencias estructurales."""
    if shutil.which("pdfinfo") is None:
        return []
    result = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    warnings = [line.strip() for line in result.stderr.splitlines() if line.strip()]
    return warnings


def repair_pdf(src: Path, dst: Path) -> str:
    """Repara un PDF usando `qpdf` si está instalado o PyMuPDF como respaldo en Python."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".pdf.tmp")

    qpdf_bin = shutil.which("qpdf")
    if qpdf_bin is not None:
        result = subprocess.run(
            [qpdf_bin, str(src), str(tmp_dst)],
            capture_output=True,
            text=True,
            check=False,
        )
        # qpdf devuelve 0 (OK) o 3 (éxito con advertencias reparadas).
        if result.returncode in (0, 3) and tmp_dst.is_file() and tmp_dst.stat().st_size > 0:
            tmp_dst.replace(dst)
            return "qpdf"
        if tmp_dst.exists():
            tmp_dst.unlink()

    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - solo si falta [local]
        raise ImportError(
            "Se requiere `qpdf` o `pymupdf` (`make install-local`) para reparar PDFs."
        ) from exc

    with pymupdf.open(src) as doc:
        doc.save(tmp_dst, garbage=4, deflate=True, clean=True)
    tmp_dst.replace(dst)
    return "pymupdf"


def inspect_pdf(
    pdf_path: Path,
    *,
    min_chars_per_page: int = 40,
    solo_servidor_patterns: list[str] | tuple[str, ...] | None = None,
    default_target: str = "movil+servidor",
    repair_dir: Path | None = None,
    auto_repair: bool = True,
) -> dict[str, Any]:
    """Valida un PDF: checksum, advertencias, reparación opcional y páginas con/sin texto."""
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - solo si falta [local]
        raise ImportError(
            "Se requiere `pymupdf` para inspeccionar PDFs. Ejecuta `make install-local`."
        ) from exc

    source_sha = sha256_file(pdf_path)
    syntax_warnings = check_pdf_syntax_warnings(pdf_path)

    effective_pdf = pdf_path
    repaired = False
    repair_method: str | None = None

    if auto_repair and syntax_warnings and repair_dir is not None:
        repaired_path = repair_dir / pdf_path.name
        if not repaired_path.is_file():
            repair_method = repair_pdf(pdf_path, repaired_path)
        else:
            repair_method = "cached"
        effective_pdf = repaired_path
        repaired = True

    empty_pages: list[int] = []
    total_chars = 0
    with pymupdf.open(effective_pdf) as doc:
        total_pages = len(doc)
        for index in range(total_pages):
            text = doc.load_page(index).get_text("text").strip()
            total_chars += len(text)
            if len(text) < min_chars_per_page:
                empty_pages.append(index + 1)

    text_pages = total_pages - len(empty_pages)
    empty_ratio = round(len(empty_pages) / total_pages, 4) if total_pages else 0.0

    return {
        "doc_id": make_doc_id(pdf_path.name),
        "source_file": pdf_path.name,
        "source_path": str(pdf_path),
        "source_sha256": source_sha,
        "effective_pdf": str(effective_pdf),
        "size_bytes": pdf_path.stat().st_size,
        "target": classify_target(pdf_path.name, solo_servidor_patterns, default_target),
        "total_pages": total_pages,
        "text_pages": text_pages,
        "empty_pages_count": len(empty_pages),
        "empty_pages": empty_pages,
        "empty_ratio": empty_ratio,
        "total_chars": total_chars,
        "needs_ocr": len(empty_pages) > 0,
        "syntax_warnings": syntax_warnings,
        "repaired": repaired,
        "repair_method": repair_method,
    }


def clean_cie10(src_csv: Path, dst_csv: Path) -> dict[str, Any]:
    """Limpia el catálogo CIE-10 (UTF-8 NFC, deduplicación y códigos OMS recientes)."""
    if not src_csv.is_file():
        raise FileNotFoundError(f"No existe el catálogo CIE-10: {src_csv}")

    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    seen_codes: set[str] = set()
    cleaned_rows: list[dict[str, str]] = []
    duplicates_removed = 0
    empty_skipped = 0

    with src_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "code" not in reader.fieldnames:
            raise ValueError(f"Columnas inválidas en {src_csv}: {reader.fieldnames}")
        fieldnames = list(reader.fieldnames)

        for raw in reader:
            row = {
                key: unicodedata.normalize("NFC", (raw.get(key) or "").strip())
                for key in fieldnames
            }
            code = row.get("code", "")
            if not code:
                empty_skipped += 1
                continue
            if code in seen_codes:
                duplicates_removed += 1
                continue
            seen_codes.add(code)
            cleaned_rows.append(row)

    added_recent: list[str] = []
    for entry in RECENT_CIE10_CODES:
        if entry["code"] not in seen_codes:
            row = {key: entry.get(key, "") for key in fieldnames}
            cleaned_rows.append(row)
            seen_codes.add(entry["code"])
            added_recent.append(entry["code"])

    tmp_dst = dst_csv.with_suffix(".csv.tmp")
    with tmp_dst.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows)
    tmp_dst.replace(dst_csv)

    return {
        "source_csv": str(src_csv),
        "output_csv": str(dst_csv),
        "source_sha256": sha256_file(src_csv),
        "output_sha256": sha256_file(dst_csv),
        "total_rows": len(cleaned_rows),
        "duplicates_removed": duplicates_removed,
        "empty_skipped": empty_skipped,
        "added_recent_codes": added_recent,
    }


def validate_corpus(
    pdfs_dir: Path,
    cie10_csv: Path,
    artifacts_dir: Path,
    *,
    min_chars_per_page: int = 40,
    solo_servidor_patterns: list[str] | tuple[str, ...] | None = None,
    default_target: str = "movil+servidor",
    auto_repair: bool = True,
    only: list[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Ejecuta la Fase 0 completa sobre PDFs y CIE-10 y guarda `validation_report.json`."""
    out_dir = artifacts_dir / "00_validated"
    repair_dir = out_dir / "pdfs_repaired"
    out_dir.mkdir(parents=True, exist_ok=True)

    cie10_summary = clean_cie10(cie10_csv, out_dir / "cie-10.clean.csv")

    pdf_files = sorted(pdfs_dir.glob("*.pdf"), key=lambda p: p.name.lower())
    if only:
        wanted = {item.lower() for item in only}
        pdf_files = [
            p for p in pdf_files if p.name.lower() in wanted or make_doc_id(p.name) in wanted
        ]
    if limit is not None:
        pdf_files = pdf_files[:limit]

    documents: list[dict[str, Any]] = []
    for pdf_path in pdf_files:
        info = inspect_pdf(
            pdf_path,
            min_chars_per_page=min_chars_per_page,
            solo_servidor_patterns=solo_servidor_patterns,
            default_target=default_target,
            repair_dir=repair_dir,
            auto_repair=auto_repair,
        )
        documents.append(info)

    report = {
        "schema": 1,
        "phase": "00_validated",
        "cie10": cie10_summary,
        "totals": {
            "documents": len(documents),
            "pages": sum(d["total_pages"] for d in documents),
            "text_pages": sum(d["text_pages"] for d in documents),
            "empty_pages": sum(d["empty_pages_count"] for d in documents),
            "repaired_documents": sum(1 for d in documents if d["repaired"]),
            "movil_servidor_docs": sum(1 for d in documents if d["target"] == "movil+servidor"),
            "solo_servidor_docs": sum(1 for d in documents if d["target"] == "solo_servidor"),
        },
        "documents": documents,
    }

    report_path = out_dir / "validation_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
