"""Fase 2: limpieza de Markdown, poda de ruido y chunking semántico determinista."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mednexo_ml.hashing import sha256_file

DEFAULT_PRUNE_HEADINGS: tuple[str, ...] = (
    "indice",
    "indice general",
    "indice alfabetico",
    "indice analitico",
    "tabla de contenido",
    "contenido",
    "sumario",
    "bibliografia",
    "referencias",
    "referencias bibliograficas",
    "agradecimientos",
    "prefacio",
    "prologo",
    "derechos de autor",
    "copyright",
    "creditos",
)

_PAGE_RE = re.compile(r"<!--\s*page:(\d+)\s*-->")
_META_COMMENT_RE = re.compile(r"<!--\s*(?:source_sha256|doc_id|source_file):.*?-->\s*")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*(?:[-–—]\s*)?\d{1,4}(?:\s*[-–—])?\s*$")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-zÁÉÍÓÚÜáéíóúüÑñ])-\n([a-záéíóúüñ])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Block:
    page: int
    section: str
    text: str
    is_table: bool


def estimate_tokens(text: str) -> int:
    """Estimación determinista y offline de tokens para texto clínico en español."""
    words = re.findall(r"\S+", text)
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.35)))


def normalize_heading(text: str) -> str:
    """Normaliza un título para comparar contra patrones de poda (sin acentos/numeración)."""
    cleaned = re.sub(r"[*_`#]", "", text).strip()
    cleaned = re.sub(
        r"^(?:(?:cap[ií]tulo|secci[oó]n|anexo)\s+(?:\d+|[IVXivx]+)|(?:\d+(?:\.\d+)*|[IVX]+)(?=[\.\-\):]))[\.\-\):]*\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    normalized = unicodedata.normalize("NFKD", cleaned)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", ascii_only).strip(" :.-")


def should_prune_heading(heading: str, prune_headings: tuple[str, ...] | list[str]) -> bool:
    norm = normalize_heading(heading)
    if not norm:
        return False
    for pat in prune_headings:
        norm_pat = normalize_heading(pat)
        if not norm_pat:
            continue
        if norm == norm_pat or norm.startswith(f"{norm_pat} "):
            return True
    return False


def split_pages(md_text: str) -> list[tuple[int, str]]:
    """Separa un Markdown con marcadores `<!-- page:N -->` en pares `(page_num, texto)`."""
    body = _META_COMMENT_RE.sub("", md_text)
    matches = list(_PAGE_RE.finditer(body))
    if not matches:
        stripped = body.strip()
        return [(1, stripped)] if stripped else []

    pages: list[tuple[int, str]] = []
    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        pages.append((page_num, body[start:end]))
    return pages


def _strip_repetitive_headers_footers(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Elimina encabezados y pies de página repetitivos entre múltiples páginas."""
    if len(pages) < 4:
        return pages

    first_lines: Counter[str] = Counter()
    last_lines: Counter[str] = Counter()

    for _, text in pages:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            continue
        if not lines[0].startswith("#") and not lines[0].startswith("|"):
            first_lines[lines[0]] += 1
        if not lines[-1].startswith("#") and not lines[-1].startswith("|"):
            last_lines[lines[-1]] += 1

    threshold = max(3, int(len(pages) * 0.30))
    bad_first = {line for line, count in first_lines.items() if count >= threshold}
    bad_last = {line for line, count in last_lines.items() if count >= threshold}

    cleaned: list[tuple[int, str]] = []
    for page_num, text in pages:
        lines = text.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and lines[0].strip() in bad_first:
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and lines[-1].strip() in bad_last:
            lines.pop()
        cleaned.append((page_num, "\n".join(lines)))
    return cleaned


def clean_page_text(text: str) -> str:
    """Limpia números de página sueltos, guiones de corte de línea y espacios excesivos."""
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [
        line.rstrip() for line in normalized.splitlines() if not _STANDALONE_PAGE_NUM_RE.match(line)
    ]
    joined = "\n".join(lines)
    joined = _HYPHEN_BREAK_RE.sub(r"\1\2", joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _parse_blocks(
    pages: list[tuple[int, str]],
    prune_headings: tuple[str, ...] | list[str],
) -> tuple[list[Block], list[str]]:
    """Convierte páginas limpias en bloques tipados (párrafo o tabla), podando secciones ruido."""
    heading_stack: list[tuple[int, str]] = []
    pruned_until_level: int | None = None
    pruned_titles: list[str] = []
    blocks: list[Block] = []

    for page_num, raw_text in pages:
        text = clean_page_text(raw_text)
        if not text:
            continue

        lines = text.splitlines()
        buf: list[str] = []
        buf_is_table = False

        def flush(current_page: int, is_pruned: bool) -> None:
            nonlocal buf, buf_is_table
            if not buf:
                return
            content = "\n".join(buf).strip()
            buf = []
            is_tbl = buf_is_table
            buf_is_table = False
            if not content or is_pruned:
                return
            section = " > ".join(title for _, title in heading_stack) or "General"
            blocks.append(Block(page=current_page, section=section, text=content, is_table=is_tbl))

        for line in lines:
            heading_match = _HEADING_RE.match(line.strip())
            if heading_match:
                flush(page_num, pruned_until_level is not None)
                level = len(heading_match.group(1))
                title = re.sub(r"[*_`]", "", heading_match.group(2)).strip()

                if pruned_until_level is not None and level <= pruned_until_level:
                    pruned_until_level = None

                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))

                if pruned_until_level is None and should_prune_heading(title, prune_headings):
                    pruned_until_level = level
                    pruned_titles.append(title)
                continue

            stripped = line.strip()
            if not stripped:
                flush(page_num, pruned_until_level is not None)
                continue

            is_table_line = stripped.startswith("|") and stripped.endswith("|")
            if buf and is_table_line != buf_is_table:
                flush(page_num, pruned_until_level is not None)

            if not buf:
                buf_is_table = is_table_line
            buf.append(line)

        flush(page_num, pruned_until_level is not None)

    return blocks, pruned_titles


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    """Divide un bloque demasiado grande por oraciones (o palabras si una oración excede)."""
    if estimate_tokens(text) <= max_tokens:
        return [text]

    sentences = _SENTENCE_SPLIT_RE.split(text)
    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = estimate_tokens(sentence)
        if sent_tokens > max_tokens:
            if current:
                parts.append(" ".join(current).strip())
                current = []
                current_tokens = 0
            words = sentence.split()
            max_words = max(1, int(max_tokens / 1.35))
            for i in range(0, len(words), max_words):
                parts.append(" ".join(words[i : i + max_words]))
            continue

        if current and current_tokens + sent_tokens > max_tokens:
            parts.append(" ".join(current).strip())
            current = [sentence]
            current_tokens = sent_tokens
        else:
            current.append(sentence)
            current_tokens += sent_tokens

    if current:
        parts.append(" ".join(current).strip())
    return [part for part in parts if part]


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    picked: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        toks = estimate_tokens(sentence)
        if picked and total + toks > overlap_tokens:
            break
        picked.append(sentence)
        total += toks
        if total >= overlap_tokens:
            break
    return " ".join(reversed(picked)).strip()


def make_chunk_id(
    doc_id: str,
    page_start: int,
    section: str,
    chunk_index: int,
    text: str,
) -> str:
    """ID determinista de 16 caracteres hexadecimales para trazabilidad servidor/móvil."""
    normalized = re.sub(r"\s+", " ", text).strip()
    payload = f"{doc_id}|{page_start}|{section}|{chunk_index}|{normalized}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def chunk_markdown(
    md_text: str,
    *,
    doc_id: str,
    source_file: str,
    source_sha256: str,
    target: str,
    target_tokens: int = 450,
    max_tokens: int = 512,
    overlap_tokens: int = 50,
    min_chunk_tokens: int = 40,
    prune_headings: tuple[str, ...] | list[str] = DEFAULT_PRUNE_HEADINGS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Limpia, poda y divide un documento Markdown en chunks semánticos con metadatos."""
    pages = _strip_repetitive_headers_footers(split_pages(md_text))
    blocks, pruned_titles = _parse_blocks(pages, prune_headings)

    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    current_section: str | None = None
    current_texts: list[str] = []
    current_pages: list[int] = []
    current_has_table = False
    current_tokens = 0

    def emit_chunk(*, carry_overlap: bool) -> None:
        nonlocal chunk_index, current_texts, current_pages, current_has_table, current_tokens
        if not current_texts:
            return
        body = "\n\n".join(current_texts).strip()
        toks = estimate_tokens(body)
        if toks < min_chunk_tokens and len(chunks) > 0 and chunks[-1]["section"] == current_section:
            # Fusionar un fragmento residual corto al chunk anterior si cabe razonablemente.
            prev = chunks[-1]
            if prev["token_count"] + toks <= int(max_tokens * 1.15):
                merged = f"{prev['text']}\n\n{body}".strip()
                prev["text"] = merged
                prev["page_end"] = max(prev["page_end"], max(current_pages))
                prev["token_count"] = estimate_tokens(merged)
                prev["has_table"] = prev["has_table"] or current_has_table
                prev["chunk_id"] = make_chunk_id(
                    doc_id, prev["page_start"], prev["section"], prev["chunk_index"], merged
                )
                current_texts = []
                current_pages = []
                current_has_table = False
                current_tokens = 0
                return

        if toks < 15:
            current_texts = []
            current_pages = []
            current_has_table = False
            current_tokens = 0
            return

        page_start = min(current_pages)
        page_end = max(current_pages)
        section = current_section or "General"
        cid = make_chunk_id(doc_id, page_start, section, chunk_index, body)
        chunks.append(
            {
                "chunk_id": cid,
                "doc_id": doc_id,
                "source_file": source_file,
                "source_sha256": source_sha256,
                "target": target,
                "page_start": page_start,
                "page_end": page_end,
                "section": section,
                "chunk_index": chunk_index,
                "token_count": toks,
                "has_table": current_has_table,
                "text": body,
                "metadata": {
                    "specialty": None,
                    "pathology": None,
                    "content_type": None,
                },
            }
        )
        chunk_index += 1

        if carry_overlap:
            overlap = _tail_overlap(body, overlap_tokens)
            if overlap:
                current_texts = [overlap]
                current_pages = [page_end]
                current_has_table = False
                current_tokens = estimate_tokens(overlap)
                return

        current_texts = []
        current_pages = []
        current_has_table = False
        current_tokens = 0

    for block in blocks:
        if current_section is not None and block.section != current_section:
            emit_chunk(carry_overlap=False)
        current_section = block.section

        sub_parts = (
            [block.text]
            if block.is_table and estimate_tokens(block.text) <= max_tokens
            else _split_oversized_text(block.text, max_tokens)
        )

        for part in sub_parts:
            part_tokens = estimate_tokens(part)
            if (
                current_texts
                and current_tokens + part_tokens > target_tokens
                and (
                    current_tokens + part_tokens > max_tokens
                    or current_tokens >= target_tokens * 0.7
                )
            ):
                emit_chunk(carry_overlap=not block.is_table)

            current_texts.append(part)
            current_pages.append(block.page)
            current_has_table = current_has_table or block.is_table
            current_tokens += part_tokens

    emit_chunk(carry_overlap=False)

    stats = {
        "doc_id": doc_id,
        "source_file": source_file,
        "target": target,
        "pages_seen": len(pages),
        "chunks": len(chunks),
        "total_tokens": sum(c["token_count"] for c in chunks),
        "tables_chunks": sum(1 for c in chunks if c["has_table"]),
        "pruned_sections_count": len(pruned_titles),
        "pruned_sections": pruned_titles,
    }
    return chunks, stats


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def chunk_corpus(
    artifacts_dir: Path,
    *,
    target_tokens: int = 450,
    max_tokens: int = 512,
    overlap_tokens: int = 50,
    min_chunk_tokens: int = 40,
    prune_headings: tuple[str, ...] | list[str] = DEFAULT_PRUNE_HEADINGS,
    only: list[str] | None = None,
) -> dict[str, Any]:
    """Ejecuta la Fase 2 sobre `01_markdown/` y escribe los JSONL y `SHA256SUMS` en `02_chunks/`."""
    extraction_path = artifacts_dir / "01_markdown" / "extraction_report.json"
    if not extraction_path.is_file():
        raise FileNotFoundError(
            f"No existe {extraction_path}. Ejecuta primero la Fase 1 (extract)."
        )

    extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
    docs = extraction.get("documents", [])
    if only:
        wanted = {item.lower() for item in only}
        docs = [
            d for d in docs if d["source_file"].lower() in wanted or d["doc_id"].lower() in wanted
        ]

    out_dir = artifacts_dir / "02_chunks"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict[str, Any]] = []
    doc_stats: list[dict[str, Any]] = []

    for doc_meta in sorted(docs, key=lambda d: d["doc_id"]):
        md_path = Path(doc_meta["markdown_path"])
        if not md_path.is_file():
            raise FileNotFoundError(f"Falta el Markdown extraído: {md_path}")
        md_text = md_path.read_text(encoding="utf-8")
        chunks, stats = chunk_markdown(
            md_text,
            doc_id=doc_meta["doc_id"],
            source_file=doc_meta["source_file"],
            source_sha256=doc_meta["source_sha256"],
            target=doc_meta["target"],
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            min_chunk_tokens=min_chunk_tokens,
            prune_headings=prune_headings,
        )
        all_chunks.extend(chunks)
        doc_stats.append(stats)

    movil_chunks = [c for c in all_chunks if c["target"] == "movil+servidor"]
    solo_chunks = [c for c in all_chunks if c["target"] == "solo_servidor"]

    all_path = out_dir / "chunks_all.jsonl"
    movil_path = out_dir / "chunks_movil_servidor.jsonl"
    solo_path = out_dir / "chunks_solo_servidor.jsonl"

    _write_jsonl(all_path, all_chunks)
    _write_jsonl(movil_path, movil_chunks)
    _write_jsonl(solo_path, solo_chunks)

    report = {
        "schema": 1,
        "phase": "02_chunks",
        "totals": {
            "documents": len(doc_stats),
            "chunks_all": len(all_chunks),
            "chunks_movil_servidor": len(movil_chunks),
            "chunks_solo_servidor": len(solo_chunks),
            "total_tokens": sum(c["token_count"] for c in all_chunks),
            "pruned_sections": sum(d["pruned_sections_count"] for d in doc_stats),
        },
        "documents": doc_stats,
    }
    report_path = out_dir / "chunking_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Escribir SHA256SUMS determinista de los artefactos finales de Fase 2.
    checksum_targets = [all_path, movil_path, solo_path, report_path]
    cie10_clean = artifacts_dir / "00_validated" / "cie-10.clean.csv"
    if cie10_clean.is_file():
        checksum_targets.append(cie10_clean)

    lines = [
        f"{sha256_file(p)}  {p.relative_to(artifacts_dir).as_posix()}"
        for p in sorted(checksum_targets, key=lambda x: x.relative_to(artifacts_dir).as_posix())
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
