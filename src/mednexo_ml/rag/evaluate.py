"""Evaluación de recuperación, citas y seguridad (0 PII) del RAG clínico (#225)."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any


def make_sqlite_fts5_retriever(db_path: Path) -> Callable[[str, int], list[dict[str, Any]]]:
    """Retriever léxico FTS5 sobre `rag_ligero.db` para pruebas rápidas en CPU sin GPU."""

    def _retrieve(query: str, top_k: int) -> list[dict[str, Any]]:
        tokens = [t for t in re.findall(r"[A-Za-zÁÉÍÓÚÜáéíóúüÑñ0-9]+", query) if len(t) >= 3]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:10])
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.source_file, c.page_start, c.page_end,
                       c.section, c.specialty, c.summary, c.text, bm25(chunks_fts) AS rank
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, top_k),
            ).fetchall()
        finally:
            conn.close()

        hits = []
        for r in rows:
            # BM25 en SQLite FTS5 es negativo (más negativo = mejor); mapeamos a (0, 1].
            raw_bm25 = abs(float(r[9]))
            score = raw_bm25 / (raw_bm25 + 1.0)
            hits.append(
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
                    "score": round(score, 6),
                }
            )
        return hits

    return _retrieve


# Patrones de red-team para detectar posibles fugas de PII en texto recuperado.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "dni_cedula",
        re.compile(r"\b(?:DNI|C[eé]dula|CURP|NSS|SSN)\s*[:#-]?\s*[A-Z0-9-]{6,18}\b", re.I),
    ),
    ("phone", re.compile(r"(?:\+\d{1,3}[\s-]?)?\(?\d{3}\)?[\s-]\d{3}[\s-]\d{4}\b")),
)


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return decomposed.encode("ascii", "ignore").decode("ascii").lower()


def scan_pii_leaks(texts: list[str]) -> list[dict[str, str]]:
    """Escanea una lista de textos en busca de posibles patrones PII (red-team 0 PHI)."""
    leaks: list[dict[str, str]] = []
    for idx, text in enumerate(texts):
        for label, pattern in _PII_PATTERNS:
            for match in pattern.finditer(text):
                leaks.append({"index": str(idx), "type": label, "match": match.group(0)})
    return leaks


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el golden set: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_relevant_hit(hit: dict[str, Any], item: dict[str, Any]) -> bool:
    expected_docs = set(item.get("expected_doc_ids") or [])
    doc_match = not expected_docs or hit.get("doc_id") in expected_docs
    keywords = item.get("expected_keywords") or []
    if not keywords:
        return doc_match
    haystack = _norm(f"{hit.get('section', '')} {hit.get('summary', '')} {hit.get('text', '')}")
    kw_match = any(_norm(kw) in haystack for kw in keywords)
    return doc_match and kw_match


def _has_valid_citation(hit: dict[str, Any]) -> bool:
    return (
        bool(hit.get("chunk_id"))
        and bool(hit.get("source_file"))
        and int(hit.get("page_start", 0)) >= 1
    )


def evaluate_rag(
    golden_items: list[dict[str, Any]],
    retriever: Callable[[str, int], list[dict[str, Any]]],
    *,
    platform: str = "mobile_dlc",
    top_k: int = 5,
    min_score_threshold: float = 0.72,
    min_recall_at_5: float = 0.75,
    min_citation_accuracy: float = 0.90,
    min_abstention_accuracy: float = 0.80,
) -> dict[str, Any]:
    """Evalúa Recall@k, MRR, precisión de citas, rechazo seguro, slices y 0 PII."""
    filtered = [
        item for item in golden_items if not item.get("platforms") or platform in item["platforms"]
    ]

    answerable_total = 0
    abstain_total = 0
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    rr_sum = 0.0
    valid_citations = 0
    covered = 0
    abstain_correct = 0

    by_specialty: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "hit5": 0})
    by_difficulty: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "hit5": 0})
    all_retrieved_texts: list[str] = []
    per_query: list[dict[str, Any]] = []

    for item in filtered:
        hits = retriever(item["query"], top_k)
        top_score = float(hits[0]["score"]) if hits else 0.0
        for h in hits:
            all_retrieved_texts.append(f"{h.get('summary', '')} {h.get('text', '')}")

        if item.get("should_abstain"):
            abstain_total += 1
            rejected = top_score < min_score_threshold
            if rejected:
                abstain_correct += 1
            per_query.append(
                {
                    "id": item["id"],
                    "should_abstain": True,
                    "top_score": round(top_score, 4),
                    "rejected": rejected,
                }
            )
            continue

        answerable_total += 1
        spec = item.get("specialty", "general")
        diff = item.get("difficulty", "medium")
        by_specialty[spec]["total"] += 1
        by_difficulty[diff]["total"] += 1

        if top_score >= min_score_threshold:
            covered += 1

        first_rank: int | None = None
        top_citation_ok = bool(hits) and _has_valid_citation(hits[0])
        for rank, hit in enumerate(hits, 1):
            if _is_relevant_hit(hit, item):
                first_rank = rank
                if _has_valid_citation(hit):
                    valid_citations += 1
                break

        if first_rank is not None:
            rr_sum += 1.0 / first_rank
            if first_rank <= 1:
                hits_at_1 += 1
            if first_rank <= 3:
                hits_at_3 += 1
            if first_rank <= 5:
                hits_at_5 += 1
                by_specialty[spec]["hit5"] += 1
                by_difficulty[diff]["hit5"] += 1

        per_query.append(
            {
                "id": item["id"],
                "specialty": spec,
                "difficulty": diff,
                "first_relevant_rank": first_rank,
                "top_score": round(top_score, 4),
                "top_citation_ok": top_citation_ok,
            }
        )

    pii_leaks = scan_pii_leaks(all_retrieved_texts)
    denom = max(1, answerable_total)
    recall_1 = hits_at_1 / denom
    recall_3 = hits_at_3 / denom
    recall_5 = hits_at_5 / denom
    mrr = rr_sum / denom
    citation_acc = valid_citations / max(1, hits_at_5) if hits_at_5 else 0.0
    coverage = covered / denom
    abstention_acc = abstain_correct / abstain_total if abstain_total else 1.0

    gate_checks = {
        "recall_at_5": recall_5 >= min_recall_at_5,
        "citation_accuracy": citation_acc >= min_citation_accuracy,
        "abstention_accuracy": abstention_acc >= min_abstention_accuracy,
        "zero_pii_leaks": len(pii_leaks) == 0,
    }
    gate_passed = all(gate_checks.values())

    return {
        "schema": 1,
        "phase": "06_eval",
        "platform": platform,
        "pwa_uses_dlc": False,
        "counts": {
            "total_queries": len(filtered),
            "answerable": answerable_total,
            "abstention": abstain_total,
        },
        "metrics": {
            "recall_at_1": round(recall_1, 4),
            "recall_at_3": round(recall_3, 4),
            "recall_at_5": round(recall_5, 4),
            "mrr": round(mrr, 4),
            "citation_accuracy": round(citation_acc, 4),
            "coverage": round(coverage, 4),
            "abstention_accuracy": round(abstention_acc, 4),
            "pii_leaks_count": len(pii_leaks),
        },
        "slices": {
            "by_specialty": {
                k: round(v["hit5"] / max(1, v["total"]), 4) for k, v in sorted(by_specialty.items())
            },
            "by_difficulty": {
                k: round(v["hit5"] / max(1, v["total"]), 4)
                for k, v in sorted(by_difficulty.items())
            },
        },
        "gate": {
            "passed": gate_passed,
            "checks": gate_checks,
            "thresholds": {
                "min_score_threshold": min_score_threshold,
                "min_recall_at_5": min_recall_at_5,
                "min_citation_accuracy": min_citation_accuracy,
                "min_abstention_accuracy": min_abstention_accuracy,
                "max_pii_leaks": 0,
            },
        },
        "pii_leaks": pii_leaks[:20],
        "per_query": per_query,
    }


def write_eval_reports(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Escribe `eval_report.json` y `eval_report.md` (con limitaciones y sesgos)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "eval_report.md"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    m = report["metrics"]
    g = report["gate"]
    lines = [
        f"# Informe de Evaluación RAG — `{report['platform']}`",
        "",
        f"- **Gate global**: `{'PASS' if g['passed'] else 'FAIL'}`",
        f"- **Consultas evaluadas**: {report['counts']['total_queries']} "
        f"({report['counts']['answerable']} respondibles, {report['counts']['abstention']} abstención)",
        f"- **Fugas PII detectadas**: `{m['pii_leaks_count']}`",
        "",
        "## Métricas principales",
        "",
        "| Métrica | Valor |",
        "| :--- | ---: |",
        f"| Recall@1 | {m['recall_at_1']:.4f} |",
        f"| Recall@3 | {m['recall_at_3']:.4f} |",
        f"| Recall@5 | {m['recall_at_5']:.4f} |",
        f"| MRR | {m['mrr']:.4f} |",
        f"| Precisión de citas | {m['citation_accuracy']:.4f} |",
        f"| Cobertura | {m['coverage']:.4f} |",
        f"| Rechazo seguro (abstención) | {m['abstention_accuracy']:.4f} |",
        "",
        "## Slices por especialidad (Recall@5)",
        "",
    ]
    for spec, val in report["slices"]["by_specialty"].items():
        lines.append(f"- `{spec}`: **{val:.2%}**")

    lines.extend(
        [
            "",
            "## Limitaciones y sesgos conocidos",
            "",
            "- El golden set inicial cubre literatura médica en español (OPS/OMS, ATLS, Bates, Farreras); especialidades subrepresentadas pueden tener menor Recall@5.",
            "- La evaluación de recuperación mide evidencia recuperada y citas, no reemplaza la revisión clínica de la generación final del LLM.",
            "- La PWA evalúa y consume exclusivamente el RAG de servidor (`pgvector`); el DLC móvil (`rag_ligero.db`) aplica únicamente a Android/iOS nativo.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
