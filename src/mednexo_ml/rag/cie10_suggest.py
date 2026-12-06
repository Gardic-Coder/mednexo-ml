"""Sugerencias offline de terminología CIE-10 por similitud semántica sobre `rag_ligero.db` (#241)."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from mednexo_ml.rag.embed import Embedder, l2_normalize

# Delimitadores para aislar frases diagnósticas/síntomas dentro de una nota médica
# (sin cortar decimales como 38.8 ni dos puntos de signos vitales como TA:, PA:, FC:, FR:, Temp:, SpO2:).
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<!\d)\.(?!\d)+|[;\n]+|(?<!\bTA)(?<!\bPA)(?<!\bFC)(?<!\bFR)(?<!\bTemp)(?<!\bSpO2):\s+|,\s+|\s+(?:versus|vs\.?|y\s+adem[aá]s|y\s+posible|y\s+probable)\s+|\s+y\s+(?=[a-záéíóúüñ]{4,}))",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"^(?:el\s+paciente\s+|la\s+paciente\s+|paciente\s+)?"
    r"(?:niega|no\s+refiere|no\s+presenta|sin\s+antecedentes|sin\s+historia|"
    r"sin\s+signos\s+de|descarta|ausencia\s+de|negativo\s+para)\b",
    re.IGNORECASE,
)
_LEAD_IN_RE = re.compile(
    r"^(?:el\s+paciente\s+|la\s+paciente\s+|paciente\s+)?"
    r"(?:acude\s+por|consulta\s+por|viene\s+por|refiere|presenta|cursa\s+con|"
    r"cuadro\s+compatible\s+con|impresi[oó]n\s+diagn[oó]stica\s*:?|diagn[oó]stico\s+(?:presuntivo\s+)?de|"
    r"sospecha\s+(?:cl[ií]nica\s+)?de|antecedente\s+de|antecedentes\s+de|se\s+plantea|probable|posible|con)\s+",
    re.IGNORECASE,
)
_TRAILING_TIME_RE = re.compile(
    r"\s+(?:desde\s+hace\s+.*|de\s+\d+\s+(?:d[ií]as|horas|semanas|meses|a[nñ]os).*|en\s+\d{4}.*|confirmado\s+por\s+.*)$",
    re.IGNORECASE,
)
_NON_DIAGNOSTIC_RE = re.compile(
    r"\b(?:al\s+examen\s+f[ií]sico|examen\s+f[ií]sico|mg|ml|mcg|lpm|rpm|mmhg|ta\s*:|pa\s*:|fc\s*:|fr\s*:|spo2|temp|cada\s+\d+\s+horas|solicitar|indicar|administrar|control\s+en)\b",
    re.IGNORECASE,
)

# Puente ligero (<3 KB) de expresiones coloquiales en español → terminología clínica CIE-10.
_COLLOQUIAL_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bpresi[oó]n\s+alta\b", re.I), "hipertensión arterial esencial primaria"),
    (
        re.compile(r"\bdiabetes\s+(?:mellitus\s+)?tipo\s*2\b", re.I),
        "diabetes mellitus no insulinodependiente",
    ),
    (
        re.compile(r"\baz[uú]car\s+alta\b", re.I),
        "diabetes mellitus no insulinodependiente hiperglucemia",
    ),
    (
        re.compile(r"\binfecci[oó]n\s+de\s+orina\b", re.I),
        "infección de vías urinarias sitio no especificado",
    ),
    (
        re.compile(r"\bpiedras\s+en\s+la\s+ves[ií]cula\b", re.I),
        "colelitiasis cálculo de la vesícula biliar",
    ),
    (re.compile(r"\bpiedras\s+en\s+el\s+ri[nñ][oó]n\b", re.I), "cálculo del riñón nefrolitiasis"),
    (re.compile(r"\bdol(?:or)?\s+de\s+cabeza\b", re.I), "cefalea"),
    (re.compile(r"\bataque\s+al\s+coraz[oó]n\b", re.I), "infarto agudo del miocardio"),
    (
        re.compile(r"\bderrame\s+cerebral\b", re.I),
        "accidente vascular encefálico hemorragia infarto cerebral",
    ),
    (
        re.compile(r"\banemia\s+por\s+falta\s+de\s+hierro\b", re.I),
        "anemia por deficiencia de hierro",
    ),
    (re.compile(r"\bcovid(?:-?19)?\b", re.I), "COVID-19 virus identificado"),
)

_OBSTETRIC_CTX_RE = re.compile(
    r"\b(?:embaraz|gestant|gestaci[oó]n|parto|puerper|obst[eé]tric|feto)\b", re.I
)
_PERINATAL_CTX_RE = re.compile(r"\b(?:reci[eé]n\s+nacid|neonat|perinatal)\b", re.I)
_EXTERNAL_CTX_RE = re.compile(
    r"\b(?:accidente|ca[ií]da|golpe|choque|agresi[oó]n|envenenamiento|exposici[oó]n|quemadura|fractura|herida|traumatismo)\b",
    re.I,
)
_ADMIN_Z_CTX_RE = re.compile(
    r"\b(?:chequeo|tamizaje|vacuna|ostom|orificio|cat[eé]ter|portador|contacto\s+con)\b",
    re.I,
)


def expand_colloquial_term(term: str) -> str:
    """Enriquece expresiones coloquiales con su equivalente clínico para mejorar el embedding."""
    additions = [clinical for pattern, clinical in _COLLOQUIAL_EXPANSIONS if pattern.search(term)]
    if not additions:
        return term
    return f"{term} ({'; '.join(additions)})"


def extract_candidate_spans(note_text: str) -> list[dict[str, Any]]:
    """Extrae posibles términos clínicos/coloquiales de una nota con sus offsets `(start, end)`."""
    candidates: list[dict[str, Any]] = []
    pos = 0
    for piece in _CLAUSE_SPLIT_RE.split(note_text):
        raw = piece.strip(" ,;.")
        if not raw:
            continue
        idx = note_text.find(raw, pos)
        if idx == -1:
            idx = note_text.find(raw)
        pos = max(pos, idx + len(raw)) if idx != -1 else pos

        if _NON_DIAGNOSTIC_RE.search(raw) or _NEGATION_RE.search(raw):
            continue

        cleaned = _LEAD_IN_RE.sub("", raw).strip(" ,;.")
        cleaned = _TRAILING_TIME_RE.sub("", cleaned).strip(" ,;.")
        if len(cleaned) < 4 or len(cleaned.split()) > 10:
            continue

        span_start = note_text.find(cleaned, max(0, idx))
        if span_start == -1:
            span_start = idx
        candidates.append(
            {
                "original_span": cleaned,
                "start": span_start,
                "end": span_start + len(cleaned),
            }
        )
    return candidates


class Cie10Suggester:
    """Índice en memoria sobre la tabla `cie10` de `rag_ligero.db` para sugerencias <20 ms."""

    def __init__(self, db_path: Path, *, min_level: int = 2) -> None:
        if not db_path.is_file():
            raise FileNotFoundError(f"No existe la base SQLite: {db_path}")
        self.db_path = db_path
        self.min_level = min_level

        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                "SELECT code, description, level, source, embedding "
                "FROM cie10 WHERE level >= ? AND code NOT LIKE '%-%'",
                (min_level,),
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            raise ValueError(
                f"La tabla cie10 de {db_path} no tiene códigos con level >= {min_level}."
            )

        self.codes = [r[0] for r in rows]
        self.descriptions = [r[1] for r in rows]
        self.levels = [int(r[2]) if r[2] is not None else 0 for r in rows]
        self.sources = [r[3] or "" for r in rows]
        self.matrix = l2_normalize(np.vstack([np.frombuffer(r[4], dtype="<f4") for r in rows]))

    def _fts_boost_codes(self, term: str, limit: int = 10) -> set[str]:
        tokens = [t for t in re.findall(r"[A-Za-zÁÉÍÓÚÜáéíóúüÑñ0-9]+", term) if len(t) >= 3]
        if not tokens:
            return set()
        fts_query = " AND ".join(f'"{t}"' for t in tokens[:6])
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT code FROM cie10_fts WHERE cie10_fts MATCH ? LIMIT ?",
                (fts_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return set()
        finally:
            conn.close()
        return {r[0] for r in rows}

    def _score_vector(
        self,
        q_vec: np.ndarray,
        *,
        term: str,
        expanded: str,
        top_k: int = 3,
        fts_boost: float = 0.015,
        context_text: str | None = None,
    ) -> list[dict[str, Any]]:
        scores = (self.matrix @ q_vec).astype(np.float32)

        # Penalización contextual de capítulos especiales si la nota/término no menciona ese contexto.
        ctx = f"{term} {context_text or ''}"
        has_obs = bool(_OBSTETRIC_CTX_RE.search(ctx))
        has_peri = bool(_PERINATAL_CTX_RE.search(ctx))
        has_ext = bool(_EXTERNAL_CTX_RE.search(ctx))
        has_admin_z = bool(_ADMIN_Z_CTX_RE.search(ctx))
        for i, code in enumerate(self.codes):
            ch = code[:1].upper()
            if ch == "O" and not has_obs or ch == "P" and not has_peri:
                scores[i] -= 0.06
            elif ch in ("V", "W", "X", "Y") and not has_ext:
                scores[i] -= 0.07
            elif ch in ("S", "T") and not has_ext:
                scores[i] -= 0.04
            elif ch == "Z" and not has_admin_z:
                scores[i] -= 0.05

        if fts_boost > 0:
            boosted = self._fts_boost_codes(expanded)
            if boosted:
                for i, code in enumerate(self.codes):
                    if code in boosted:
                        scores[i] += fts_boost

        top_idx = np.argsort(-scores)[:top_k]
        results = []
        for idx in top_idx:
            i = int(idx)
            code = self.codes[i]
            desc = self.descriptions[i]
            results.append(
                {
                    "code": code,
                    "description": desc,
                    "level": self.levels[i],
                    "score": round(float(scores[i]), 4),
                    "replacement": f"{desc} [CIE-10: {code}]",
                }
            )
        return results

    def suggest_for_term(
        self,
        term: str,
        embedder: Embedder,
        *,
        top_k: int = 3,
        prefix: str = "query: ",
        fts_boost: float = 0.015,
        context_text: str | None = None,
    ) -> list[dict[str, Any]]:
        """Devuelve los `top_k` códigos CIE-10 más cercanos semánticamente a `term`."""
        expanded = expand_colloquial_term(term)
        q_vec = l2_normalize(embedder.encode([f"{prefix}{expanded}"]))[0]
        return self._score_vector(
            q_vec,
            term=term,
            expanded=expanded,
            top_k=top_k,
            fts_boost=fts_boost,
            context_text=context_text,
        )

    def suggest_in_note(
        self,
        note_text: str,
        embedder: Embedder,
        *,
        top_k: int = 3,
        min_score: float = 0.83,
        prefix: str = "query: ",
    ) -> dict[str, Any]:
        """Detecta términos clínicos en una nota y propone reemplazos CIE-10 en batch."""
        started = time.perf_counter()
        spans = extract_candidate_spans(note_text)
        suggestions_out: list[dict[str, Any]] = []

        if spans:
            expanded_list = [expand_colloquial_term(s["original_span"]) for s in spans]
            q_vecs = l2_normalize(
                embedder.encode([f"{prefix}{exp}" for exp in expanded_list], batch_size=32)
            )
            for span, exp, q_vec in zip(spans, expanded_list, q_vecs, strict=True):
                hits = self._score_vector(
                    q_vec,
                    term=span["original_span"],
                    expanded=exp,
                    top_k=top_k,
                    context_text=note_text,
                )
                if hits and hits[0]["score"] >= min_score:
                    suggestions_out.append({**span, "suggestions": hits})

        return {
            "note_text": note_text,
            "candidates_detected": len(spans),
            "suggestions_count": len(suggestions_out),
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "items": suggestions_out,
        }


def evaluate_cie10_suggestions(
    cases_path: Path,
    suggester: Cie10Suggester,
    embedder: Embedder,
    *,
    top_k: int = 5,
    prefix: str = "query: ",
) -> dict[str, Any]:
    """Evalúa Recall@1, Recall@3, Recall@5 y latencia sobre términos coloquiales/clínicos."""
    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hit1 = hit3 = hit5 = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        hits = suggester.suggest_for_term(case["term"], embedder, top_k=top_k, prefix=prefix)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(lat_ms)

        expected_prefixes = tuple(case["expected_code_prefixes"])
        matched_rank: int | None = None
        for rank, h in enumerate(hits, 1):
            if any(h["code"].startswith(p) for p in expected_prefixes):
                matched_rank = rank
                break

        if matched_rank is not None:
            if matched_rank <= 1:
                hit1 += 1
            if matched_rank <= 3:
                hit3 += 1
            if matched_rank <= 5:
                hit5 += 1

        details.append(
            {
                "term": case["term"],
                "style": case.get("style", "coloquial"),
                "expected_prefixes": list(expected_prefixes),
                "matched_rank": matched_rank,
                "latency_ms": lat_ms,
                "top3": [
                    {"code": h["code"], "description": h["description"], "score": h["score"]}
                    for h in hits[:3]
                ],
            }
        )

    n = max(1, len(cases))
    return {
        "model": embedder.model_id,
        "cie10_indexed_codes": len(suggester.codes),
        "total_cases": len(cases),
        "recall_at_1": round(hit1 / n, 4),
        "recall_at_3": round(hit3 / n, 4),
        "recall_at_5": round(hit5 / n, 4),
        "avg_term_latency_ms": round(sum(latencies) / n, 2),
        "details": details,
    }
