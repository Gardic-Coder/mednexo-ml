"""5 funciones clínicas offline de alto valor reutilizando el mismo modelo de embeddings.

1. Cruce semántico del historial del paciente (#242) -> `PatientHistoryIndex`
2. Búsqueda global inteligente en notas del médico (#157) -> `DoctorNotesSearchIndex`
3. Alertas de alergias / contraindicaciones en el plan -> `check_allergy_contraindications`
4. Recomendación automática de plantilla por especialidad (#243) -> `TemplateRecommender`
5. Resaltado / agrupación automática en "Libreta Inteligente" (#215) -> `annotate_smart_notebook`
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np

from mednexo_ml.rag.embed import Embedder, l2_normalize
from mednexo_ml.rag.field_mapper import extract_vitals_regex, map_clinical_text


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


# ---------------------------------------------------------------------------
# 1. Cruce semántico del historial del paciente (#242)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatientNoteRecord:
    note_id: str
    date: str
    summary: str
    text: str


class PatientHistoryIndex:
    """Índice semántico en memoria sobre evoluciones previas de un mismo paciente (#242)."""

    def __init__(
        self,
        notes: list[PatientNoteRecord],
        embedder: Embedder,
        *,
        passage_prefix: str = "passage: ",
    ) -> None:
        self.notes = list(notes)
        self.passage_prefix = passage_prefix
        if self.notes:
            texts = [f"{passage_prefix}{n.summary}. {n.text}" for n in self.notes]
            self.matrix = l2_normalize(embedder.encode(texts, batch_size=32))
        else:
            self.matrix = np.zeros((0, embedder.dimensions), dtype=np.float32)

    def cross_reference(
        self,
        current_note: str,
        embedder: Embedder,
        *,
        top_k: int = 3,
        min_score: float = 0.84,
        min_margin_over_median: float = 0.015,
        query_prefix: str = "query: ",
    ) -> dict[str, Any]:
        """Devuelve antecedentes relevantes del historial del paciente para la consulta actual."""
        started = time.perf_counter()
        if not self.notes:
            return {"alerts": [], "latency_ms": 0.0}

        q_vec = l2_normalize(embedder.encode([f"{query_prefix}{current_note}"]))[0]
        scores = (self.matrix @ q_vec).astype(np.float32)
        median_score = float(np.median(scores)) if len(scores) >= 3 else 0.0
        ranked = np.argsort(-scores)[:top_k]

        alerts: list[dict[str, Any]] = []
        for idx in ranked:
            i = int(idx)
            sc = float(scores[i])
            rel_margin = sc - median_score if len(scores) >= 3 else 1.0
            if sc >= min_score and rel_margin >= min_margin_over_median:
                note = self.notes[i]
                alerts.append(
                    {
                        "note_id": note.note_id,
                        "date": note.date,
                        "summary": note.summary,
                        "score": round(sc, 4),
                        "margin_over_median": round(rel_margin, 4),
                        "snippet": note.text[:180],
                    }
                )

        return {
            "alerts": alerts,
            "top_raw_score": round(float(scores[int(ranked[0])]), 4),
            "median_score": round(median_score, 4),
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }


# ---------------------------------------------------------------------------
# 2. Búsqueda global inteligente en notas del médico (#157)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DoctorNoteRecord:
    note_id: str
    date: str
    specialty: str
    text: str


class DoctorNotesSearchIndex:
    """Búsqueda semántica global en notas locales del médico donde `LIKE` léxico falla (#157)."""

    def __init__(
        self,
        notes: list[DoctorNoteRecord],
        embedder: Embedder,
        *,
        passage_prefix: str = "passage: ",
    ) -> None:
        self.notes = list(notes)
        if self.notes:
            texts = [f"{passage_prefix}{n.specialty} | {n.text}" for n in self.notes]
            self.matrix = l2_normalize(embedder.encode(texts, batch_size=32))
        else:
            self.matrix = np.zeros((0, embedder.dimensions), dtype=np.float32)

    def search(
        self,
        query: str,
        embedder: Embedder,
        *,
        top_k: int = 3,
        min_score: float = 0.78,
        query_prefix: str = "query: ",
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not self.notes:
            return {"hits": [], "latency_ms": 0.0}

        q_vec = l2_normalize(embedder.encode([f"{query_prefix}{query}"]))[0]
        scores = (self.matrix @ q_vec).astype(np.float32)
        ranked = np.argsort(-scores)[:top_k]

        hits = []
        for idx in ranked:
            i = int(idx)
            sc = float(scores[i])
            if sc >= min_score:
                n = self.notes[i]
                hits.append(
                    {
                        "note_id": n.note_id,
                        "date": n.date,
                        "specialty": n.specialty,
                        "score": round(sc, 4),
                        "text": n.text,
                    }
                )
        return {
            "hits": hits,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    def lexical_like_baseline(self, query: str, *, top_k: int = 3) -> list[str]:
        """Línea base SQL `LIKE` (palabras clave >=4 letras sin sinónimos) para comparar mejora."""
        stopwords = {
            "paciente",
            "nota",
            "notas",
            "para",
            "desde",
            "hace",
            "como",
            "donde",
            "sobre",
            "entre",
            "tiene",
            "presenta",
            "consulta",
        }
        tokens = [
            t
            for t in re.findall(r"[a-z0-9]+", _strip_accents(query))
            if len(t) >= 4 and t not in stopwords
        ]
        if not tokens:
            return []
        scored: list[tuple[int, str]] = []
        for n in self.notes:
            norm_text = _strip_accents(n.text)
            matches = sum(1 for tok in tokens if tok in norm_text)
            if matches > 0:
                scored.append((matches, n.note_id))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [nid for _, nid in scored[:top_k]]


# ---------------------------------------------------------------------------
# 3. Detección de alertas de alergias / contraindicaciones en el plan
# ---------------------------------------------------------------------------

_ALLERGY_NEGATION_RE = re.compile(
    r"\b(?:niega|no\s+refiere|sin\s+antecedentes\s+de|sin|no\s+presenta|descarta)\s+"
    r"(?:alergias?|reacci[oó]n\s+al[eé]rgica)",
    re.IGNORECASE,
)
_ALLERGY_EXTRACT_RE = re.compile(
    r"(?:al[eé]rgic[oa]s?|alergia|intolerancia|reacci[oó]n\s+al[eé]rgica)"
    r"(?:\s+(?:documentad[oa]|conocid[oa]|sever[oa]|grave|previ[oa]|confirmad[oa]|medicamentosa))?"
    r"\s+a\s+(?:la\s+|el\s+|los\s+|las\s+)?([^.;\n]+)",
    re.IGNORECASE,
)
_DRUG_FAMILIES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "betalactamicos_penicilina": (
        (
            "penicilina",
            "penicilinas",
            "betalactamico",
            "betalactamicos",
            "amoxicilina",
            "ampicilina",
        ),
        (
            "penicilina",
            "amoxicilina",
            "ampicilina",
            "amoxicilina-clavulanico",
            "sultamicilina",
            "piperacilina",
            "oxacilina",
            "dicloxacilina",
            "benzatinica",
        ),
    ),
    "aines": (
        ("aine", "aines", "antiinflamatorios", "ibuprofeno", "dipirona", "metamizol", "aspirina"),
        (
            "ibuprofeno",
            "diclofenaco",
            "ketorolaco",
            "naproxeno",
            "meloxicam",
            "piroxicam",
            "indometacina",
            "ketoprofeno",
            "aspirina",
            "acido acetilsalicilico",
            "dipirona",
            "metamizol",
            "celecoxib",
        ),
    ),
    "sulfonamidas": (
        ("sulfa", "sulfas", "sulfonamida", "sulfonamidas", "trimetoprim", "cotrimoxazol"),
        (
            "trimetoprim",
            "sulfametoxazol",
            "cotrimoxazol",
            "sulfadiazina",
            "sulfasalazina",
            "bactrim",
        ),
    ),
    "macrolidos": (
        ("macrolido", "macrolidos", "azitromicina", "claritromicina", "eritromicina"),
        ("azitromicina", "claritromicina", "eritromicina"),
    ),
    "fluoroquinolonas": (
        ("quinolona", "quinolonas", "fluoroquinolonas", "ciprofloxacino", "levofloxacino"),
        ("ciprofloxacino", "levofloxacino", "moxifloxacino", "norfloxacino"),
    ),
    "cefalosporinas": (
        ("cefalosporina", "cefalosporinas", "ceftriaxona", "cefalexina"),
        ("ceftriaxona", "cefalexina", "cefuroxima", "cefixima", "cefadroxilo", "cefepime"),
    ),
    "yodo_contraste": (
        ("yodo", "contraste yodado", "medios de contraste"),
        ("contraste yodado", "medio de contraste", "yodopovidona", "amiodarona"),
    ),
}


def _extract_declared_allergies(antecedentes_text: str) -> list[str]:
    """Extrae sustancias declaradas como alergias ignorando cláusulas negadas."""
    clauses = re.split(r"[.;\n]+", antecedentes_text)
    allergies: list[str] = []
    for clause in clauses:
        if not clause.strip() or _ALLERGY_NEGATION_RE.search(clause):
            continue
        for match in _ALLERGY_EXTRACT_RE.finditer(clause):
            raw_list = match.group(1).strip(" ,")
            # Cortar si continúa otra frase clínica tras coma + verbo/antecedente
            parts = re.split(r"\s*,\s*|\s+y\s+|\s+e\s+", raw_list)
            for p in parts:
                cleaned = re.sub(r"^(?:a\s+)?(?:la|el|los|las)\s+", "", p.strip(), flags=re.I)
                cleaned = cleaned.strip(" ,.")
                if len(cleaned) >= 3:
                    allergies.append(cleaned)
    return allergies


def check_allergy_contraindications(
    antecedentes_text: str,
    plan_text: str,
    embedder: Embedder | None = None,
    *,
    semantic_threshold: float = 0.89,
    query_prefix: str = "query: ",
) -> dict[str, Any]:
    """Cruza alergias en `ANTECEDENTES` vs fármacos en `PLAN_TRATAMIENTO` (reglas + semántica)."""
    started = time.perf_counter()
    declared = _extract_declared_allergies(antecedentes_text)
    norm_plan = _strip_accents(plan_text)
    alerts: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    unmatched_allergies: list[str] = []
    for allergy in declared:
        norm_allergy = _strip_accents(allergy)
        matched_family = False

        for family, (triggers, drugs) in _DRUG_FAMILIES.items():
            if any(re.search(rf"\b{re.escape(t)}\b", norm_allergy) for t in triggers):
                matched_family = True
                for drug in drugs:
                    if re.search(rf"\b{re.escape(drug)}\b", norm_plan):
                        key = (family, drug)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            alerts.append(
                                {
                                    "severity": "high",
                                    "layer": "pharmacological_family",
                                    "family": family,
                                    "allergy_declared": allergy,
                                    "plan_drug": drug,
                                    "message": (
                                        f"Posible contraindicación: alergia declarada a '{allergy}' "
                                        f"({family}) vs indicación de '{drug}' en el plan."
                                    ),
                                }
                            )

        # Coincidencia directa por sustancia exacta (si no cayó ya por familia)
        if not matched_family and len(norm_allergy) >= 4:
            if re.search(rf"\b{re.escape(norm_allergy)}\b", norm_plan):
                key = ("direct_match", norm_allergy)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    alerts.append(
                        {
                            "severity": "high",
                            "layer": "direct_match",
                            "family": "direct",
                            "allergy_declared": allergy,
                            "plan_drug": allergy,
                            "message": (
                                f"Contraindicación directa: alergia a '{allergy}' presente en el plan."
                            ),
                        }
                    )
            else:
                unmatched_allergies.append(allergy)

    # Capa 2: respaldo semántico para alergias fuera de tabla estática (ej. variantes ortográficas)
    if embedder is not None and unmatched_allergies and plan_text.strip():
        plan_clauses = [c.strip() for c in re.split(r"[.;,\n]+", plan_text) if len(c.strip()) >= 4]
        if plan_clauses:
            a_vecs = l2_normalize(
                embedder.encode([f"{query_prefix}{a}" for a in unmatched_allergies], batch_size=32)
            )
            p_vecs = l2_normalize(
                embedder.encode([f"{query_prefix}{c}" for c in plan_clauses], batch_size=32)
            )
            sim_mat = a_vecs @ p_vecs.T
            for i, allergy in enumerate(unmatched_allergies):
                best_j = int(np.argmax(sim_mat[i]))
                best_sc = float(sim_mat[i, best_j])
                if best_sc >= semantic_threshold:
                    alerts.append(
                        {
                            "severity": "warning",
                            "layer": "semantic_fallback",
                            "family": "semantic",
                            "allergy_declared": allergy,
                            "plan_drug": plan_clauses[best_j],
                            "score": round(best_sc, 4),
                            "message": (
                                f"Alerta semántica ({best_sc:.2f}): revisar alergia '{allergy}' "
                                f"frente a '{plan_clauses[best_j]}'."
                            ),
                        }
                    )

    return {
        "declared_allergies": declared,
        "has_alert": len(alerts) > 0,
        "alerts": alerts,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Recomendación automática de plantilla por especialidad (#243)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClinicalTemplateSpec:
    template_id: str
    name: str
    specialty: str
    anchors: tuple[str, ...]


class TemplateRecommender:
    """Sugiere la plantilla clínica adecuada a partir de las primeras frases dictadas (#243)."""

    def __init__(
        self,
        templates: list[ClinicalTemplateSpec],
        embedder: Embedder,
        *,
        prefix: str = "query: ",
    ) -> None:
        self.templates = list(templates)
        self.prefix = prefix
        all_anchors: list[str] = []
        self._slices: dict[str, tuple[int, int]] = {}
        cursor = 0
        for tpl in self.templates:
            for anchor in tpl.anchors:
                all_anchors.append(f"{prefix}{anchor}")
            self._slices[tpl.template_id] = (cursor, cursor + len(tpl.anchors))
            cursor += len(tpl.anchors)

        self._matrix = l2_normalize(embedder.encode(all_anchors, batch_size=32))

    def recommend(
        self,
        opening_text: str,
        embedder: Embedder,
        *,
        top_k: int = 3,
        min_score: float = 0.80,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        q_vec = l2_normalize(embedder.encode([f"{self.prefix}{opening_text}"]))[0]
        sims = (self._matrix @ q_vec).astype(np.float32)

        ranked: list[dict[str, Any]] = []
        for tpl in self.templates:
            start, end = self._slices[tpl.template_id]
            tpl_sims = np.sort(sims[start:end])[::-1]
            # Media de los 2 mejores anclas para robustez frente a jerga variada
            score = float(np.mean(tpl_sims[: min(2, len(tpl_sims))]))
            ranked.append(
                {
                    "template_id": tpl.template_id,
                    "name": tpl.name,
                    "specialty": tpl.specialty,
                    "score": round(score, 4),
                }
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        top = ranked[0] if ranked else None
        recommended = (
            top["template_id"] if (top is not None and top["score"] >= min_score) else "manual"
        )
        return {
            "recommended_template_id": recommended,
            "top_score": top["score"] if top else 0.0,
            "candidates": ranked[:top_k],
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }


# ---------------------------------------------------------------------------
# 5. Resaltado / agrupación automática en "Libreta Inteligente" (#215)
# ---------------------------------------------------------------------------

_SECTION_UI_META: dict[str, tuple[str, str]] = {
    "MOTIVO_CONSULTA": ("#2563EB", "Motivo de Consulta"),
    "ANTECEDENTES": ("#7C3AED", "Antecedentes"),
    "EXAMEN_FISICO": ("#059669", "Examen Físico"),
    "IMPRESION_DIAGNOSTICA": ("#D97706", "Impresión Diagnóstica"),
    "PLAN_TRATAMIENTO": ("#0891B2", "Plan / Tratamiento"),
    "POR_UBICAR": ("#6B7280", "Por Ubicar (Revisar)"),
}


def annotate_smart_notebook(
    raw_text: str,
    anchor_index: dict[str, Any],
    embedder: Embedder,
    *,
    threshold: float = 0.85,
    min_margin: float = 0.005,
    high_conf_score: float = 0.87,
    pre_segmented: list[str] | None = None,
) -> dict[str, Any]:
    """Devuelve bloques coloreados con nivel de confianza y flag `needs_review` para la UI (#215)."""
    started = time.perf_counter()
    mapped = map_clinical_text(
        raw_text,
        anchor_index,
        embedder,
        threshold=threshold,
        min_margin=min_margin,
        scoring="top2_mean",
        pre_segmented=pre_segmented,
    )

    blocks: list[dict[str, Any]] = []
    review_count = 0
    for idx, item in enumerate(mapped["trace"]):
        sec = item["assigned"]
        score = float(item["score"])
        margin = float(item["margin"])
        color, badge = _SECTION_UI_META.get(sec, ("#6B7280", sec))

        if sec == "POR_UBICAR":
            conf = "low"
            needs_review = True
        elif score >= high_conf_score and margin >= 0.01:
            conf = "high"
            needs_review = False
        else:
            conf = "medium"
            needs_review = False

        if needs_review:
            review_count += 1

        block: dict[str, Any] = {
            "index": idx,
            "text": item["text"],
            "section": sec,
            "color_hex": color,
            "badge": badge,
            "score": round(score, 4),
            "margin": round(margin, 4),
            "confidence_level": conf,
            "needs_review": needs_review,
        }
        if sec == "EXAMEN_FISICO":
            block["inline_vitals"] = extract_vitals_regex(item["text"])
        blocks.append(block)

    return {
        "blocks_count": len(blocks),
        "needs_review_count": review_count,
        "vitals_total": mapped["vitals"],
        "blocks": blocks,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }
