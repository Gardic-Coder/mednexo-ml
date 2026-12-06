"""Prototipo experimental de mapeo semántico de campos clínicos con anclas y Regex."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mednexo_ml.rag.embed import Embedder, l2_normalize

# Conectores clínicos frecuentes para partir bloques largos sin puntuación en dictado Whisper.
_CLINICAL_SPLIT_RE = re.compile(
    r"(?<!^)\s+(?=(?:al examen f[ií]sico|examen f[ií]sico:|antecedentes(?:\s+de)?:?|impresi[oó]n diagn[oó]stica:?|plan(?:\s+de\s+tratamiento)?:?)\b)",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<!\bDr)(?<!\bDra)(?<!\bSr)(?<!\bSra)(?<!\bmg)(?<!\bml)(?<!\baprox)(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÜÑ0-9])"
)

# Regex clínicos para extracción numérica fina sobre bloques clasificados en EXAMEN_FISICO.
_VITALS_PATTERNS: dict[str, re.Pattern[str]] = {
    "ta": re.compile(
        r"\b(?:TA|PA|tensi[oó]n arterial|presi[oó]n arterial)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b",
        re.IGNORECASE,
    ),
    "fc_lpm": re.compile(
        r"\b(?:FC|frecuencia card[ií]aca|pulso)\s*[:=]?\s*(\d{2,3})(?:\s*(?:lpm|lat/min))?\b",
        re.IGNORECASE,
    ),
    "fr_rpm": re.compile(
        r"\b(?:FR|frecuencia respiratoria)\s*[:=]?\s*(\d{1,2})(?:\s*rpm)?\b",
        re.IGNORECASE,
    ),
    "temp_c": re.compile(
        r"(?:\b(?:Temp(?:eratura)?|T)\s*°?\s*[:=]?\s*)(\d{2}(?:[.,]\d)?)\s*(?:°\s*C|grados)?\b",
        re.IGNORECASE,
    ),
    "spo2_pct": re.compile(
        r"\b(?:SpO2|SatO2|saturaci[oó]n(?:\s+de\s+O2)?)\s*[:=]?\s*(\d{2,3})\s*%?",
        re.IGNORECASE,
    ),
    "peso_kg": re.compile(
        r"\bpeso\s*[:=]?\s*(\d{2,3}(?:[.,]\d)?)\s*kg\b",
        re.IGNORECASE,
    ),
    "talla_cm": re.compile(
        r"\btalla\s*[:=]?\s*(\d{2,3})\s*cm\b",
        re.IGNORECASE,
    ),
    "glicemia_mg_dl": re.compile(
        r"\bglicemia\s*[:=]?\s*(\d{2,3})\s*(?:mg/d[lL])?\b",
        re.IGNORECASE,
    ),
}


def segment_clinical_text(raw_text: str) -> list[str]:
    """Divide texto clínico crudo en oraciones preservando decimales y abreviaturas."""
    segments: list[str] = []
    for raw_line in raw_text.replace("\r\n", "\n").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        for sent in _SENTENCE_BOUNDARY_RE.split(line):
            for sub in _CLINICAL_SPLIT_RE.split(sent):
                cleaned = sub.strip()
                if cleaned:
                    segments.append(cleaned)
    return segments


def extract_vitals_regex(text: str) -> dict[str, int | float]:
    """Extrae signos vitales estructurados desde un texto de examen físico."""
    vitals: dict[str, int | float] = {}

    ta_match = _VITALS_PATTERNS["ta"].search(text)
    if ta_match:
        vitals["ta_sistolica"] = int(ta_match.group(1))
        vitals["ta_diastolica"] = int(ta_match.group(2))

    for key in ("fc_lpm", "fr_rpm", "spo2_pct", "talla_cm", "glicemia_mg_dl"):
        m = _VITALS_PATTERNS[key].search(text)
        if m:
            vitals[key] = int(m.group(1))

    for key in ("temp_c", "peso_kg"):
        m = _VITALS_PATTERNS[key].search(text)
        if m:
            val = float(m.group(1).replace(",", "."))
            vitals[key] = int(val) if val.is_integer() and key == "peso_kg" else val

    return vitals


def load_anchors_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe la plantilla de anclas: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_anchor_index(
    anchors_config_path: Path,
    embedder: Embedder,
    *,
    prefix: str = "",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Paso A: precomputa los vectores L2-normalizados de todas las anclas de la plantilla."""
    cfg = load_anchors_config(anchors_config_path)
    sections_cfg: dict[str, Any] = cfg["sections"]

    section_names: list[str] = []
    anchor_texts: list[str] = []
    for sec_name, sec_body in sections_cfg.items():
        for phrase in sec_body["anchors"]:
            section_names.append(sec_name)
            anchor_texts.append(phrase)

    prefixed = [f"{prefix}{t}" for t in anchor_texts]
    vectors = l2_normalize(embedder.encode(prefixed, batch_size=32))

    # Construir índice compacto por sección (anclas + centroide L2).
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sec_name, text, vec in zip(section_names, anchor_texts, vectors, strict=True):
        grouped[sec_name].append({"text": text, "vector": [round(float(x), 6) for x in vec]})

    index: dict[str, Any] = {
        "schema": 1,
        "template_id": cfg.get("template_id", "historia_clinica_v1"),
        "fallback_section": cfg.get("fallback_section", "POR_UBICAR"),
        "model": embedder.model_id,
        "dimensions": embedder.dimensions,
        "prefix": prefix,
        "total_anchors": len(anchor_texts),
        "sections": dict(grouped),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(index, ensure_ascii=False) + "\n", encoding="utf-8")
        index["saved_path"] = str(out_path)
        index["size_kb"] = round(out_path.stat().st_size / 1024, 2)
    return index


def _score_vector_against_anchors(
    vec: np.ndarray,
    section_matrices: dict[str, np.ndarray],
    *,
    scoring: str = "top2_mean",
) -> list[tuple[str, float]]:
    scores: list[tuple[str, float]] = []
    for sec_name, mat in section_matrices.items():
        sims = mat @ vec
        if scoring == "max":
            val = float(np.max(sims))
        elif scoring == "centroid":
            centroid = l2_normalize(np.mean(mat, axis=0))[0]
            val = float(np.dot(centroid, vec))
        else:
            # top2_mean: promedio de las 2 anclas más cercanas (robusto ante subtemas)
            top_k = np.sort(sims)[-min(2, len(sims)) :]
            val = float(np.mean(top_k))
        scores.append((sec_name, val))
    scores.sort(key=lambda pair: -pair[1])
    return scores


def _compile_section_matrices(anchor_index: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        sec: l2_normalize(np.asarray([item["vector"] for item in items], dtype=np.float32))
        for sec, items in anchor_index["sections"].items()
    }


def map_clinical_text(
    raw_text: str,
    anchor_index: dict[str, Any],
    embedder: Embedder,
    *,
    threshold: float = 0.78,
    min_margin: float = 0.01,
    scoring: str = "top2_mean",
    pre_segmented: list[str] | None = None,
) -> dict[str, Any]:
    """Paso B: segmenta, vectoriza, compara contra anclas, aplica umbral y extrae signos vitales."""
    started = time.perf_counter()
    segments = pre_segmented if pre_segmented is not None else segment_clinical_text(raw_text)
    prefix = anchor_index.get("prefix", "")
    fallback = anchor_index.get("fallback_section", "POR_UBICAR")

    if not segments:
        return {"fields": {}, "vitals": {}, "trace": [], "latency_ms": 0.0}

    vecs = l2_normalize(embedder.encode([f"{prefix}{s}" for s in segments], batch_size=32))
    matrices = _compile_section_matrices(anchor_index)

    fields: dict[str, list[str]] = defaultdict(list)
    trace: list[dict[str, Any]] = []

    for seg, vec in zip(segments, vecs, strict=True):
        ranked = _score_vector_against_anchors(vec, matrices, scoring=scoring)
        best_sec, best_score = ranked[0]
        second_sec, second_score = ranked[1] if len(ranked) > 1 else ("", 0.0)
        margin = best_score - second_score

        if best_score < threshold or margin < min_margin:
            assigned = fallback
            reason = "below_threshold" if best_score < threshold else "ambiguous_margin"
        else:
            assigned = best_sec
            reason = "matched"

        fields[assigned].append(seg)
        trace.append(
            {
                "text": seg,
                "assigned": assigned,
                "top1": best_sec,
                "score": round(best_score, 4),
                "runner_up": second_sec,
                "margin": round(margin, 4),
                "reason": reason,
            }
        )

    ef_text = " ".join(fields.get("EXAMEN_FISICO", []))
    vitals = extract_vitals_regex(ef_text) if ef_text else {}
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return {
        "fields": {k: " ".join(v) for k, v in fields.items()},
        "vitals": vitals,
        "trace": trace,
        "latency_ms": latency_ms,
    }


def load_test_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"No existen los casos de prueba: {path}")
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def evaluate_field_mapper(
    test_cases: list[dict[str, Any]],
    anchor_index: dict[str, Any],
    embedder: Embedder,
    *,
    thresholds: list[float] | tuple[float, ...] = (
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.78,
        0.80,
        0.82,
        0.85,
        0.88,
    ),
    margins: list[float] | tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.03),
    scoring: str = "top2_mean",
) -> dict[str, Any]:
    """Precomputa embeddings de los casos de prueba y barre umbrales/márgenes en milisegundos."""
    prefix = anchor_index.get("prefix", "")
    fallback = anchor_index.get("fallback_section", "POR_UBICAR")
    matrices = _compile_section_matrices(anchor_index)

    # Medir latencia real por nota completa (segmentación + vectorización + scoring + regex).
    note_latencies_ms: list[float] = []
    precomputed_items: list[dict[str, Any]] = []

    for case in test_cases:
        t0 = time.perf_counter()
        seg_texts = [s["text"] for s in case["segments"]]
        vecs = l2_normalize(embedder.encode([f"{prefix}{t}" for t in seg_texts], batch_size=32))
        for seg_obj, vec in zip(case["segments"], vecs, strict=True):
            ranked = _score_vector_against_anchors(vec, matrices, scoring=scoring)
            precomputed_items.append(
                {
                    "case_id": case["case_id"],
                    "text": seg_obj["text"],
                    "expected": seg_obj["expected"],
                    "ranked": ranked,
                }
            )
        note_latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

    grid_results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] | None = None

    for th in thresholds:
        for mg in margins:
            correct = 0
            per_label_tp: dict[str, int] = defaultdict(int)
            per_label_fp: dict[str, int] = defaultdict(int)
            per_label_fn: dict[str, int] = defaultdict(int)
            labels_seen: set[str] = set()

            for item in precomputed_items:
                exp = item["expected"]
                labels_seen.add(exp)
                best_sec, best_score = item["ranked"][0]
                second_score = item["ranked"][1][1] if len(item["ranked"]) > 1 else 0.0
                pred = (
                    fallback if (best_score < th or (best_score - second_score) < mg) else best_sec
                )
                labels_seen.add(pred)
                if pred == exp:
                    correct += 1
                    per_label_tp[exp] += 1
                else:
                    per_label_fp[pred] += 1
                    per_label_fn[exp] += 1

            f1s = []
            for lbl in sorted(labels_seen):
                tp = per_label_tp[lbl]
                fp = per_label_fp[lbl]
                fn = per_label_fn[lbl]
                prec = tp / (tp + fp) if (tp + fp) else 0.0
                rec = tp / (tp + fn) if (tp + fn) else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
                f1s.append(f1)

            acc = correct / max(1, len(precomputed_items))
            macro_f1 = sum(f1s) / max(1, len(f1s))
            entry = {
                "threshold": th,
                "min_margin": mg,
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "correct": correct,
                "total": len(precomputed_items),
            }
            grid_results.append(entry)
            if best_cfg is None or (entry["macro_f1"], entry["accuracy"]) > (
                best_cfg["macro_f1"],
                best_cfg["accuracy"],
            ):
                best_cfg = entry

    assert best_cfg is not None
    # Evaluar extracción de signos vitales y obtener demo completa con el mejor umbral.
    vitals_expected_total = 0
    vitals_matched_total = 0
    demo_outputs: list[dict[str, Any]] = []

    for case in test_cases:
        mapped = map_clinical_text(
            case["raw_text"],
            anchor_index,
            embedder,
            threshold=best_cfg["threshold"],
            min_margin=best_cfg["min_margin"],
            scoring=scoring,
            pre_segmented=[s["text"] for s in case["segments"]],
        )
        demo_outputs.append({"case_id": case["case_id"], "mapped": mapped})
        for vk, expected_val in case.get("expected_vitals", {}).items():
            vitals_expected_total += 1
            if mapped["vitals"].get(vk) == expected_val:
                vitals_matched_total += 1

    return {
        "model": embedder.model_id,
        "dimensions": embedder.dimensions,
        "scoring": scoring,
        "anchors_count": anchor_index["total_anchors"],
        "anchors_size_kb": anchor_index.get("size_kb"),
        "best_config": best_cfg,
        "vitals_regex_accuracy": round(vitals_matched_total / max(1, vitals_expected_total), 4),
        "vitals_matched": vitals_matched_total,
        "vitals_expected": vitals_expected_total,
        "avg_note_latency_ms": round(sum(note_latencies_ms) / max(1, len(note_latencies_ms)), 2),
        "note_latencies_ms": note_latencies_ms,
        "top_grid": sorted(grid_results, key=lambda x: (-x["macro_f1"], -x["accuracy"]))[:5],
        "demos": demo_outputs,
    }
