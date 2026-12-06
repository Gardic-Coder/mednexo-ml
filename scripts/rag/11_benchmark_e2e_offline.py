#!/usr/bin/env python3
"""Simulación E2E offline: intercala Mapeo de Campos + CIE-10 + RAG con un solo modelo en RAM."""

from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path
from typing import Any

from mednexo_ml.rag.cie10_suggest import Cie10Suggester, evaluate_cie10_suggestions
from mednexo_ml.rag.embed import CachedEmbedder, SentenceTransformerEmbedder
from mednexo_ml.rag.evaluate import evaluate_rag, load_golden_set
from mednexo_ml.rag.field_mapper import (
    build_anchor_index,
    evaluate_field_mapper,
    load_test_cases,
    map_clinical_text,
)
from mednexo_ml.rag.pack import SqliteRagIndex


def _rss_mb() -> float:
    """Devuelve el pico de RAM del proceso en MB (Linux ru_maxrss está en KiB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _stats(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "count": len(ordered),
        "avg_ms": round(statistics.mean(ordered), 2),
        "p50_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "min_ms": round(ordered[0], 2),
        "max_ms": round(ordered[-1], 2),
    }


def main() -> int:
    db_path = Path("rag_artifacts/05_release/v0.1.0/rag_ligero.db")
    anchors_path = Path("configs/field_anchors_v1.yaml")
    field_cases_path = Path("configs/field_mapping_test_cases.jsonl")
    cie10_cases_path = Path("configs/cie10_suggestion_cases.jsonl")
    golden_path = Path("configs/eval_golden.jsonl")
    out_path = Path("rag_artifacts/experiments/e2e_offline_report_polished.json")

    t_boot = time.perf_counter()
    raw_embedder = SentenceTransformerEmbedder(
        "intfloat/multilingual-e5-small", device="cpu", fp16=False
    )
    embedder = CachedEmbedder(raw_embedder, max_size=1024)
    t_model = time.perf_counter() - t_boot
    rss_after_model = _rss_mb()

    anchor_index = build_anchor_index(anchors_path, embedder, prefix="query: ")
    suggester = Cie10Suggester(db_path)
    rag_index = SqliteRagIndex(db_path)
    t_boot_total = time.perf_counter() - t_boot
    rss_after_index = _rss_mb()

    # --- 1) Simulación de uso real intercalado: 5 consultas (Mapeo -> CIE-10 -> RAG) ---
    field_cases = load_test_cases(field_cases_path)
    rag_queries_per_case = [
        "tratamiento de primera linea neumonia adquirida en la comunidad",
        "manejo de urgencia hipertensiva en paciente diabetico",
        "signos de alarma y manejo de dengue sin signos de alarma",
        "manejo inicial de via aerea y trauma en paciente politraumatizado",
        "exploracion fisica signos de apendicitis aguda abdomen",
    ]

    lat_map: list[float] = []
    lat_cie: list[float] = []
    lat_rag: list[float] = []
    interleaved_trace: list[dict[str, Any]] = []

    for idx, (case, rag_q) in enumerate(zip(field_cases, rag_queries_per_case, strict=True), 1):
        # Paso A: Mapeo de campos + Regex signos vitales
        t0 = time.perf_counter()
        mapped = map_clinical_text(
            case["raw_text"],
            anchor_index,
            embedder,
            threshold=0.85,
            min_margin=0.005,
            scoring="top2_mean",
            pre_segmented=[s["text"] for s in case["segments"]],
        )
        ms_map = round((time.perf_counter() - t0) * 1000.0, 2)
        lat_map.append(ms_map)

        # Paso B: Sugerencias CIE-10 encadenadas SOLO sobre DX + Antecedentes (limpio y rápido)
        t0 = time.perf_counter()
        dx_and_ant = ". ".join(
            part
            for part in (
                mapped["fields"].get("IMPRESION_DIAGNOSTICA", ""),
                mapped["fields"].get("ANTECEDENTES", ""),
            )
            if part
        )
        cie_res = suggester.suggest_in_note(
            dx_and_ant or case["raw_text"], embedder, top_k=3, min_score=0.84, prefix="query: "
        )
        ms_cie = round((time.perf_counter() - t0) * 1000.0, 2)
        lat_cie.append(ms_cie)

        # Paso C: Consulta RAG clínica híbrida (RRF: coseno denso + FTS5 BM25) en memoria
        t0 = time.perf_counter()
        q_vec = embedder.encode([f"query: {rag_q}"])[0]
        rag_hits = rag_index.query_hybrid(rag_q, q_vec, top_k=3)
        ms_rag = round((time.perf_counter() - t0) * 1000.0, 2)
        lat_rag.append(ms_rag)

        top_cie = [
            f"{it['original_span']} -> {it['suggestions'][0]['code']}"
            for it in cie_res["items"][:3]
        ]
        top_rag = (
            {
                "source": rag_hits[0]["source_file"],
                "page": rag_hits[0]["page_start"],
                "score": rag_hits[0]["score"],
                "specialty": rag_hits[0]["specialty"],
            }
            if rag_hits
            else None
        )
        interleaved_trace.append(
            {
                "turn": idx,
                "case_id": case["case_id"],
                "ms_map": ms_map,
                "ms_cie10": ms_cie,
                "ms_rag": ms_rag,
                "total_turn_ms": round(ms_map + ms_cie + ms_rag, 2),
                "fields_mapped": sorted(mapped["fields"].keys()),
                "vitals_count": len(mapped["vitals"]),
                "cie10_top": top_cie,
                "rag_top1": top_rag,
            }
        )

    rss_after_interleaved = _rss_mb()

    # Simulación de turno en caliente (edición/consulta repetida aprovechando CachedEmbedder LRU)
    t_warm = time.perf_counter()
    c0, q0 = field_cases[0], rag_queries_per_case[0]
    m0 = map_clinical_text(
        c0["raw_text"],
        anchor_index,
        embedder,
        threshold=0.85,
        min_margin=0.005,
        scoring="top2_mean",
        pre_segmented=[s["text"] for s in c0["segments"]],
    )
    dx_ant0 = ". ".join(
        p
        for p in (
            m0["fields"].get("IMPRESION_DIAGNOSTICA", ""),
            m0["fields"].get("ANTECEDENTES", ""),
        )
        if p
    )
    _ = suggester.suggest_in_note(
        dx_ant0 or c0["raw_text"], embedder, top_k=3, min_score=0.84, prefix="query: "
    )
    _ = rag_index.query_hybrid(q0, embedder.encode([f"query: {q0}"])[0], top_k=3)
    warm_turn_ms = round((time.perf_counter() - t_warm) * 1000.0, 2)
    cache_stats_after_warm = {"hits": embedder.hits, "misses": embedder.misses}

    # --- 2) Evaluaciones formales de calidad de las 3 capacidades (en frío) ---
    embedder.clear_cache()
    field_eval = evaluate_field_mapper(field_cases, anchor_index, embedder, scoring="top2_mean")
    cie10_eval = evaluate_cie10_suggestions(cie10_cases_path, suggester, embedder, prefix="query: ")

    golden = load_golden_set(golden_path)

    def _hybrid_retriever(query: str, top_k: int) -> list[dict[str, Any]]:
        qv = embedder.encode([f"query: {query}"])[0]
        return rag_index.query_hybrid(query, qv, top_k=top_k)

    def _dense_retriever(query: str, top_k: int) -> list[dict[str, Any]]:
        qv = embedder.encode([f"query: {query}"])[0]
        return rag_index.query_dense(qv, top_k=top_k)

    # Calibración de umbral de abstención para e5-small en rag_ligero.db (0.86)
    rag_eval_hybrid = evaluate_rag(
        golden,
        _hybrid_retriever,
        platform="mobile_dlc",
        top_k=5,
        min_score_threshold=0.86,
        min_recall_at_5=0.75,
        min_citation_accuracy=0.90,
        min_abstention_accuracy=0.80,
    )
    rag_eval_dense = evaluate_rag(
        golden,
        _dense_retriever,
        platform="mobile_dlc",
        top_k=5,
        min_score_threshold=0.86,
        min_recall_at_5=0.75,
        min_citation_accuracy=0.90,
        min_abstention_accuracy=0.80,
    )
    rss_peak = _rss_mb()

    report = {
        "model": embedder.model_id,
        "device": "cpu",
        "offline": True,
        "cold_start": {
            "model_load_s": round(t_model, 2),
            "total_ready_s": round(t_boot_total, 2),
        },
        "memory_mb": {
            "after_model_load": rss_after_model,
            "after_cie10_and_anchors": rss_after_index,
            "after_15_interleaved_ops": rss_after_interleaved,
            "peak_max_rss": rss_peak,
        },
        "interleaved_latencies": {
            "field_mapping": _stats(lat_map),
            "cie10_in_note": _stats(lat_cie),
            "rag_query_hybrid": _stats(lat_rag),
            "full_turn_3_ops": _stats([t["total_turn_ms"] for t in interleaved_trace]),
            "warm_cached_turn_3_ops_ms": warm_turn_ms,
            "lru_cache_stats": cache_stats_after_warm,
        },
        "quality_metrics": {
            "field_mapping": {
                "accuracy": field_eval["best_config"]["accuracy"],
                "macro_f1": field_eval["best_config"]["macro_f1"],
                "best_threshold": field_eval["best_config"]["threshold"],
                "best_margin": field_eval["best_config"]["min_margin"],
                "vitals_regex_accuracy": field_eval["vitals_regex_accuracy"],
                "vitals_matched": f"{field_eval['vitals_matched']}/{field_eval['vitals_expected']}",
            },
            "cie10_suggestions": {
                "indexed_codes": cie10_eval["cie10_indexed_codes"],
                "recall_at_1": cie10_eval["recall_at_1"],
                "recall_at_3": cie10_eval["recall_at_3"],
                "recall_at_5": cie10_eval["recall_at_5"],
                "avg_term_ms": cie10_eval["avg_term_latency_ms"],
            },
            "rag_retrieval_225_hybrid_rrf": {
                "platform": rag_eval_hybrid["platform"],
                "gate_passed": rag_eval_hybrid["gate"]["passed"],
                "gate_checks": rag_eval_hybrid["gate"]["checks"],
                "metrics": rag_eval_hybrid["metrics"],
                "slices_specialty": rag_eval_hybrid["slices"]["by_specialty"],
            },
            "rag_retrieval_225_dense_baseline": {
                "platform": rag_eval_dense["platform"],
                "gate_passed": rag_eval_dense["gate"]["passed"],
                "metrics": rag_eval_dense["metrics"],
                "slices_specialty": rag_eval_dense["slices"]["by_specialty"],
            },
        },
        "interleaved_turns": interleaved_trace,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
