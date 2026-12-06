#!/usr/bin/env python3
"""Prueba real de sugerencias offline de terminología CIE-10 sobre `rag_ligero.db` (#241)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mednexo_ml.rag.cie10_suggest import Cie10Suggester, evaluate_cie10_suggestions
from mednexo_ml.rag.embed import SentenceTransformerEmbedder


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa sugerencias de reemplazo CIE-10 sobre rag_ligero.db."
    )
    parser.add_argument(
        "--db", type=Path, default=Path("rag_artifacts/05_release/v0.1.0/rag_ligero.db")
    )
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--cases", type=Path, default=Path("configs/cie10_suggestion_cases.jsonl"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("rag_artifacts/experiments/cie10_suggestions/report.json"),
    )
    args = parser.parse_args()

    prefix = "query: " if "e5" in args.model.lower() else ""
    embedder = SentenceTransformerEmbedder(args.model, device=args.device, fp16=False)
    suggester = Cie10Suggester(args.db)

    eval_report = evaluate_cie10_suggestions(args.cases, suggester, embedder, prefix=prefix)

    sample_note = (
        "Paciente acude por infección de orina y dolor de cabeza intenso desde hace 2 días. "
        "Antecedente de presión alta y piedras en la vesícula. "
        "Al examen físico TA: 145/90 mmHg, FC: 86 lpm. "
        "Se plantea apendicitis aguda versus covid-19 virus identificado."
    )
    note_demo = suggester.suggest_in_note(
        sample_note, embedder, top_k=3, min_score=0.83, prefix=prefix
    )

    payload = {"benchmark": eval_report, "note_demo": note_demo}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "model": eval_report["model"],
                "cie10_indexed_codes": eval_report["cie10_indexed_codes"],
                "recall_at_1": eval_report["recall_at_1"],
                "recall_at_3": eval_report["recall_at_3"],
                "recall_at_5": eval_report["recall_at_5"],
                "avg_term_latency_ms": eval_report["avg_term_latency_ms"],
                "note_demo_latency_ms": note_demo["latency_ms"],
                "note_demo_suggestions": note_demo["suggestions_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("\n--- RESULTADOS POR TÉRMINO ---")
    for d in eval_report["details"]:
        top = d["top3"][0]
        mark = f"HIT@{d['matched_rank']}" if d["matched_rank"] else "MISS"
        print(
            f"  [{mark:5s}] {d['term']:44s} -> {top['code']:6s} ({top['score']:.4f}) {top['description']}"
        )

    print("\n--- DEMO SOBRE NOTA MÉDICA COMPLETA ---")
    print("NOTA:", sample_note)
    for item in note_demo["items"]:
        top = item["suggestions"][0]
        print(
            f"  '{item['original_span']}' [{item['start']}:{item['end']}] "
            f"=> {top['replacement']} (score={top['score']:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
