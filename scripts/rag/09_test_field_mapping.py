#!/usr/bin/env python3
"""Experimento aislado: mapeo semántico de campos clínicos con anclas + Regex numérico."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from mednexo_ml.rag.embed import SentenceTransformerEmbedder
from mednexo_ml.rag.field_mapper import (
    build_anchor_index,
    evaluate_field_mapper,
    load_test_cases,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa mapeo semántico de campos de historia clínica con anclas y Regex."
    )
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--prefix", default=None, help="Prefijo de entrada (auto para E5)")
    parser.add_argument("--scoring", default="top2_mean", choices=["top2_mean", "max", "centroid"])
    parser.add_argument("--anchors", type=Path, default=Path("configs/field_anchors_v1.yaml"))
    parser.add_argument(
        "--cases", type=Path, default=Path("configs/field_mapping_test_cases.jsonl")
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("rag_artifacts/experiments/field_mapping")
    )
    args = parser.parse_args()

    prefix = args.prefix
    if prefix is None:
        prefix = "query: " if "e5" in args.model.lower() else ""

    slug = re.sub(r"[^a-z0-9]+", "_", args.model.lower()).strip("_")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    anchors_out = args.out_dir / f"anchors_{slug}.json"

    embedder = SentenceTransformerEmbedder(
        args.model, device=args.device, fp16=(args.device == "cuda")
    )
    anchor_index = build_anchor_index(args.anchors, embedder, prefix=prefix, out_path=anchors_out)
    cases = load_test_cases(args.cases)
    report = evaluate_field_mapper(cases, anchor_index, embedder, scoring=args.scoring)

    report_path = args.out_dir / f"report_{slug}_{args.device}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summary = {k: v for k, v in report.items() if k != "demos"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nReporte completo guardado en: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
