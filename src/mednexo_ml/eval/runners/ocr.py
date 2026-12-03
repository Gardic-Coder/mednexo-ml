"""Evaluación de OCR: CER, exact-match, términos y cortes por tipo de página."""

from __future__ import annotations

from typing import Any

from mednexo_ml.eval.metrics import (
    char_error_rate,
    exact_match,
    mean,
    percentile,
    term_recall,
)
from mednexo_ml.eval.terms import CLINICAL_TERMS


def evaluate(
    golden: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    terms: tuple[str, ...] = CLINICAL_TERMS,
) -> dict[str, Any]:
    cers: list[float] = []
    exact = 0
    recalls: list[float] = []
    latencies: list[float] = []
    grouped: dict[str, list[float]] = {}

    for row in golden:
        expected_text = str(row.get("text") or "")
        prediction = predictions.get(str(row["id"])) or {}
        hypothesis = str(prediction.get("text") or "")

        cer = char_error_rate(expected_text, hypothesis)
        cers.append(cer)
        if exact_match(expected_text, hypothesis):
            exact += 1

        recall = term_recall(expected_text, hypothesis, row.get("terms") or terms)
        if recall is not None:
            recalls.append(recall)

        latency = prediction.get("latency_ms")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))

        slice_name = str(row.get("slice") or "default")
        grouped.setdefault(slice_name, []).append(cer)

    return {
        "documents": len(golden),
        "cer": mean(cers) or 0.0,
        "exact_match": exact / len(golden) if golden else 0.0,
        "term_recall": mean(recalls),
        "latency_mean_ms": mean(latencies),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "slices": {
            name: {"documents": len(values), "cer": mean(values) or 0.0}
            for name, values in sorted(grouped.items())
        },
    }
