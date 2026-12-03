"""Evaluación de ASR: WER, CER, términos clínicos, RTF y cortes."""

from __future__ import annotations

from typing import Any

from mednexo_ml.eval.metrics import (
    char_error_rate,
    mean,
    percentile,
    term_recall,
    word_error_rate,
)
from mednexo_ml.eval.terms import CLINICAL_TERMS


def evaluate(
    golden: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    terms: tuple[str, ...] = CLINICAL_TERMS,
) -> dict[str, Any]:
    wers: list[float] = []
    cers: list[float] = []
    term_wers: list[float] = []
    recalls: list[float] = []
    rtfs: list[float] = []
    latencies: list[float] = []
    grouped: dict[str, list[float]] = {}

    for row in golden:
        expected_text = str(row.get("text") or "")
        prediction = predictions.get(str(row["id"])) or {}
        hypothesis = str(prediction.get("text") or "")

        wer = word_error_rate(expected_text, hypothesis)
        wers.append(wer)
        cers.append(char_error_rate(expected_text, hypothesis))

        recall = term_recall(expected_text, hypothesis, row.get("terms") or terms)
        if recall is not None:
            recalls.append(recall)
            term_wers.append(wer)

        latency = prediction.get("latency_ms")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))
            audio_seconds = prediction.get("audio_seconds")
            if isinstance(audio_seconds, (int, float)) and audio_seconds > 0:
                rtfs.append(float(latency) / 1000.0 / float(audio_seconds))

        slice_name = str(row.get("slice") or "default")
        grouped.setdefault(slice_name, []).append(wer)

    return {
        "documents": len(golden),
        "wer": mean(wers) or 0.0,
        "cer": mean(cers) or 0.0,
        "term_wer": mean(term_wers),
        "term_recall": mean(recalls),
        "rtf": mean(rtfs),
        "latency_mean_ms": mean(latencies),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "slices": {
            name: {"documents": len(values), "wer": mean(values) or 0.0}
            for name, values in sorted(grouped.items())
        },
    }
