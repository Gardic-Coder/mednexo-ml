"""Umbrales del gate GB1 y su evaluación.

El gate no decide producto: decide si un artefacto puede publicarse como
`stable` en lugar de `experimental`. La sustitución en la app es del flujo
principal.
"""

from __future__ import annotations

from typing import Any

MIB = 1024 * 1024

FIELD_MAP_THRESHOLDS = {
    "f1": 0.85,
    "value_exact": 0.90,
    "span_exact": 0.80,
    "empty_precision": 0.95,
    "correction_precision": 0.99,
    "digit_changes": 0,
    "hallucinations": 0,
    "latency_p95_ms": 300.0,
}

OCR_THRESHOLDS = {
    "cer_relative_improvement": 0.20,
    "latency_p95_ms": 1500.0,
    "model_bytes": 20 * MIB,
}

ASR_THRESHOLDS = {
    "wer_relative_improvement": 0.15,
    "rtf": 1.0,
}


def _compare(value: float | int | None, op: str, threshold: float | int) -> bool:
    if value is None:
        return False
    if op == ">=":
        return value >= threshold
    if op == "<=":
        return value <= threshold
    if op == ">":
        return value > threshold
    if op == "<":
        return value < threshold
    if op == "==":
        return value == threshold
    raise ValueError(f"operador desconocido: {op}")


def check(
    name: str,
    value: float | int | None,
    op: str,
    threshold: float | int,
    *,
    label: str | None = None,
    skipped: bool = False,
) -> dict[str, Any]:
    return {
        "name": name,
        "label": label or name,
        "value": value,
        "op": op,
        "threshold": threshold,
        "skipped": skipped,
        "passed": True if skipped else _compare(value, op, threshold),
    }


def result(checks: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [item for item in checks if not item["skipped"]]
    return {
        "passed": all(item["passed"] for item in evaluated),
        "checks": checks,
        "evaluated": len(evaluated),
        "failed": [item["name"] for item in evaluated if not item["passed"]],
    }


def relative_improvement(baseline: float | None, candidate: float | None) -> float | None:
    """Mejora relativa de error: `(baseline - candidate) / baseline`."""
    if baseline is None or candidate is None:
        return None
    if baseline == 0:
        return 0.0 if candidate == 0 else -1.0
    return (baseline - candidate) / baseline


def _slice_metric(metrics: dict[str, Any], slice_name: str, metric: str) -> float | None:
    slices = metrics.get("slices") or {}
    return (slices.get(slice_name) or {}).get(metric)


def _delta_block(
    name: str,
    candidate: dict[str, Any],
    baseline: dict[str, Any] | None,
    slice_name: str,
    metric: str,
    label: str,
) -> dict[str, Any]:
    if baseline is None:
        return check(name, None, "<=", 0.0, label=label, skipped=True)
    candidate_value = _slice_metric(candidate, slice_name, metric)
    baseline_value = _slice_metric(baseline, slice_name, metric)
    if candidate_value is None or baseline_value is None:
        return check(name, None, "<=", 0.0, label=label, skipped=True)
    return check(name, candidate_value - baseline_value, "<=", 0.0, label=label)


def fieldmap_gate(metrics: dict[str, Any]) -> dict[str, Any]:
    thresholds = FIELD_MAP_THRESHOLDS
    return result(
        [
            check("f1", metrics.get("f1"), ">=", thresholds["f1"], label="F1 por campo"),
            check(
                "value_exact",
                metrics.get("value_exact"),
                ">=",
                thresholds["value_exact"],
                label="Exact-match de valor",
            ),
            check(
                "span_exact",
                metrics.get("span_exact"),
                ">=",
                thresholds["span_exact"],
                label="Exact-match de span",
            ),
            check(
                "empty_precision",
                metrics.get("empty_precision"),
                ">=",
                thresholds["empty_precision"],
                label="Precisión en campos vacíos",
            ),
            check(
                "correction_precision",
                metrics.get("correction_precision"),
                ">=",
                thresholds["correction_precision"],
                label="Precisión del corrector",
            ),
            check(
                "digit_changes",
                metrics.get("digit_changes"),
                "==",
                thresholds["digit_changes"],
                label="Cambios de dígitos",
            ),
            check(
                "hallucinations",
                metrics.get("hallucinations"),
                "==",
                thresholds["hallucinations"],
                label="Valores inventados",
            ),
            check(
                "latency_p95_ms",
                metrics.get("latency_p95_ms"),
                "<",
                thresholds["latency_p95_ms"],
                label="Latencia p95 (ms)",
            ),
        ]
    )


def ocr_gate(metrics: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    thresholds = OCR_THRESHOLDS
    improvement = None
    if baseline is not None:
        improvement = relative_improvement(baseline.get("cer"), metrics.get("cer"))

    checks = [
        check(
            "cer_relative_improvement",
            improvement,
            ">=",
            thresholds["cer_relative_improvement"],
            label="Mejora relativa de CER",
            skipped=baseline is None,
        ),
        check(
            "latency_p95_ms",
            metrics.get("latency_p95_ms"),
            "<",
            thresholds["latency_p95_ms"],
            label="Latencia p95 por página (ms)",
        ),
        _delta_block(
            "clean_cer_delta",
            metrics,
            baseline,
            "clean",
            "cer",
            "Regresión de CER en limpio",
        ),
    ]
    if metrics.get("model_bytes") is not None:
        checks.append(
            check(
                "model_bytes",
                metrics.get("model_bytes"),
                "<=",
                thresholds["model_bytes"],
                label="Tamaño del modelo (bytes)",
            )
        )
    return result(checks)


def asr_gate(metrics: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    thresholds = ASR_THRESHOLDS
    improvement = None
    term_delta = None
    if baseline is not None:
        improvement = relative_improvement(baseline.get("wer"), metrics.get("wer"))
        baseline_term = baseline.get("term_recall")
        candidate_term = metrics.get("term_recall")
        if baseline_term is not None and candidate_term is not None:
            term_delta = candidate_term - baseline_term

    checks = [
        check(
            "wer_relative_improvement",
            improvement,
            ">=",
            thresholds["wer_relative_improvement"],
            label="Mejora relativa de WER",
            skipped=baseline is None,
        ),
        check(
            "term_recall_delta",
            term_delta,
            ">=",
            0.0,
            label="Recall de términos clínicos",
            skipped=baseline is None,
        ),
        _delta_block(
            "clean_wer_delta",
            metrics,
            baseline,
            "clean",
            "wer",
            "Regresión de WER en limpio",
        ),
    ]
    if metrics.get("rtf") is not None:
        checks.append(
            check("rtf", metrics.get("rtf"), "<=", thresholds["rtf"], label="RTF (tiempo real)")
        )
    return result(checks)
