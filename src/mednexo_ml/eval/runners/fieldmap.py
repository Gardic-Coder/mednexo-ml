"""Evaluación de extracción de campos con spans."""

from __future__ import annotations

from typing import Any

from mednexo_ml.eval.metrics import mean, normalize, percentile


def _digits(text: str) -> str:
    return "".join(char for char in text if char.isdigit())


def _as_value(raw: Any) -> str:
    if raw is None:
        return ""
    return raw if isinstance(raw, str) else str(raw)


def _span(raw: dict[str, Any]) -> tuple[int, int] | None:
    span = raw.get("span")
    if span is None:
        return None
    if (
        not isinstance(span, (list, tuple))
        or len(span) != 2
        or not all(isinstance(item, int) for item in span)
    ):
        raise ValueError(f"span inválido: {span!r}")
    return int(span[0]), int(span[1])


def _is_hallucination(text: str, value: str, span: tuple[int, int] | None) -> bool:
    """Un valor inventado no aparece en el texto.

    Un span equivocado sobre un valor que sí está en el texto es un error de
    span, no una alucinación.
    """
    present = normalize(value) in normalize(text)
    if span is None:
        return not present
    start, end = span
    if not (0 <= start <= end <= len(text)):
        return True
    return text[start:end] != value and not present


def evaluate(
    golden: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    present = value_ok = span_ok = 0
    empty_total = empty_ok = 0
    hallucinations = 0
    corrections = correct_corrections = digit_changes = 0
    missing_documents = 0
    latencies: list[float] = []

    for row in golden:
        document_id = str(row["id"])
        text = _as_value(row.get("text"))
        fields = row.get("fields") or {}
        prediction = predictions.get(document_id)
        if prediction is None:
            missing_documents += 1
        fields_predicted = (prediction or {}).get("fields") or {}

        latency = (prediction or {}).get("latency_ms")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))

        for field_id, expected in fields.items():
            expected_value = _as_value(expected.get("value"))
            predicted = fields_predicted.get(field_id) or {}
            predicted_value = _as_value(predicted.get("value"))

            if not expected_value:
                empty_total += 1
                if not predicted_value:
                    empty_ok += 1
                continue

            present += 1
            if not predicted_value:
                false_negative += 1
                continue

            value_matches = normalize(predicted_value) == normalize(expected_value)
            expected_span = _span(expected)
            predicted_span = _span(predicted)
            span_matches = expected_span is not None and expected_span == predicted_span

            if value_matches:
                value_ok += 1
            if span_matches:
                span_ok += 1
            if value_matches and span_matches:
                true_positive += 1
            else:
                false_positive += 1
                false_negative += 1

        for predicted in fields_predicted.values():
            predicted_value = _as_value(predicted.get("value"))
            if not predicted_value:
                continue
            if _is_hallucination(text, predicted_value, _span(predicted)):
                hallucinations += 1

        # Un campo que no existe en el golden es un falso positivo si trae valor.
        for field_id, predicted in fields_predicted.items():
            if field_id in fields:
                continue
            if _as_value(predicted.get("value")):
                false_positive += 1

        for correction in (prediction or {}).get("corrections") or []:
            corrections += 1
            before = _as_value(correction.get("before"))
            after = _as_value(correction.get("after"))
            same_digits = _digits(before) == _digits(after)
            if not same_digits:
                digit_changes += 1
            expected = fields.get(correction.get("field_id")) or {}
            if (
                expected
                and same_digits
                and normalize(after) == normalize(_as_value(expected.get("value")))
            ):
                correct_corrections += 1

    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "documents": len(golden),
        "missing_documents": missing_documents,
        "fields_present": present,
        "fields_empty": empty_total,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "value_exact": value_ok / present if present else 1.0,
        "span_exact": span_ok / present if present else 1.0,
        "empty_precision": empty_ok / empty_total if empty_total else 1.0,
        "corrections": corrections,
        "correction_precision": correct_corrections / corrections if corrections else 1.0,
        "digit_changes": digit_changes,
        "hallucinations": hallucinations,
        "latency_mean_ms": mean(latencies),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
    }
