"""Métricas de evaluación compartidas por las tres tareas."""

from __future__ import annotations


def normalize(text: str) -> str:
    """Normaliza para comparar: minúsculas y espacios colapsados."""
    return " ".join(text.lower().split())


def levenshtein(reference: str, hypothesis: str) -> int:
    """Distancia de edición con dos filas (memoria O(min(n, m)))."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    if not hypothesis:
        return len(reference)

    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ref_char != hyp_char)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def char_error_rate(reference: str, hypothesis: str) -> float:
    """CER sobre texto normalizado. Referencia vacía y salida vacía = 0."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def exact_match(reference: str, hypothesis: str) -> bool:
    return normalize(reference) == normalize(hypothesis)
