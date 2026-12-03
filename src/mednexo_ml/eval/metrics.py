"""Métricas de evaluación compartidas por las tres tareas."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence


def normalize(text: str) -> str:
    """Normaliza para comparar: minúsculas y espacios colapsados."""
    return " ".join(text.lower().split())


def soft_normalize(text: str) -> str:
    """Como `normalize`, pero además quita tildes (para términos clínicos)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(stripped.split())


def _distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Distancia de edición con dos filas (memoria O(min(n, m)))."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    if not hypothesis:
        return len(reference)

    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ref_item != hyp_item)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def levenshtein(reference: str, hypothesis: str) -> int:
    return _distance(reference, hypothesis)


def char_error_rate(reference: str, hypothesis: str) -> float:
    """CER sobre texto normalizado. Referencia vacía y salida vacía = 0."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER sobre palabras normalizadas. Referencia vacía y salida vacía = 0."""
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _distance(ref, hyp) / len(ref)


def exact_match(reference: str, hypothesis: str) -> bool:
    return normalize(reference) == normalize(hypothesis)


def term_recall(reference: str, hypothesis: str, terms: Sequence[str]) -> float | None:
    """Fracción de términos clínicos presentes en la referencia que aparecen en la salida.

    Devuelve `None` si la referencia no contiene ninguno de los términos.
    """
    ref = soft_normalize(reference)
    present = [term for term in terms if soft_normalize(term) in ref]
    if not present:
        return None
    hyp = soft_normalize(hypothesis)
    found = sum(1 for term in present if soft_normalize(term) in hyp)
    return found / len(present)


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def percentile(values: Sequence[float], quantile: float) -> float | None:
    """Percentil con interpolación lineal. `None` si no hay valores."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * quantile
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return float(ordered[low] * (1 - fraction) + ordered[high] * fraction)
