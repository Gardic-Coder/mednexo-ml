from __future__ import annotations

from mednexo_ml.eval.metrics import char_error_rate, exact_match, levenshtein, normalize


def test_normalize() -> None:
    assert normalize("  Hola   MUNDO ") == "hola mundo"


def test_levenshtein_basic() -> None:
    assert levenshtein("casa", "casa") == 0
    assert levenshtein("casa", "caza") == 1
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "") == 3


def test_char_error_rate_identity_is_zero() -> None:
    assert char_error_rate("Hemoglobina 12.5", "hemoglobina 12.5") == 0.0


def test_char_error_rate_detects_change() -> None:
    assert char_error_rate("hemoglobina 12.5", "hemoglobina 12.6") > 0


def test_empty_reference() -> None:
    assert char_error_rate("", "") == 0.0
    assert char_error_rate("", "algo") == 1.0


def test_exact_match_is_case_insensitive() -> None:
    assert exact_match("Paciente: Ana", "paciente: ana")
    assert not exact_match("Paciente: Ana", "paciente: Ana María")
