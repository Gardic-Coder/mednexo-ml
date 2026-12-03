from __future__ import annotations

import pytest

from mednexo_ml.eval import gates
from mednexo_ml.eval.loaders import EvalError, index_by_id, load_task, read_jsonl
from mednexo_ml.eval.metrics import (
    mean,
    percentile,
    soft_normalize,
    term_recall,
    word_error_rate,
)
from mednexo_ml.eval.runners import asr, fieldmap, ocr

# --- métricas ---------------------------------------------------------------


def test_soft_normalize_quita_tildes() -> None:
    assert soft_normalize("Migraña  AGUDA") == "migrana aguda"


def test_word_error_rate_basico() -> None:
    assert word_error_rate("paciente con fiebre", "paciente con fiebre") == 0.0
    assert word_error_rate("paciente con fiebre", "paciente con") == pytest.approx(1 / 3)
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "algo") == 1.0


def test_term_recall() -> None:
    terms = ("cefalea", "fiebre", "losartán")
    assert term_recall("cefalea y fiebre", "cefalea y fiebre", terms) == 1.0
    assert term_recall("cefalea y fiebre", "cefalea", terms) == 0.5
    assert term_recall("sin términos", "sin términos", terms) is None


def test_mean_y_percentile() -> None:
    assert mean([]) is None
    assert mean([1.0, 2.0]) == 1.5
    assert percentile([], 0.5) is None
    assert percentile([4.0], 0.95) == 4.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5


# --- gates ------------------------------------------------------------------


def _field_metrics(**overrides: object) -> dict:
    base = {
        "f1": 1.0,
        "value_exact": 1.0,
        "span_exact": 1.0,
        "empty_precision": 1.0,
        "correction_precision": 1.0,
        "digit_changes": 0,
        "hallucinations": 0,
        "latency_p95_ms": 120.0,
    }
    base.update(overrides)
    return base


def test_fieldmap_gate_pasa_con_metricas_perfectas() -> None:
    result = gates.fieldmap_gate(_field_metrics())
    assert result["passed"] is True
    assert result["failed"] == []


def test_fieldmap_gate_falla_por_digitos_y_alucinaciones() -> None:
    result = gates.fieldmap_gate(_field_metrics(digit_changes=1, hallucinations=1))
    assert result["passed"] is False
    assert set(result["failed"]) == {"digit_changes", "hallucinations"}


def test_fieldmap_gate_falla_sin_latencia() -> None:
    result = gates.fieldmap_gate(_field_metrics(latency_p95_ms=None))
    assert result["passed"] is False
    assert "latency_p95_ms" in result["failed"]


def test_relative_improvement() -> None:
    assert gates.relative_improvement(0.2, 0.1) == pytest.approx(0.5)
    assert gates.relative_improvement(0.0, 0.0) == 0.0
    assert gates.relative_improvement(0.0, 0.1) == -1.0
    assert gates.relative_improvement(None, 0.1) is None


def test_ocr_gate_sin_baseline_omite_mejora() -> None:
    metrics = {
        "cer": 0.05,
        "latency_p95_ms": 900.0,
        "model_bytes": 10 * 1024 * 1024,
        "slices": {"clean": {"cer": 0.02}},
    }
    result = gates.ocr_gate(metrics, None)
    skipped = {item["name"] for item in result["checks"] if item["skipped"]}
    assert "cer_relative_improvement" in skipped
    assert "clean_cer_delta" in skipped
    assert result["passed"] is True


def test_ocr_gate_falla_si_el_modelo_pesa_demasiado() -> None:
    metrics = {
        "cer": 0.05,
        "latency_p95_ms": 900.0,
        "model_bytes": 30 * 1024 * 1024,
        "slices": {"clean": {"cer": 0.02}},
    }
    result = gates.ocr_gate(metrics, None)
    assert result["passed"] is False
    assert "model_bytes" in result["failed"]


def test_asr_gate_exige_mejora_contra_baseline() -> None:
    baseline = {
        "wer": 0.30,
        "term_recall": 0.6,
        "slices": {"clean": {"wer": 0.2}},
    }
    candidate = {
        "wer": 0.20,
        "term_recall": 0.9,
        "rtf": 0.5,
        "slices": {"clean": {"wer": 0.1}},
    }
    assert gates.asr_gate(candidate, baseline)["passed"] is True

    worse = {
        "wer": 0.29,
        "term_recall": 0.5,
        "rtf": 1.4,
        "slices": {"clean": {"wer": 0.3}},
    }
    result = gates.asr_gate(worse, baseline)
    assert result["passed"] is False
    assert {"wer_relative_improvement", "term_recall_delta", "rtf"} <= set(result["failed"])


# --- loaders ----------------------------------------------------------------


def test_read_jsonl_ignora_vacias_y_comentarios(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('# comentario\n\n{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    assert [row["id"] for row in read_jsonl(path)] == ["a", "b"]


def test_read_jsonl_rechaza_vacio(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("\n# solo comentario\n", encoding="utf-8")
    with pytest.raises(EvalError):
        read_jsonl(path)


def test_index_by_id_rechaza_duplicados(tmp_path) -> None:
    with pytest.raises(EvalError):
        index_by_id([{"id": "a"}, {"id": "a"}], tmp_path / "x.jsonl")


def test_load_task_rechaza_ids_desconocidos(tmp_path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id": "a"}\n', encoding="utf-8")
    predictions = tmp_path / "pred.jsonl"
    predictions.write_text('{"id": "b"}\n', encoding="utf-8")
    with pytest.raises(EvalError, match="no están en el golden"):
        load_task(golden, {"modelo": predictions})


# --- runners ----------------------------------------------------------------


FIELD_TEXT = "Paciente: Ana. Plan: losartán 50 mg."
FIELD_GOLDEN = [
    {
        "id": "d1",
        "text": FIELD_TEXT,
        "fields": {
            "paciente": {"value": "Ana", "span": [10, 13]},
            "plan": {"value": "losartán 50 mg", "span": [21, 35]},
            "alergias": {"value": ""},
        },
    }
]


def test_fieldmap_runner_perfecto() -> None:
    prediction = {
        "d1": {
            "fields": {
                "paciente": {"value": "Ana", "span": [10, 13]},
                "plan": {"value": "losartán 50 mg", "span": [21, 35]},
                "alergias": {"value": ""},
            },
            "corrections": [
                {
                    "field_id": "plan",
                    "before": "losartan 50 mg",
                    "after": "losartán 50 mg",
                }
            ],
            "latency_ms": 90.0,
        }
    }
    metrics = fieldmap.evaluate(FIELD_GOLDEN, prediction)
    assert metrics["f1"] == 1.0
    assert metrics["value_exact"] == 1.0
    assert metrics["span_exact"] == 1.0
    assert metrics["empty_precision"] == 1.0
    assert metrics["correction_precision"] == 1.0
    assert metrics["digit_changes"] == 0
    assert metrics["hallucinations"] == 0


def test_fieldmap_runner_span_errado_no_es_alucinacion() -> None:
    prediction = {
        "d1": {
            "fields": {
                "paciente": {"value": "Ana", "span": [10, 13]},
                "plan": {"value": "losartán 50 mg", "span": [22, 36]},
                "alergias": {"value": ""},
            }
        }
    }
    metrics = fieldmap.evaluate(FIELD_GOLDEN, prediction)
    assert metrics["span_exact"] == 0.5
    assert metrics["hallucinations"] == 0


def test_fieldmap_runner_detecta_alucinacion_y_digitos() -> None:
    prediction = {
        "d1": {
            "fields": {
                "paciente": {"value": "penicilina", "span": [0, 10]},
                "plan": {"value": "losartán 60 mg", "span": [21, 35]},
                "alergias": {"value": ""},
            },
            "corrections": [{"field_id": "plan", "before": "50 mg", "after": "60 mg"}],
        }
    }
    metrics = fieldmap.evaluate(FIELD_GOLDEN, prediction)
    # "penicilina" no está en el texto y "losartán 60 mg" tampoco (el dígito cambió).
    assert metrics["hallucinations"] == 2
    assert metrics["digit_changes"] == 1
    assert metrics["correction_precision"] == 0.0


def test_fieldmap_runner_cuenta_documentos_faltantes() -> None:
    metrics = fieldmap.evaluate(FIELD_GOLDEN, {})
    assert metrics["missing_documents"] == 1
    assert metrics["false_negative"] == 2


def test_fieldmap_runner_penaliza_campos_extra() -> None:
    prediction = {
        "d1": {
            "fields": {
                "paciente": {"value": "Ana", "span": [10, 13]},
                "plan": {"value": "losartán 50 mg", "span": [21, 35]},
                "alergias": {"value": ""},
                "diagnostico": {"value": "Ana", "span": [10, 13]},
            }
        }
    }
    metrics = fieldmap.evaluate(FIELD_GOLDEN, prediction)
    assert metrics["false_positive"] == 1
    assert metrics["true_positive"] == 2
    assert metrics["f1"] < 1.0


def test_ocr_runner() -> None:
    golden = [
        {"id": "o1", "text": "Hemoglobina 12.5", "slice": "clean"},
        {"id": "o2", "text": "Creatinina 0.9", "slice": "photo"},
    ]
    predictions = {
        "o1": {"text": "Hemoglobina 12.5", "latency_ms": 100.0},
        "o2": {"text": "Creatinina 0.8", "latency_ms": 200.0},
    }
    metrics = ocr.evaluate(golden, predictions)
    assert metrics["cer"] > 0
    assert metrics["exact_match"] == 0.5
    assert set(metrics["slices"]) == {"clean", "photo"}
    assert metrics["latency_p95_ms"] == 195.0


def test_asr_runner() -> None:
    golden = [
        {"id": "a1", "text": "Paciente con cefalea y fiebre", "slice": "clean"},
    ]
    predictions = {
        "a1": {
            "text": "Paciente con cefalea y fiebre",
            "latency_ms": 2000.0,
            "audio_seconds": 4.0,
        }
    }
    metrics = asr.evaluate(golden, predictions)
    assert metrics["wer"] == 0.0
    assert metrics["term_recall"] == 1.0
    assert metrics["rtf"] == 0.5
