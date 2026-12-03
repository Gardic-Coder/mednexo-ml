from __future__ import annotations

import json
from pathlib import Path

import pytest

from mednexo_ml.cli import main
from mednexo_ml.eval.loaders import EvalError
from mednexo_ml.eval.suite import evaluate_suite, load_suite


def _demo_suite(repo_root: Path) -> Path:
    return repo_root / "eval" / "demo" / "suite.yaml"


def test_load_suite_demo(repo_root: Path) -> None:
    suite = load_suite(_demo_suite(repo_root))
    assert suite.name == "gb1-demo"
    assert suite.dataset_revision == "synthetic-demo-v0"
    assert set(suite.tasks) == {"fieldmap", "ocr", "asr"}
    assert suite.tasks["fieldmap"].baseline == "publico"
    assert suite.tasks["fieldmap"].candidates["maestro"].gate is False


def test_load_suite_rechaza_tarea_desconocida(tmp_path: Path) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(
        "suite: x\ntasks:\n  voz:\n    golden: g.jsonl\n    candidates:\n      a: a.jsonl\n",
        encoding="utf-8",
    )
    with pytest.raises(EvalError, match="tarea desconocida"):
        load_suite(path)


def test_load_suite_rechaza_baseline_inexistente(tmp_path: Path) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(
        "suite: x\ntasks:\n  ocr:\n    golden: g.jsonl\n"
        "    baseline: publico\n    candidates:\n      propio: p.jsonl\n",
        encoding="utf-8",
    )
    with pytest.raises(EvalError, match="baseline"):
        load_suite(path)


def test_evaluate_suite_demo_genera_informe(repo_root: Path, tmp_path: Path) -> None:
    report = evaluate_suite(_demo_suite(repo_root), tmp_path)

    assert report["suite"] == "gb1-demo"
    assert set(report["tasks"]) == {"fieldmap", "ocr", "asr"}
    assert report["provenance"]["schema"] == 1

    for task in ("fieldmap", "ocr", "asr"):
        block = report["tasks"][task]
        assert block["baseline"] == "publico"
        assert block["candidates"]["propio"]["gate"]["passed"] is True
        assert block["candidates"]["publico"]["gate_enabled"] is False
        assert block["candidates"]["maestro"]["gate_enabled"] is False

    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Informe de evaluación — gb1-demo" in markdown
    assert "Gate — `propio`: pasa" in markdown
    assert "| `maestro`" in markdown
    assert "MiB" in markdown

    cards = list((tmp_path / "model-cards").glob("*.md"))
    assert {card.name for card in cards} == {
        "fieldmap-publico.md",
        "fieldmap-propio.md",
        "fieldmap-maestro.md",
        "ocr-publico.md",
        "ocr-propio.md",
        "ocr-maestro.md",
        "asr-publico.md",
        "asr-propio.md",
        "asr-maestro.md",
    }
    assert "referencia (sin gate)" in (tmp_path / "model-cards" / "asr-maestro.md").read_text(
        encoding="utf-8"
    )


def _write_suite(tmp_path: Path, *, baseline: str = "publico") -> Path:
    text = "Paciente: Ana."
    golden = {
        "id": "d1",
        "text": text,
        "fields": {"paciente": {"value": "Ana", "span": [10, 13]}},
    }
    empty = {"id": "d1", "fields": {"paciente": {"value": ""}}, "latency_ms": 10.0}
    (tmp_path / "golden.jsonl").write_text(json.dumps(golden) + "\n", encoding="utf-8")
    for name in ("publico", "propio"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(empty) + "\n", encoding="utf-8")

    path = tmp_path / "suite.yaml"
    path.write_text(
        "suite: failing\ntasks:\n  fieldmap:\n    golden: golden.jsonl\n"
        f"    baseline: {baseline}\n    candidates:\n"
        "      publico: publico.jsonl\n      propio: propio.jsonl\n",
        encoding="utf-8",
    )
    return path


def test_eval_suite_cli_sin_fail_on_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _write_suite(tmp_path)
    out = tmp_path / "out"
    assert main(["eval", "suite", "--suite", str(suite), "--out", str(out)]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["tasks"]["fieldmap"]["propio"] == "falla"
    assert (out / "report.json").is_file()
    assert (out / "report.md").is_file()


def test_eval_suite_cli_fail_on_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    suite = _write_suite(tmp_path)
    code = main(
        [
            "eval",
            "suite",
            "--suite",
            str(suite),
            "--out",
            str(tmp_path / "out"),
            "--fail-on-gate",
        ]
    )
    assert code == 1
    assert "no superan el gate" in capsys.readouterr().err
