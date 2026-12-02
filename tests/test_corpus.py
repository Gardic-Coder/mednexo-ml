from __future__ import annotations

import json
from pathlib import Path

from mednexo_ml.corpus import generate, ground_truth
from mednexo_ml.corpus.labs import Piece


def test_generate_deterministic(tmp_path: Path) -> None:
    first = generate(tmp_path / "a", count=3, seed=11)
    second = generate(tmp_path / "b", count=3, seed=11)

    assert [case["text"] for case in first] == [case["text"] for case in second]
    assert (tmp_path / "a" / "lab-000.png").is_file()
    assert (tmp_path / "a" / "lab-000.json").is_file()


def test_generate_different_seed(tmp_path: Path) -> None:
    first = generate(tmp_path / "a", count=2, seed=11)
    second = generate(tmp_path / "b", count=2, seed=12)
    assert first[0]["text"] != second[0]["text"]


def test_ground_truth_spans_are_inside_text() -> None:
    lines = [[Piece("Paciente: "), Piece("Ana Pérez", "PERSON")], [Piece("Hemoglobina 12.5")]]
    text, spans = ground_truth(lines)

    assert "Ana Pérez" in text
    assert spans[0]["value"] == "Ana Pérez"
    assert text[spans[0]["start"] : spans[0]["end"]] == "Ana Pérez"


def test_case_json_has_expected_shape(tmp_path: Path) -> None:
    cases = generate(tmp_path, count=1, seed=3)
    data = json.loads((tmp_path / f"{cases[0]['id']}.json").read_text(encoding="utf-8"))
    assert data["kind"] == "ocr"
    assert data["text"]
    assert "spans" in data
