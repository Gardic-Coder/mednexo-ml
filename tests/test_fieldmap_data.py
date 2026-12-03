"""Pruebas del loader de datos del extractor de campos (#60.1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mednexo_ml.cli import main
from mednexo_ml.fieldmap.data import (
    FieldmapDataError,
    FieldPrompt,
    assert_no_template_leakage,
    dataset_stats,
    examples_from,
    iter_records,
    load_documents,
    prompt_for,
    record_to_document,
    split_paths,
    write_examples,
)
from mednexo_ml.synth.templates import load_templates, template_to_dict

TEMPLATE_ID = "soap-consulta"
TEXT = (
    "Paciente: Ana Pérez. Motivo de consulta: cefalea intensa desde ayer. "
    "Alergias: ninguna. Vía: oral. Dosis: 12.5 mg."
)


def _template() -> dict:
    templates = {template.template_id: template for template in load_templates()}
    return template_to_dict(templates[TEMPLATE_ID])


def _span(value: str) -> list[int]:
    start = TEXT.index(value)
    return [start, start + len(value)]


def _fields() -> dict:
    return {
        "paciente": {"value": "Ana Pérez", "span": _span("Ana Pérez"), "status": "exact"},
        "motivo_consulta": {
            "value": "cefalea intensa desde ayer",
            "span": _span("cefalea intensa desde ayer"),
            "status": "uncertain",
        },
        "alergias": {"value": "ninguna", "span": _span("ninguna"), "status": "exact"},
        "via": {"value": "oral", "span": _span("oral"), "status": "exact"},
        "dosis": {"value": "12.5 mg", "span": _span("12.5 mg"), "status": "exact"},
        "edad": {"value": "", "span": None, "status": "empty"},
        "diagnostico": {"value": "", "span": None, "status": "empty"},
    }


def _record(**overrides: object) -> dict:
    record = {
        "id": "doc-1",
        "text": TEXT,
        "split": "train",
        "language": "es",
        "layout": "narrative",
        "noise_level": "light",
        "noise_profile": "ocr",
        "slices": ["light-noise", "ocr-noise"],
        "fields": _fields(),
        "template": _template(),
    }
    record.update(overrides)
    return record


def test_positives_keep_exact_spans() -> None:
    document = record_to_document(_record(), augment=False)
    assert document.positives
    for task in document.positives:
        assert task.start is not None
        assert task.end is not None
        assert document.text[task.start : task.end] == task.value


def test_prompt_never_exposes_field_id_or_role() -> None:
    prompt = prompt_for(
        {
            "field_id": "via_secreta",
            "label": "Vía",
            "description": "Vía de administración",
            "type": "enum",
            "enum": ["oral", "intravenosa"],
            "role": "medication_route",
        }
    )
    text = prompt.to_text()
    assert "via_secreta" not in text
    assert "medication_route" not in text
    assert "oral, intravenosa" in text


def test_variants_are_deterministic_and_distinct() -> None:
    prompt = FieldPrompt(
        label="Cédula",
        description="Identificador sintético del paciente con dígito verificador",
        type="identifier",
    )
    first = prompt.variants()
    second = prompt.variants()
    assert first == second
    assert len(first) == 7
    assert len(set(first)) == 7
    assert all("field_id" not in item for item in first)


def test_augmentation_changes_prompt_but_not_document() -> None:
    plain = record_to_document(_record(), augment=False)
    augmented = record_to_document(_record(), augment=True, seed=67)
    canonical = {task.prompt_text for task in plain.tasks}
    assert any(task.prompt_text not in canonical for task in augmented.tasks)
    assert plain.text == augmented.text
    assert [task.field_id for task in plain.tasks] == [task.field_id for task in augmented.tasks]


def test_augmentation_is_reproducible() -> None:
    one = record_to_document(_record(), augment=True, seed=11)
    two = record_to_document(_record(), augment=True, seed=11)
    assert [task.prompt_text for task in one.tasks] == [task.prompt_text for task in two.tasks]


def test_uncertain_value_has_reduced_weight() -> None:
    document = record_to_document(_record(), augment=False, uncertain_weight=0.5)
    task = next(item for item in document.tasks if item.field_id == "motivo_consulta")
    assert task.status == "uncertain"
    assert task.weight == 0.5


def test_empty_field_is_a_negative() -> None:
    document = record_to_document(_record(), augment=False)
    task = next(item for item in document.tasks if item.field_id == "edad")
    assert not task.is_positive
    assert task.start is None and task.end is None
    assert task.value == ""
    assert task.weight == 1.0


def test_missing_status_is_skipped() -> None:
    fields = _fields()
    fields["diagnostico"] = {"value": "", "span": None, "status": "missing"}
    document = record_to_document(_record(fields=fields), augment=False)
    assert all(task.field_id != "diagnostico" for task in document.tasks)


def test_wrong_span_raises() -> None:
    fields = _fields()
    fields["alergias"] = {"value": "ninguna", "span": [0, 7], "status": "exact"}
    with pytest.raises(FieldmapDataError, match="span no coincide"):
        record_to_document(_record(fields=fields))


def test_span_out_of_range_raises() -> None:
    fields = _fields()
    fields["alergias"] = {"value": "ninguna", "span": [900, 907], "status": "exact"}
    with pytest.raises(FieldmapDataError, match="fuera de rango"):
        record_to_document(_record(fields=fields))


def test_unknown_field_raises() -> None:
    fields = _fields()
    fields["inventado"] = {"value": "", "span": None, "status": "empty"}
    with pytest.raises(FieldmapDataError, match="campo desconocido"):
        record_to_document(_record(fields=fields))


def test_template_leakage_between_splits_raises() -> None:
    train = record_to_document(_record(), augment=False)
    valid = record_to_document(_record(id="doc-2", split="valid"), augment=False)
    with pytest.raises(FieldmapDataError, match="fuga de plantilla"):
        assert_no_template_leakage([train, valid])


def test_stats_count_positives_and_negatives() -> None:
    document = record_to_document(_record(), augment=False)
    stats = dataset_stats([document])
    assert stats["documents"] == 1
    assert stats["positives"] == 5
    assert stats["negatives"] == 2
    assert stats["by_split"] == {"train": 1}
    assert stats["by_template"] == {TEMPLATE_ID: 1}


def test_examples_flat_contract() -> None:
    document = record_to_document(_record(), augment=False)
    rows = examples_from([document])
    assert len(rows) == len(document.tasks)
    row = next(item for item in rows if item["field_id"] == "dosis")
    assert row["value"] == "12.5 mg"
    assert document.text[row["start"] : row["end"]] == row["value"]
    assert row["prompt"].startswith("Dosis")
    assert row["weight"] == 1.0


def test_write_examples_is_stable(tmp_path: Path) -> None:
    rows = examples_from([record_to_document(_record(), augment=False)])
    first = write_examples(rows, tmp_path / "train.jsonl")
    second = write_examples(reversed(rows), tmp_path / "train-copy.jsonl")
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_split_paths_and_limit(tmp_path: Path) -> None:
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "train-00000.jsonl").write_text(
        json.dumps(_record(), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (shards / "train-00001.jsonl").write_text(
        json.dumps(_record(id="doc-2"), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    assert [path.name for path in split_paths(shards, ["train"])] == [
        "train-00000.jsonl",
        "train-00001.jsonl",
    ]
    assert len(list(iter_records(split_paths(shards, ["train"])))) == 2
    documents = load_documents(shards, splits=["train"], augment=False, limit=1)
    assert len(documents) == 1
    assert documents[0].id == "doc-1"


def test_cli_fieldmap_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "train-00000.jsonl").write_text(
        json.dumps(_record(), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    out = tmp_path / "fieldmap"
    code = main(
        [
            "fieldmap",
            "data",
            "--shards",
            str(shards),
            "--out",
            str(out),
            "--splits",
            "train",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stats"]["documents"] == 1
    assert (out / "train.jsonl").is_file()
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["positives"] == 5
