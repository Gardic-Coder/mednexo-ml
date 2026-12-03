"""Pruebas del dataset clínico sintético (#67)."""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path

import pytest

from mednexo_ml.cli import main
from mednexo_ml.shards.manifest import read_manifest, sha256_file, verify
from mednexo_ml.synth.noise import apply_noise
from mednexo_ml.synth.pipeline import (
    BuildConfig,
    SyntheticBuildError,
    build_dataset,
    partition_templates,
)
from mednexo_ml.synth.qa import audit_records, looks_spanish, validate_record
from mednexo_ml.synth.render import RenderError, render_document
from mednexo_ml.synth.templates import (
    TEMPLATE_DIR,
    TemplateError,
    load_template,
    load_templates,
    parse_template,
    template_to_dict,
    total_fields,
)
from mednexo_ml.synth.values import (
    DeterministicValueProvider,
    synthetic_phone,
    synthetic_record_id,
    valid_record_id,
)

PHONE_RE = re.compile(r"^0412-\d{3}\.\d{2}\.\d{2}$")


def _raw_template(template_id: str) -> dict:
    return json.loads((TEMPLATE_DIR / f"{template_id}.json").read_text(encoding="utf-8"))


def _records(out: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted((out / "shards").glob("*.jsonl")):
        records.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    return records


def test_templates_load_and_cover_fields() -> None:
    templates = load_templates()
    assert len(templates) == 10
    assert total_fields(templates) >= 100
    assert len({template.template_id for template in templates}) == len(templates)
    for template in templates:
        assert template.fields
        assert all(field.description for field in template.fields)


def test_template_roundtrip_through_json() -> None:
    for template in load_templates():
        payload = template_to_dict(template)
        assert parse_template(copy.deepcopy(payload)) == template


def test_template_rejects_duplicate_field_id() -> None:
    raw = _raw_template("soap-consulta")
    raw["sections"][1]["fields"].append(copy.deepcopy(raw["sections"][1]["fields"][0]))
    with pytest.raises(TemplateError, match="duplicado"):
        parse_template(raw)


def test_template_rejects_unsupported_cardinality() -> None:
    raw = _raw_template("soap-consulta")
    raw["sections"][1]["fields"][0]["cardinality"] = "many"
    with pytest.raises(TemplateError, match="cardinality"):
        parse_template(raw)


def test_template_requires_enum_values() -> None:
    raw = _raw_template("soap-consulta")
    for section in raw["sections"]:
        for field in section["fields"]:
            if field["type"] == "enum":
                field.pop("enum")
    with pytest.raises(TemplateError, match="enum"):
        parse_template(raw)


def test_value_provider_is_deterministic_and_complete() -> None:
    template = load_template(TEMPLATE_DIR / "nota-ingreso.json")
    provider = DeterministicValueProvider()

    first = provider.values_for(template, random.Random("seed-1"))
    second = provider.values_for(template, random.Random("seed-1"))
    assert first == second

    for field in template.fields:
        if field.required:
            assert first[field.field_id].strip()
    assert valid_record_id(first["cedula"])
    assert PHONE_RE.match(first["telefono"])
    assert first["fecha_ingreso"].count("/") == 2


def test_value_provider_identifiers_and_phones_are_synthetic() -> None:
    rng = random.Random(7)
    for _ in range(50):
        assert valid_record_id(synthetic_record_id(rng))
        assert PHONE_RE.match(synthetic_phone(rng))
    assert not valid_record_id("HC-12345678-0")
    assert not valid_record_id("1234567890")


def test_synthetic_identifiers_have_valid_check_digit() -> None:
    rng = random.Random("ids")
    values = {synthetic_record_id(rng) for _ in range(200)}
    assert len(values) == 200
    assert all(valid_record_id(value) for value in values)


@pytest.mark.parametrize("layout", ["mixed", "narrative", "table"])
def test_renderer_keeps_exact_spans(layout: str) -> None:
    provider = DeterministicValueProvider()
    for template in load_templates():
        values = provider.values_for(template, random.Random(f"{layout}:{template.template_id}"))
        optional = [field.field_id for field in template.fields if not field.required]
        empties = {optional[0]} if optional else set()
        document = render_document(
            template,
            values,
            layout=layout,
            rng=random.Random("layout"),
            empty_fields=empties,
        )
        assert document.empty_fields == tuple(sorted(empties))
        for field_id, (start, end) in document.spans.items():
            assert document.text[start:end] == values[field_id]
        assert empties.isdisjoint(document.spans)


def test_renderer_rejects_emptying_required_or_unknown_field() -> None:
    template = load_template(TEMPLATE_DIR / "receta.json")
    values = DeterministicValueProvider().values_for(template, random.Random(1))
    with pytest.raises(RenderError, match="obligatorio"):
        render_document(template, values, empty_fields={"paciente"})
    with pytest.raises(RenderError, match="desconocido"):
        render_document(template, values, empty_fields={"no_existe"})


def test_renderer_requires_required_values() -> None:
    template = load_template(TEMPLATE_DIR / "receta.json")
    values = DeterministicValueProvider().values_for(template, random.Random(1))
    values["dosis"] = ""
    with pytest.raises(RenderError, match="obligatorios"):
        render_document(template, values)


def _sample_document():
    template = load_template(TEMPLATE_DIR / "soap-consulta.json")
    values = DeterministicValueProvider().values_for(template, random.Random("doc"))
    return render_document(template, values, rng=random.Random("doc")), values


def test_clean_noise_is_identity() -> None:
    document, _ = _sample_document()
    noisy = apply_noise(document, level="clean", profile="none", rng=random.Random(1))
    assert noisy.text == document.text
    assert all(projection.status == "exact" for projection in noisy.fields.values())


def test_noise_projects_every_span_to_the_noisy_text() -> None:
    document, _ = _sample_document()
    for level in ("light", "medium", "hard"):
        for profile in ("ocr", "asr", "mixed"):
            noisy = apply_noise(
                document, level=level, profile=profile, rng=random.Random(f"{level}:{profile}")
            )
            for projection in noisy.fields.values():
                assert projection.status in {"exact", "uncertain", "missing", "empty"}
                if projection.span is not None:
                    start, end = projection.span
                    assert noisy.text[start:end] == projection.value


def test_hard_noise_changes_text_and_is_deterministic() -> None:
    document, _ = _sample_document()
    first = apply_noise(document, level="hard", profile="asr", rng=random.Random(9))
    second = apply_noise(document, level="hard", profile="asr", rng=random.Random(9))
    assert first.text == second.text
    assert first.text != document.text


def test_noise_rejects_unknown_level_or_profile() -> None:
    document, _ = _sample_document()
    with pytest.raises(ValueError, match="nivel"):
        apply_noise(document, level="extremo")
    with pytest.raises(ValueError, match="perfil"):
        apply_noise(document, level="light", profile="telefono")


def test_partition_is_disjoint_and_leaves_test_unseen() -> None:
    templates = load_templates()
    partition = partition_templates(templates, BuildConfig(out=Path("/tmp/x")))
    splits = {split: {item.template_id for item in group} for split, group in partition.items()}
    assert splits["train"] and splits["valid"] and splits["test"]
    assert splits["train"].isdisjoint(splits["valid"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["valid"].isdisjoint(splits["test"])


def _build(out: Path, count: int = 24, seed: int = 67, resume: bool = False) -> dict:
    return build_dataset(BuildConfig(out=out, count=count, seed=seed, shard_size=5, resume=resume))


def test_build_dataset_is_valid_and_resumable(tmp_path: Path) -> None:
    out = tmp_path / "data"
    result = _build(out)
    assert result["qa_ok"] is True
    assert result["documents"] == 24

    manifest = read_manifest(out / "manifest.jsonl")
    assert sum(record["rows"] for record in manifest) == 24
    assert verify(manifest, out) == []

    records = _records(out)
    assert len(records) == 24
    assert {record["split"] for record in records} == {"train", "valid", "test"}
    assert (out / "templates.jsonl").is_file()
    assert (out / "dataset_card.md").is_file()
    assert (out / "qa.json").is_file()

    sums = (out / "SHA256SUMS").read_text().splitlines()
    assert sums
    for line in sums:
        digest, name = line.split("  ", 1)
        assert sha256_file(out / name) == digest

    resumed = _build(out, resume=True)
    assert resumed["reused_shards"] == resumed["shards"]
    assert resumed["generated_shards"] == 0
    assert resumed["documents"] == 24


def test_build_is_deterministic_by_seed(tmp_path: Path) -> None:
    first = _build(tmp_path / "a", seed=11)
    second = _build(tmp_path / "b", seed=11)
    _build(tmp_path / "c", seed=12)

    for path in sorted((tmp_path / "a" / "shards").glob("*.jsonl")):
        assert path.read_bytes() == (tmp_path / "b" / "shards" / path.name).read_bytes()
        assert path.read_bytes() != (tmp_path / "c" / "shards" / path.name).read_bytes()
    assert first["stats"] == second["stats"]


def test_resume_rejects_changed_parameters(tmp_path: Path) -> None:
    out = tmp_path / "data"
    _build(out)
    with pytest.raises(SyntheticBuildError, match="no coinciden"):
        _build(out, seed=99, resume=True)


def test_test_split_only_uses_unseen_templates(tmp_path: Path) -> None:
    out = tmp_path / "data"
    result = _build(out)
    records = _records(out)
    test_templates = {r["template_id"] for r in records if r["split"] == "test"}
    assert test_templates == set(result["template_partition"]["test"])
    assert test_templates.isdisjoint(result["template_partition"]["train"])


def test_language_heuristic_survives_ocr_breaks() -> None:
    assert looks_spanish("Paci.ente: Ana. Fecha: 01/01/2026. Dosis: 50 mg. Via oral.")
    assert not looks_spanish("Patient name: Ana. Date: 01/01/2026. Dose: 50 mg.")


def test_qa_detects_tampered_spans(tmp_path: Path) -> None:
    out = tmp_path / "data"
    _build(out)
    record = copy.deepcopy(_records(out)[0])
    field_id = next(iter(record["fields"]))
    record["fields"][field_id]["value"] = record["fields"][field_id]["value"] + "X"

    template = load_template(TEMPLATE_DIR / f"{record['template_id']}.json")
    errors = validate_record(record, template)
    assert any("text[start:end] != value" in error for error in errors)

    audit = audit_records([record], [template])
    assert audit["ok"] is False


def test_qa_detects_cross_split_leakage(tmp_path: Path) -> None:
    out = tmp_path / "data"
    _build(out)
    records = _records(out)
    source = next(record for record in records if record["split"] == "train")
    template = load_template(TEMPLATE_DIR / f"{source['template_id']}.json")
    duplicate = copy.deepcopy(source)
    duplicate["id"] = "copia-test"
    duplicate["split"] = "test"
    audit = audit_records([source, duplicate], [template])
    assert any(
        "duplicado entre" in error or "plantilla compartida" in error for error in audit["errors"]
    )


def test_cli_synth_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "data"
    code = main(
        [
            "synth",
            "build",
            "--out",
            str(out),
            "--count",
            "12",
            "--shard-size",
            "6",
            "--seed",
            "5",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["documents"] == 12
    assert payload["qa_ok"] is True
    assert (out / "manifest.jsonl").is_file()
