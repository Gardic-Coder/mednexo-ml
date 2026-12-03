"""Pipeline reproducible del dataset clínico sintético (issue #67).

El pipeline es determinista por semilla, reanudable por shard y no usa red. Cada
registro contiene texto sintético, la plantilla completa, los spans exactos y la
proyección de cada campo tras el ruido. QA bloquea la publicación si aparece un
span inválido, un identificador sin checksum, fuga entre splits o texto no
español.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from mednexo_ml.shards.manifest import (
    make_record,
    read_manifest,
    sha256_file,
    verify,
    write_manifest,
)
from mednexo_ml.synth import qa
from mednexo_ml.synth.noise import apply_noise
from mednexo_ml.synth.render import render_document
from mednexo_ml.synth.templates import (
    TemplateError,
    TemplateSpec,
    load_templates,
    template_to_dict,
    total_fields,
)
from mednexo_ml.synth.values import DeterministicValueProvider, ValueProvider

DATASET_NAME = "mednexo-synth-clinical"
DATASET_VERSION = "0.1.0"
DATASET_LICENSE = "Apache-2.0"

DEFAULT_SPLITS = {"train": 0.70, "valid": 0.15, "test": 0.15}

LAYOUT_WEIGHTS = {"mixed": 60, "narrative": 20, "table": 20}

# El reparto de ruido cambia por split: test prioriza el caso difícil.
NOISE_WEIGHTS: dict[str, dict[str, int]] = {
    "train": {"clean": 30, "light": 35, "medium": 25, "hard": 10},
    "valid": {"clean": 5, "light": 15, "medium": 40, "hard": 40},
    "test": {"light": 5, "medium": 25, "hard": 70},
}
PROFILE_WEIGHTS = {"ocr": 35, "asr": 25, "mixed": 40}

EMPTY_RATIO = {"train": 0.35, "valid": 0.60, "test": 0.60}

MAX_ATTEMPTS = 8


class SyntheticBuildError(ValueError):
    """El build no se puede completar con los parámetros dados."""


@dataclass(frozen=True)
class BuildConfig:
    out: Path
    count: int = 2000
    seed: int = 67
    shard_size: int = 250
    valid_fraction: float = 0.15
    test_fraction: float = 0.15
    templates_dir: Path | None = None
    resume: bool = False

    @property
    def train_fraction(self) -> float:
        return 1.0 - self.valid_fraction - self.test_fraction

    def validate(self) -> None:
        if self.count < 3:
            raise SyntheticBuildError("--count debe ser >= 3")
        if self.shard_size < 1:
            raise SyntheticBuildError("--shard-size debe ser >= 1")
        for name, value in (
            ("valid", self.valid_fraction),
            ("test", self.test_fraction),
        ):
            if not 0.0 < value < 1.0:
                raise SyntheticBuildError(f"fracción {name} fuera de (0, 1): {value}")
        if self.train_fraction <= 0:
            raise SyntheticBuildError("las fracciones valid+test deben sumar menos que 1")


@dataclass(frozen=True)
class _ShardPlan:
    shard_id: str
    split: str
    path: str
    start: int
    rows: int


def _weighted(rng: random.Random, weights: dict[str, int]) -> str:
    total = sum(weights.values())
    if total <= 0:
        raise SyntheticBuildError("pesos vacíos")
    threshold = rng.uniform(0, total)
    cumulative = 0.0
    for key, weight in weights.items():
        cumulative += weight
        if threshold <= cumulative:
            return key
    return next(reversed(weights))


def _split_counts(config: BuildConfig) -> dict[str, int]:
    valid = max(1, round(config.count * config.valid_fraction))
    test = max(1, round(config.count * config.test_fraction))
    train = config.count - valid - test
    if train < 1:
        raise SyntheticBuildError("el split train quedaría vacío")
    return {"train": train, "valid": valid, "test": test}


def partition_templates(
    templates: list[TemplateSpec], config: BuildConfig
) -> dict[str, list[TemplateSpec]]:
    """Reparte plantillas sin solapamiento: test usa plantillas no vistas."""
    ordered = sorted(templates, key=lambda item: item.template_id)
    if len(ordered) < 3:
        raise SyntheticBuildError("se necesitan al menos 3 plantillas")
    n_valid = max(1, round(len(ordered) * config.valid_fraction))
    n_test = max(1, round(len(ordered) * config.test_fraction))
    n_train = len(ordered) - n_valid - n_test
    if n_train < 1:
        raise SyntheticBuildError("el reparto de plantillas deja train vacío")
    return {
        "train": ordered[:n_train],
        "valid": ordered[n_train : n_train + n_valid],
        "test": ordered[n_train + n_valid :],
    }


def _shard_plan(config: BuildConfig, counts: dict[str, int]) -> list[_ShardPlan]:
    plan: list[_ShardPlan] = []
    for split in ("train", "valid", "test"):
        split_total = counts[split]
        shards = (split_total + config.shard_size - 1) // config.shard_size
        for index in range(shards):
            start = index * config.shard_size
            rows = min(config.shard_size, split_total - start)
            shard_id = f"{split}-{index:05d}"
            plan.append(
                _ShardPlan(
                    shard_id=shard_id,
                    split=split,
                    path=f"shards/{shard_id}.jsonl",
                    start=start,
                    rows=rows,
                )
            )
    return plan


def _pick_empty_fields(template: TemplateSpec, rng: random.Random, split: str) -> set[str]:
    optional = [field.field_id for field in template.fields if not field.required]
    if not optional or rng.random() >= EMPTY_RATIO[split]:
        return set()
    count = 1 if len(optional) == 1 else rng.randint(1, min(2, len(optional)))
    return set(rng.sample(optional, count))


def _label_slices(
    split: str,
    layout: str,
    level: str,
    profile: str,
    empties: set[str],
) -> list[str]:
    labels: list[str] = []
    if split in {"valid", "test"}:
        labels.append("unseen-template")
    if level == "hard":
        labels.append("hard-noise")
    elif level in {"light", "medium"}:
        labels.append(f"{level}-noise")
    if profile in {"ocr", "asr", "mixed"}:
        labels.append(f"{profile}-noise")
    if empties:
        labels.append("empty-fields")
    if layout == "table":
        labels.append("table-layout")
    elif layout == "narrative":
        labels.append("narrative-layout")
    if split == "test" and level == "hard" and empties:
        labels.append("test-stress")
    return labels


def _build_record(
    *,
    index: int,
    split: str,
    config: BuildConfig,
    templates: list[TemplateSpec],
    provider: ValueProvider,
) -> dict[str, Any]:
    for attempt in range(MAX_ATTEMPTS):
        rng = random.Random(f"{config.seed}|{split}|{index}|{attempt}")
        # Rotación determinista: garantiza cobertura de plantillas incluso en
        # builds pequeños y mantiene el reparto estable al reanudar.
        template = templates[index % len(templates)]
        values = provider.values_for(template, rng)
        layout = _weighted(rng, LAYOUT_WEIGHTS)
        empties = _pick_empty_fields(template, rng, split)
        document = render_document(template, values, layout=layout, rng=rng, empty_fields=empties)
        level = _weighted(rng, NOISE_WEIGHTS[split])
        profile = "none" if level == "clean" else _weighted(rng, PROFILE_WEIGHTS)
        noisy = apply_noise(document, level=level, profile=profile, rng=rng)

        missing_required = [
            field.field_id
            for field in template.fields
            if field.required and noisy.fields[field.field_id].status == "missing"
        ]
        if missing_required or not qa.looks_spanish(noisy.text):
            continue

        fields: dict[str, dict[str, Any]] = {}
        for field in template.fields:
            projection = noisy.fields[field.field_id]
            fields[field.field_id] = {
                "value": projection.value,
                "span": list(projection.span) if projection.span else None,
                "status": projection.status,
            }

        return {
            "id": f"{DATASET_NAME}-{split}-{index:06d}",
            "dataset": DATASET_NAME,
            "dataset_version": DATASET_VERSION,
            "split": split,
            "template_id": template.template_id,
            "template_version": template.version,
            "template": template_to_dict(template),
            "layout": layout,
            "noise_level": level,
            "noise_profile": profile,
            "language": template.language,
            "seed": f"{config.seed}|{split}|{index}|{attempt}",
            "text": noisy.text,
            "text_sha256": qa.text_sha256(noisy.text),
            "fields": fields,
            "empty_fields": sorted(empties),
            "pii_fields": sorted(field.field_id for field in template.fields if field.pii),
            "slices": _label_slices(split, layout, level, profile, empties),
        }
    raise SyntheticBuildError(
        f"no se pudo generar un registro con spans válidos para {split}:{index}"
    )


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        Path(tmp_name).replace(path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _fingerprint(config: BuildConfig, templates: list[TemplateSpec]) -> dict[str, Any]:
    canonical = "".join(
        json.dumps(template_to_dict(template), ensure_ascii=False, sort_keys=True)
        for template in sorted(templates, key=lambda item: item.template_id)
    )
    return {
        "dataset": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "count": config.count,
        "seed": config.seed,
        "shard_size": config.shard_size,
        "valid_fraction": config.valid_fraction,
        "test_fraction": config.test_fraction,
        "templates_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _check_resume(out: Path, fingerprint: dict[str, Any]) -> None:
    path = out / "build.json"
    if not path.is_file():
        return
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous != fingerprint:
        raise SyntheticBuildError(
            "los parámetros o las plantillas no coinciden con el build anterior; "
            "usa otra carpeta o repite sin --resume"
        )


def _shard_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    counters = {
        "splits": Counter(),
        "templates": Counter(),
        "layouts": Counter(),
        "noise": Counter(),
        "profiles": Counter(),
        "slices": Counter(),
    }
    lengths: list[int] = []
    for record in records:
        counters["splits"][record["split"]] += 1
        counters["templates"][record["template_id"]] += 1
        counters["layouts"][record["layout"]] += 1
        counters["noise"][record["noise_level"]] += 1
        counters["profiles"][record["noise_profile"]] += 1
        for label in record.get("slices", []):
            counters["slices"][label] += 1
        lengths.append(len(record["text"]))

    return {
        "documents": len(records),
        "characters": {
            "total": sum(lengths),
            "min": min(lengths, default=0),
            "median": int(median(lengths)) if lengths else 0,
            "max": max(lengths, default=0),
        },
        "by_split": dict(sorted(counters["splits"].items())),
        "by_template": dict(sorted(counters["templates"].items())),
        "by_layout": dict(sorted(counters["layouts"].items())),
        "by_noise": dict(sorted(counters["noise"].items())),
        "by_profile": dict(sorted(counters["profiles"].items())),
        "by_slice": dict(sorted(counters["slices"].items())),
    }


def _dataset_card(summary: dict[str, Any], qa_report: dict[str, Any]) -> str:
    splits = summary["by_split"]
    split_rows = "\n".join(f"| `{split}` | {count} |" for split, count in splits.items())
    template_rows = "\n".join(
        f"| `{name}` | {count} |" for name, count in summary["by_template"].items()
    )
    slice_rows = "\n".join(f"| `{name}` | {count} |" for name, count in summary["by_slice"].items())
    noise_json = json.dumps(summary["by_noise"], ensure_ascii=False)
    profiles_json = json.dumps(summary["by_profile"], ensure_ascii=False)
    spans_json = json.dumps(qa_report["spans"], ensure_ascii=False)
    duplicates_json = json.dumps(qa_report["duplicates"], ensure_ascii=False)
    language_json = json.dumps(qa_report["language"], ensure_ascii=False)
    qa_ok = qa_report["ok"]
    return f"""# {DATASET_NAME} v{DATASET_VERSION}

Corpus clínico sintético en español para entrenar y evaluar un extractor
*span-based* guiado por plantilla. **No contiene datos reales de pacientes.**

## Contrato

- Cada registro incluye el JSON completo de la plantilla (`template`), el texto
  (`text`) y, por cada campo, `value`, `span` y `status`.
- `status` es `exact` (el span coincide carácter a carácter con el valor),
  `uncertain` (el ruido tocó el valor), `missing` (el ruido lo borró) o `empty`
  (el campo opcional no estaba presente).
- Todo valor es un substring literal de `text`; nunca se generan valores nuevos.
- Semilla, plantilla, layout y ruido están registrados en cada registro.

## Split

| Split | Documentos |
|---|---|
{split_rows}

Las plantillas están repartidas sin solapamiento: `valid` y `test` usan
plantillas que no aparecen en `train` (`unseen-template`).

## Plantillas

| Plantilla | Documentos |
|---|---|
{template_rows}

## Slices

| Slice | Documentos |
|---|---|
{slice_rows}

## Ruido

Niveles: `clean`, `light`, `medium`, `hard`. Perfiles: `none`, `ocr`, `asr`,
`mixed`. El ruido se aplica sobre un mapa de origen por carácter, de modo que los
spans se reproyectan y clasifican; nunca se inventan valores.

Distribución de niveles: `{noise_json}`.
Perfiles: `{profiles_json}`.

## QA

- `ok`: `{qa_ok}`
- Spans: `{spans_json}`
- Duplicados: `{duplicates_json}`
- Idioma: `{language_json}`
- PII: todos los identificadores son sintéticos, con checksum módulo 11; los
  nombres, teléfonos y direcciones salen de vocabularios ficticios.

## Uso

```python
import json

with open("shards/train-00000.jsonl", encoding="utf-8") as handle:
    record = json.loads(handle.readline())

text = record["text"]
schema = record["template"]
for field_id, field in record["fields"].items():
    start, end = field["span"] if field["span"] else (None, None)
    assert start is None or text[start:end] == field["value"]
```

## Licencia

{DATASET_LICENSE} para el código y el corpus generado. Las plantillas y el
vocabulario son ficticios; no reproduzcas datos clínicos reales dentro de este
dataset.
"""


def build_dataset(config: BuildConfig, provider: ValueProvider | None = None) -> dict[str, Any]:
    """Genera el dataset completo y devuelve un resumen serializable."""
    config.validate()
    out = Path(config.out)
    out.mkdir(parents=True, exist_ok=True)
    templates = load_templates(config.templates_dir)
    fingerprint = _fingerprint(config, templates)
    if config.resume:
        _check_resume(out, fingerprint)
    _write_json(out / "build.json", fingerprint)

    partition = partition_templates(templates, config)
    counts = _split_counts(config)
    plan = _shard_plan(config, counts)
    provider = provider or DeterministicValueProvider()

    existing = {record["shard_id"]: record for record in read_manifest(out / "manifest.jsonl")}
    manifest: dict[str, dict[str, Any]] = {}
    generated = 0
    reused = 0
    records: list[dict[str, Any]] = []

    for shard in plan:
        target = out / shard.path
        previous = existing.get(shard.shard_id)
        can_reuse = (
            config.resume
            and previous is not None
            and previous.get("status") == "done"
            and previous.get("rows") == shard.rows
            and target.is_file()
            and previous.get("sha256") == sha256_file(target)
        )
        if can_reuse:
            reused += 1
            manifest[shard.shard_id] = previous
            records.extend(_shard_records(target))
            continue

        split_templates = partition[shard.split]
        shard_records = [
            _build_record(
                index=shard.start + offset,
                split=shard.split,
                config=config,
                templates=split_templates,
                provider=provider,
            )
            for offset in range(shard.rows)
        ]
        _atomic_write(
            target,
            "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                for record in shard_records
            ),
        )
        generated += 1
        manifest[shard.shard_id] = make_record(
            shard.shard_id,
            status="done",
            rows=len(shard_records),
            path=shard.path,
            sha256=sha256_file(target),
            split=shard.split,
        )
        records.extend(shard_records)
        write_manifest(out / "manifest.jsonl", manifest.values())

    write_manifest(
        out / "manifest.jsonl",
        sorted(manifest.values(), key=lambda item: item["shard_id"]),
    )

    audit = qa.audit_records(records, templates)
    summary = _stats(records)
    summary["templates_total"] = len(templates)
    summary["fields_total"] = total_fields(templates)
    summary["seed"] = config.seed
    summary["dataset_version"] = DATASET_VERSION

    _write_json(out / "qa.json", audit)
    _atomic_write(
        out / "templates.jsonl",
        "".join(
            json.dumps(template_to_dict(template), ensure_ascii=False, sort_keys=True) + "\n"
            for template in templates
        ),
    )
    _atomic_write(out / "dataset_card.md", _dataset_card(summary, audit))

    errors = verify(manifest.values(), out)
    if errors:
        raise SyntheticBuildError("; ".join(errors))

    checksum_targets = ["manifest.jsonl", "qa.json", "templates.jsonl", "dataset_card.md"]
    checksum_targets.extend(shard.path for shard in plan)
    lines = [f"{sha256_file(out / name)}  {name}" for name in checksum_targets]
    _atomic_write(out / "SHA256SUMS", "\n".join(lines) + "\n")

    result = {
        "dataset": DATASET_NAME,
        "version": DATASET_VERSION,
        "out": str(out),
        "seed": config.seed,
        "documents": len(records),
        "shards": len(plan),
        "generated_shards": generated,
        "reused_shards": reused,
        "splits": counts,
        "template_partition": {
            split: [template.template_id for template in group]
            for split, group in partition.items()
        },
        "qa_ok": audit["ok"],
        "qa_errors": audit["errors"],
        "stats": summary,
    }

    if not audit["ok"]:
        raise qa.SyntheticDataError("QA del dataset falló: " + "; ".join(audit["errors"][:5]))
    return result


__all__ = [
    "DATASET_LICENSE",
    "DATASET_NAME",
    "DATASET_VERSION",
    "BuildConfig",
    "SyntheticBuildError",
    "build_dataset",
    "partition_templates",
    "TemplateError",
]
