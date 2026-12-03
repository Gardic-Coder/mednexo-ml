"""Datos de entrenamiento para el extractor schema-aware (#60.1).

Convierte los registros de ``mednexo-data/synth-v0`` en ejemplos
``(texto, descripción de campo, span)`` sin exponer nunca ``field_id`` ni
``role`` al modelo.

Reglas del contrato:

- El texto de verdad es el texto **publicado** (con ruido incluido). Un valor
  ``uncertain`` sigue siendo un substring exacto, solo que el ruido lo alteró.
- Un campo ``empty`` es un negativo: el modelo debe aprender a dejarlo vacío.
- ``missing`` se descarta: no hay etiqueta fiable.
- La augmentación de descripciones solo se aplica en ``train`` y es
  determinista por semilla.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TYPE_WORDS = {
    "text": "texto",
    "integer": "número entero",
    "decimal": "número decimal",
    "date": "fecha",
    "datetime": "fecha y hora",
    "identifier": "identificador",
    "enum": "opción cerrada",
}

# Pares conservadores: no cambian el significado clínico del campo.
SYNONYM_PAIRS = (
    ("nombre completo", "nombre y apellidos"),
    ("paciente", "persona atendida"),
    ("médico", "profesional sanitario"),
    ("centro de salud", "establecimiento de salud"),
    ("medicamento", "fármaco"),
    ("número de", "n.º de"),
)

VARIANTS = 7


class FieldmapDataError(ValueError):
    """Registro o shard inválido."""


@dataclass(frozen=True)
class FieldPrompt:
    """Descripción serializada de un campo. Nunca contiene ``field_id``."""

    label: str
    description: str
    type: str
    enum: tuple[str, ...] = ()
    unit: str | None = None

    def to_text(self) -> str:
        return _render(self)

    def variants(self, count: int = VARIANTS) -> tuple[str, ...]:
        return _variant_texts(self, count)


@dataclass(frozen=True)
class FieldTask:
    """Una tarea de extracción dentro de un documento."""

    field_id: str
    prompt: FieldPrompt
    prompt_text: str
    start: int | None
    end: int | None
    value: str
    status: str
    weight: float

    @property
    def is_positive(self) -> bool:
        return self.start is not None and self.end is not None and bool(self.value)


@dataclass(frozen=True)
class Document:
    """Documento con su texto publicado y todas sus tareas."""

    id: str
    text: str
    split: str
    template_id: str
    template_name: str
    language: str
    layout: str
    noise_level: str
    noise_profile: str
    slices: tuple[str, ...]
    tasks: tuple[FieldTask, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def positives(self) -> tuple[FieldTask, ...]:
        return tuple(task for task in self.tasks if task.is_positive)

    @property
    def negatives(self) -> tuple[FieldTask, ...]:
        return tuple(task for task in self.tasks if not task.is_positive)


def _hash_int(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _type_word(field_type: str) -> str:
    return TYPE_WORDS.get(field_type, field_type)


def _render(prompt: FieldPrompt) -> str:
    type_word = _type_word(prompt.type)
    text = f"{prompt.label} — {prompt.description}. Tipo: {type_word}."
    if prompt.unit:
        text += f" Unidad: {prompt.unit}."
    if prompt.enum:
        text += f" Valores admitidos: {', '.join(prompt.enum)}."
    return text


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _synonyms(text: str) -> str:
    """Sustituye pares conservadores respetando mayúsculas iniciales."""
    out = text
    for old, new in SYNONYM_PAIRS:
        pattern = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)", re.IGNORECASE)

        def replace(match: re.Match[str], new: str = new) -> str:
            original = match.group(0)
            replacement = new
            if original[:1].isupper():
                replacement = _capitalize(replacement)
            return replacement

        out = pattern.sub(replace, out)
    return out


def _clean(description: str) -> str:
    return description.strip().rstrip(".").strip()


def _variant_texts(prompt: FieldPrompt, count: int) -> tuple[str, ...]:
    """Genera variantes deterministas sin alterar el significado del campo."""
    description = _clean(prompt.description)
    lower = description.lower()
    type_word = _type_word(prompt.type)
    synonyms = _synonyms(description)
    synonyms_lower = synonyms.lower()

    frames = [
        _render(prompt),
        f"{_capitalize(synonyms)}. Etiqueta: {prompt.label}. Tipo: {type_word}.",
        f"Campo «{prompt.label}»: {lower}. ({type_word})",
        f"{_capitalize(synonyms_lower)} ({type_word}).",
        f"{prompt.label}: {synonyms_lower}.",
        f"{_capitalize(synonyms_lower)} Se espera un valor de tipo {type_word}.",
        f"{_capitalize(synonyms)} — {prompt.label} ({type_word}).",
    ]
    if prompt.unit:
        frames.append(f"{_capitalize(synonyms_lower)}. Unidad: {prompt.unit}.")
    if prompt.enum:
        frames.append(f"{prompt.label}: {synonyms_lower}. Opciones: {', '.join(prompt.enum)}.")
    frames.append(f"Se busca {synonyms_lower}.")

    unique: list[str] = []
    for frame in frames:
        if frame not in unique:
            unique.append(frame)
    if count <= len(unique):
        return tuple(unique[:count])
    padded = list(unique)
    while len(padded) < count:
        padded.append(f"{unique[len(padded) % len(unique)]} Campo {len(padded) + 1}.")
    return tuple(padded)


def prompt_for(field_data: dict[str, Any]) -> FieldPrompt:
    enum = field_data.get("enum") or ()
    return FieldPrompt(
        label=field_data["label"],
        description=field_data["description"],
        type=field_data["type"],
        enum=tuple(enum),
        unit=field_data.get("unit"),
    )


def _as_span(raw: Any) -> tuple[int | None, int | None]:
    if raw is None:
        return None, None
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 2
        or not all(isinstance(item, int) for item in raw)
    ):
        raise FieldmapDataError(f"span inválido: {raw!r}")
    return int(raw[0]), int(raw[1])


def record_to_document(
    record: dict[str, Any],
    *,
    augment: bool = True,
    seed: int = 67,
    uncertain_weight: float = 0.5,
) -> Document:
    """Convierte un registro publicado en un documento de entrenamiento."""
    try:
        text = str(record["text"])
        template = record["template"]
        fields = record["fields"]
    except KeyError as exc:
        raise FieldmapDataError(f"registro sin campo obligatorio: {exc.args[0]}") from exc

    specs: dict[str, dict[str, Any]] = {
        item["field_id"]: item for section in template["sections"] for item in section["fields"]
    }

    tasks: list[FieldTask] = []
    for field_id, value_data in fields.items():
        if field_id not in specs:
            raise FieldmapDataError(f"campo desconocido '{field_id}' en {record.get('id')}")
        status = value_data.get("status", "exact")
        if status == "missing":
            continue

        prompt = prompt_for(specs[field_id])
        start, end = _as_span(value_data.get("span"))
        value = str(value_data.get("value") or "")

        if status == "empty":
            if value or start is not None:
                raise FieldmapDataError(f"'{field_id}' vacío pero con valor en {record.get('id')}")
            weight = 1.0
        else:
            if start is None or end is None:
                raise FieldmapDataError(f"'{field_id}' sin span en {record.get('id')}")
            if not 0 <= start <= end <= len(text):
                raise FieldmapDataError(f"'{field_id}' span fuera de rango en {record.get('id')}")
            if text[start:end] != value:
                raise FieldmapDataError(
                    f"'{field_id}' span no coincide con el texto en {record.get('id')}"
                )
            weight = 1.0 if status == "exact" else uncertain_weight

        prompt_text = prompt.to_text()
        if augment:
            options = prompt.variants()
            prompt_text = options[_hash_int(seed, record.get("id"), field_id) % len(options)]

        tasks.append(
            FieldTask(
                field_id=field_id,
                prompt=prompt,
                prompt_text=prompt_text,
                start=start,
                end=end,
                value=value,
                status=status,
                weight=weight,
            )
        )

    return Document(
        id=str(record["id"]),
        text=text,
        split=str(record.get("split", "")),
        template_id=str(template.get("template_id", "")),
        template_name=str(template.get("name", "")),
        language=str(record.get("language", "")),
        layout=str(record.get("layout", "")),
        noise_level=str(record.get("noise_level", "")),
        noise_profile=str(record.get("noise_profile", "")),
        slices=tuple(record.get("slices") or ()),
        tasks=tuple(tasks),
    )


def split_paths(shards_dir: str | Path, splits: Iterable[str] | None = None) -> list[Path]:
    """Devuelve los shards ordenados de los splits pedidos."""
    root = Path(shards_dir)
    if not root.is_dir():
        raise FieldmapDataError(f"no existe el directorio de shards: {root}")
    wanted = tuple(splits) if splits is not None else ("train", "valid", "test")
    paths: list[Path] = []
    for split in wanted:
        paths.extend(sorted(root.glob(f"{split}-*.jsonl")))
    if not paths:
        raise FieldmapDataError(f"no hay shards en {root} para {wanted}")
    return paths


def iter_records(paths: Iterable[str | Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        source = Path(path)
        if not source.exists():
            raise FieldmapDataError(f"no existe el shard: {source}")
        with source.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise FieldmapDataError(f"{source}:{number}: JSON inválido") from exc


def load_documents(
    shards_dir: str | Path,
    *,
    splits: Iterable[str] | None = None,
    augment: bool = True,
    seed: int = 67,
    uncertain_weight: float = 0.5,
    limit: int | None = None,
) -> list[Document]:
    """Carga documentos de un directorio de shards y valida la fuga de plantillas."""
    documents = [
        record_to_document(record, augment=augment, seed=seed, uncertain_weight=uncertain_weight)
        for record in iter_records(split_paths(shards_dir, splits))
    ]
    if limit is not None:
        documents = documents[:limit]
    assert_no_template_leakage(documents)
    return documents


def assert_no_template_leakage(documents: Iterable[Document]) -> None:
    """Falla si una plantilla aparece en más de un split."""
    ownership: dict[str, set[str]] = {}
    for document in documents:
        ownership.setdefault(document.template_id, set()).add(document.split)
    leaked = {template: splits for template, splits in ownership.items() if len(splits) > 1}
    if leaked:
        detail = ", ".join(f"{template}: {sorted(splits)}" for template, splits in leaked.items())
        raise FieldmapDataError(f"fuga de plantilla entre splits: {detail}")


def examples_from(documents: Iterable[Document]) -> list[dict[str, Any]]:
    """Aplana los documentos a ejemplos JSONL (positivos y negativos)."""
    rows: list[dict[str, Any]] = []
    for document in sorted(documents, key=lambda item: item.id):
        for task in document.tasks:
            rows.append(
                {
                    "id": f"{document.id}#{task.field_id}",
                    "doc_id": document.id,
                    "split": document.split,
                    "template": document.template_id,
                    "language": document.language,
                    "layout": document.layout,
                    "noise_level": document.noise_level,
                    "noise_profile": document.noise_profile,
                    "slices": list(document.slices),
                    "text": document.text,
                    "field_id": task.field_id,
                    "label": task.prompt.label,
                    "prompt": task.prompt_text,
                    "type": task.prompt.type,
                    "unit": task.prompt.unit,
                    "enum": list(task.prompt.enum),
                    "value": task.value,
                    "start": task.start,
                    "end": task.end,
                    "status": task.status,
                    "weight": task.weight,
                }
            )
    return rows


def dataset_stats(documents: Iterable[Document]) -> dict[str, Any]:
    """Resumen reproducible del dataset de entrenamiento."""
    documents = list(documents)
    by_split: Counter[str] = Counter()
    by_template: Counter[str] = Counter()
    by_type: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    prompts: set[str] = set()
    base_prompts: set[str] = set()
    positives = negatives = 0

    for document in documents:
        by_split[document.split] += 1
        by_template[document.template_id] += 1
        for task in document.tasks:
            by_type[task.prompt.type] += 1
            by_status[task.status] += 1
            prompts.add(task.prompt_text)
            base_prompts.add(task.prompt.to_text())
            if task.is_positive:
                positives += 1
            else:
                negatives += 1

    return {
        "documents": len(documents),
        "examples": positives + negatives,
        "positives": positives,
        "negatives": negatives,
        "by_split": dict(sorted(by_split.items())),
        "by_template": dict(sorted(by_template.items())),
        "by_type": dict(sorted(by_type.items())),
        "by_status": dict(sorted(by_status.items())),
        "unique_prompts": len(prompts),
        "unique_base_prompts": len(base_prompts),
        "empty_ratio": round(negatives / (positives + negatives), 4)
        if positives + negatives
        else 0.0,
    }


def write_examples(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Escribe los ejemplos en JSONL ordenado y estable."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda item: item["id"]):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return target
