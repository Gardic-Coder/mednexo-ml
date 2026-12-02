from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VALID_STATUSES = frozenset({"pending", "running", "done", "failed"})
_REQUIRED = ("shard_id", "status", "rows", "created_at")


class ManifestError(ValueError):
    """Manifiesto inválido."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_record(
    shard_id: str,
    *,
    status: str = "pending",
    rows: int = 0,
    path: str | None = None,
    sha256: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "shard_id": shard_id,
        "status": status,
        "rows": int(rows),
        "created_at": utc_now(),
        "path": path,
        "sha256": sha256,
    }
    record.update(extra)
    validate_record(record)
    return record


def validate_record(record: dict[str, Any]) -> None:
    if not isinstance(record, dict):
        raise ManifestError("cada registro debe ser un objeto")
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        raise ManifestError(f"faltan campos: {', '.join(missing)}")
    if not isinstance(record["shard_id"], str) or not record["shard_id"]:
        raise ManifestError("shard_id debe ser un string no vacío")
    if record["status"] not in VALID_STATUSES:
        raise ManifestError(f"estado inválido: {record['status']!r}")
    if not isinstance(record["rows"], int) or record["rows"] < 0:
        raise ManifestError("rows debe ser un entero >= 0")


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Lee un manifiesto JSONL. Un fichero inexistente equivale a manifiesto vacío."""
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"{p}:{lineno}: JSON inválido: {exc}") from exc
        validate_record(record)
        records.append(record)
    return records


def write_manifest(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    """Escribe el manifiesto de forma atómica (tmp + replace)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(records)
    for record in materialized:
        validate_record(record)

    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for record in materialized:
                fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        Path(tmp_name).replace(p)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return p


def upsert(records: Iterable[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]]:
    """Inserta o reemplaza un shard y devuelve la lista ordenada por id."""
    validate_record(record)
    result = [item for item in records if item["shard_id"] != record["shard_id"]]
    result.append(record)
    result.sort(key=lambda item: item["shard_id"])
    return result


def pending(records: Iterable[dict[str, Any]]) -> list[str]:
    """Shards que todavía hay que procesar. Base de la reanudación."""
    return sorted(
        record["shard_id"] for record in records if record["status"] in {"pending", "running"}
    )


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = dict.fromkeys(sorted(VALID_STATUSES), 0)
    for record in records:
        summary[record["status"]] += 1
    summary["total"] = sum(summary[status] for status in VALID_STATUSES)
    return summary


def verify(records: Iterable[dict[str, Any]], root: str | Path) -> list[str]:
    """Comprueba que los shards done existen y su sha256 coincide."""
    errors: list[str] = []
    root = Path(root)
    for record in records:
        if record["status"] != "done":
            continue
        path = record.get("path")
        expected = record.get("sha256")
        if not path or not expected:
            errors.append(f"{record['shard_id']}: done sin path/sha256")
            continue
        target = root / path
        if not target.is_file():
            errors.append(f"{record['shard_id']}: falta {target}")
            continue
        if sha256_file(target) != expected:
            errors.append(f"{record['shard_id']}: sha256 no coincide")
    return errors
