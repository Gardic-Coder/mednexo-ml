from __future__ import annotations

from pathlib import Path

import pytest

from mednexo_ml.shards.manifest import (
    ManifestError,
    make_record,
    pending,
    read_manifest,
    sha256_file,
    summarize,
    upsert,
    verify,
    write_manifest,
)


def test_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    records = [
        make_record("shard-000", rows=4, path="shards/shard-000.jsonl"),
        make_record("shard-001", rows=4, path="shards/shard-001.jsonl"),
    ]
    write_manifest(path, records)

    loaded = read_manifest(path)
    assert [record["shard_id"] for record in loaded] == ["shard-000", "shard-001"]
    assert loaded[0]["rows"] == 4


def test_missing_manifest_is_empty(tmp_path: Path) -> None:
    assert read_manifest(tmp_path / "nope.jsonl") == []


def test_upsert_and_pending(tmp_path: Path) -> None:
    records = [make_record("b", rows=1), make_record("a", rows=2)]
    records = upsert(records, make_record("a", status="done", rows=2))
    assert [record["shard_id"] for record in records] == ["a", "b"]
    assert pending(records) == ["b"]


def test_summarize() -> None:
    records = [
        make_record("a", status="done", rows=1),
        make_record("b", status="failed", rows=1),
        make_record("c", status="pending", rows=1),
    ]
    summary = summarize(records)
    assert summary["done"] == 1
    assert summary["failed"] == 1
    assert summary["pending"] == 1
    assert summary["total"] == 3


def test_verify_detects_missing_and_hash_mismatch(tmp_path: Path) -> None:
    shard = tmp_path / "shard.jsonl"
    shard.write_text('{"id": 1}\n', encoding="utf-8")
    good = make_record("good", status="done", rows=1, path="shard.jsonl", sha256=sha256_file(shard))
    missing = make_record("missing", status="done", rows=1, path="nope.jsonl", sha256="0" * 64)
    mismatch = make_record("mismatch", status="done", rows=1, path="shard.jsonl", sha256="1" * 64)

    errors = verify([good, missing, mismatch], tmp_path)
    assert any("falta" in error for error in errors)
    assert any("sha256" in error for error in errors)
    assert not verify([good], tmp_path)


def test_invalid_status() -> None:
    with pytest.raises(ManifestError):
        make_record("a", status="inventado", rows=1)


def test_atomic_write_does_not_leave_temp_files(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    write_manifest(path, [make_record("a", rows=1)])
    assert [item.name for item in tmp_path.iterdir()] == ["manifest.jsonl"]
