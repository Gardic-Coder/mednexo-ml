from __future__ import annotations

from pathlib import Path

import pytest

from mednexo_ml.shards.build import build_from_corpus
from mednexo_ml.shards.manifest import read_manifest, summarize, verify


def _write_corpus(root: Path, count: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (root / f"case-{index:03d}.json").write_text(
            f'{{"id": {index}, "text": "muestra {index}"}}\n',
            encoding="utf-8",
        )


def test_build_creates_shards_and_manifest(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    _write_corpus(corpus, 5)

    records = build_from_corpus(corpus, tmp_path / "out", shard_size=2, task="ocr")

    assert len(records) == 3
    assert [record["shard_id"] for record in records] == ["shard-000", "shard-001", "shard-002"]
    assert [record["rows"] for record in records] == [2, 2, 1]
    assert all(record["status"] == "pending" for record in records)
    assert all(record["sha256"] for record in records)

    loaded = read_manifest(tmp_path / "out" / "manifest.jsonl")
    assert summarize(loaded)["pending"] == 3
    assert verify(loaded, tmp_path / "out") == []


def test_build_is_stable_with_same_input(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    _write_corpus(corpus, 2)

    first = build_from_corpus(corpus, tmp_path / "a", shard_size=10)
    second = build_from_corpus(corpus, tmp_path / "b", shard_size=10)

    assert [record["sha256"] for record in first] == [record["sha256"] for record in second]


def test_build_requires_cases(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_from_corpus(tmp_path / "vacio", tmp_path / "out")


def test_build_rejects_bad_shard_size(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    _write_corpus(corpus, 1)
    with pytest.raises(ValueError):
        build_from_corpus(corpus, tmp_path / "out", shard_size=0)
