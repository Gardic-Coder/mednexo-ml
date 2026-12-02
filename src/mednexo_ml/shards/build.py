from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mednexo_ml.shards.manifest import make_record, sha256_file, write_manifest


def build_from_corpus(
    corpus_dir: str | Path,
    out_dir: str | Path,
    *,
    shard_size: int = 100,
    prefix: str = "shard",
    task: str = "generic",
) -> list[dict[str, Any]]:
    """Agrupa los ``*.json`` de un corpus en shards JSONL y crea el manifiesto.

    Cada shard se escribe una sola vez; el manifiesto queda en estado
    ``pending`` para que el entrenamiento lo reclame.
    """
    if shard_size <= 0:
        raise ValueError("shard_size debe ser > 0")
    cases = sorted(Path(corpus_dir).glob("*.json"))
    if not cases:
        raise ValueError(f"no hay casos .json en {corpus_dir}")

    out = Path(out_dir)
    shards_dir = out / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for start in range(0, len(cases), shard_size):
        chunk = cases[start : start + shard_size]
        shard_id = f"{prefix}-{start // shard_size:03d}"
        shard_path = shards_dir / f"{shard_id}.jsonl"
        with shard_path.open("w", encoding="utf-8") as fh:
            for case_path in chunk:
                case = json.loads(case_path.read_text(encoding="utf-8"))
                fh.write(json.dumps(case, ensure_ascii=False))
                fh.write("\n")
        records.append(
            make_record(
                shard_id,
                status="pending",
                rows=len(chunk),
                path=shard_path.relative_to(out).as_posix(),
                sha256=sha256_file(shard_path),
                task=task,
            )
        )

    write_manifest(out / "manifest.jsonl", records)
    return records
