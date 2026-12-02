from __future__ import annotations

from pathlib import Path

from mednexo_ml.config import config_hash
from mednexo_ml.provenance import build_run, write_run


def test_config_hash_is_order_independent() -> None:
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_build_run_has_provenance_fields() -> None:
    run = build_run({"task": "smoke", "seed": 7}, metrics={"cer": 0.1})
    assert run["schema"] == 1
    assert run["config_hash"] == config_hash({"task": "smoke", "seed": 7})
    assert run["metrics"] == {"cer": 0.1}
    assert "packages" in run
    assert "python" in run


def test_write_run(tmp_path: Path) -> None:
    path = write_run(tmp_path / "run.json", build_run({"task": "smoke"}))
    assert path.is_file()
    assert '"schema": 1' in path.read_text(encoding="utf-8")
