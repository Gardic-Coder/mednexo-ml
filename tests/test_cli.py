from __future__ import annotations

import json
from pathlib import Path

import pytest

from mednexo_ml import __version__
from mednexo_ml.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["version"]) == 0
    assert f"mednexo-ml {__version__}" in capsys.readouterr().out


def test_smoke_runs_end_to_end(repo_root: Path, tmp_path: Path) -> None:
    config = repo_root / "configs" / "rag.yaml"
    assert main(["smoke", "--config", str(config), "--out", str(tmp_path)]) == 0
    run_file = tmp_path / "run.json"
    assert run_file.is_file()

    run = json.loads(run_file.read_text(encoding="utf-8"))
    assert run["schema"] == 1
    assert run["config"]["task"] == "rag"
    assert run["metrics"]["status"] == "ok"


def test_provenance_cli(repo_root: Path, tmp_path: Path) -> None:
    config = repo_root / "configs" / "rag.yaml"
    out = tmp_path / "runs" / "run.json"
    code = main(
        [
            "provenance",
            "--config",
            str(config),
            "--out",
            str(out),
            "--metrics",
            '{"recall_at_5": 0.85}',
        ]
    )
    assert code == 0
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["metrics"] == {"recall_at_5": 0.85}
