from __future__ import annotations

import json
from pathlib import Path

import pytest

from mednexo_ml.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["version"]) == 0
    assert "mednexo-ml 0.1.0" in capsys.readouterr().out


def test_corpus_generate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["corpus", "generate", "--out", str(tmp_path), "--count", "2", "--seed", "3"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["generated"] == 2
    assert (tmp_path / "lab-000.png").is_file()


def test_catalog_validate_ok(tmp_path: Path) -> None:
    catalog = {
        "schema": 1,
        "models": {
            "ocr": _model("ocr"),
            "asr": _model("asr"),
            "fieldmap": _model("fieldmap"),
        },
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    assert main(["catalog", "validate", "--file", str(path)]) == 0


def test_smoke_runs_end_to_end(tmp_path: Path) -> None:
    assert main(["smoke", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "shards" / "manifest.jsonl").is_file()
    assert (tmp_path / "models" / "smoke.onnx").is_file()
    assert (tmp_path / "run.json").is_file()

    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["schema"] == 1
    assert run["metrics"]["mode"] == "dummy"
    assert run["metrics"]["cer_identity"] == 0.0


def _model(name: str) -> dict:
    return {
        "id": f"mednexo-{name}",
        "version": "0.1.0",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "engine": "onnxruntime",
        "license": "Apache-2.0",
        "min_app": "0.2.0",
        "status": "experimental",
        "files": [
            {
                "name": "model.onnx",
                "url": f"/v1/models/{name}/0.1.0/model.onnx",
                "sha256": "b" * 64,
                "bytes": 10,
            }
        ],
    }
