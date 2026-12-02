from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mednexo_ml.catalog import CatalogError, load_schema, validate_catalog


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
                "sha256": "a" * 64,
                "bytes": 1024,
            }
        ],
    }


def _catalog() -> dict:
    return {
        "schema": 1,
        "models": {
            "ocr": _model("ocr"),
            "asr": _model("asr"),
            "fieldmap": _model("fieldmap"),
        },
    }


def test_schema_loads() -> None:
    schema = load_schema()
    assert schema["title"] == "MedNexo model catalog"
    assert set(schema["properties"]["models"]["required"]) == {"ocr", "asr", "fieldmap"}


def test_valid_catalog_passes() -> None:
    validate_catalog(_catalog())


def test_revision_cannot_be_main() -> None:
    catalog = _catalog()
    catalog["models"]["ocr"]["revision"] = "main"
    # El esquema exige longitud >= 7; "main" falla por longitud, no por nombre.
    with pytest.raises(CatalogError):
        validate_catalog(catalog)


def test_sha256_must_be_hex() -> None:
    catalog = _catalog()
    catalog["models"]["asr"]["files"][0]["sha256"] = "no-es-un-hash"
    with pytest.raises(CatalogError):
        validate_catalog(catalog)


def test_missing_task_fails() -> None:
    catalog = _catalog()
    del catalog["models"]["fieldmap"]
    with pytest.raises(CatalogError):
        validate_catalog(catalog)


def test_unknown_status_fails() -> None:
    catalog = copy.deepcopy(_catalog())
    catalog["models"]["ocr"]["status"] = "beta"
    with pytest.raises(CatalogError):
        validate_catalog(catalog)


def test_schema_is_valid_json(repo_root: Path) -> None:
    schema_path = repo_root / "src" / "mednexo_ml" / "catalog" / "schema.json"
    json.loads(schema_path.read_text(encoding="utf-8"))
