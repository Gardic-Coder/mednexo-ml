from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from mednexo_ml.rag.curate import (
    CurationError,
    OpenRouterClient,
    compare_models_pilot,
    curate_corpus,
    estimate_curation_cost,
    validate_curated_item,
)


def _seed_chunks(artifacts_dir: Path) -> None:
    chunks_dir = artifacts_dir / "02_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "chunk_id": "aaa1111122223333",
            "doc_id": "guia_hta",
            "source_file": "guia_hta.pdf",
            "source_sha256": "abc",
            "target": "movil+servidor",
            "page_start": 10,
            "page_end": 10,
            "section": "Hipertensión > Tratamiento",
            "chunk_index": 0,
            "token_count": 300,
            "has_table": False,
            "text": "Los IECA y ARA-II son fármacos de primera línea en hipertensión arterial.",
            "metadata": {"specialty": None, "pathology": None, "content_type": None},
        },
        {
            "chunk_id": "bbb4444455556666",
            "doc_id": "guia_hta",
            "source_file": "guia_hta.pdf",
            "source_sha256": "abc",
            "target": "movil+servidor",
            "page_start": 11,
            "page_end": 11,
            "section": "Portada",
            "chunk_index": 1,
            "token_count": 50,
            "has_table": False,
            "text": "Editorial Médica 2022. Todos los derechos reservados.",
            "metadata": {"specialty": None, "pathology": None, "content_type": None},
        },
    ]
    for name in ("chunks_all.jsonl", "chunks_movil_servidor.jsonl"):
        (chunks_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )


def _fake_item(chunk_id: str, quality: str = "keep") -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "quality": quality,
        "drop_reason": "ruido editorial" if quality == "drop" else None,
        "specialty": "cardiologia" if quality != "drop" else "general",
        "pathology": ["hipertension arterial"] if quality != "drop" else [],
        "content_type": "tratamiento" if quality != "drop" else "referencia",
        "entities": ["IECA", "ARA-II"] if quality != "drop" else [],
        "summary": "Manejo farmacológico de primera línea en hipertensión.",
        "clean_text": None,
    }


class _FakeOpenRouterClient(OpenRouterClient):
    def __init__(self) -> None:
        super().__init__(api_key="test-key")
        self.async_calls = 0
        self.submitted_batches: list[dict[str, Any]] = []

    async def complete_async(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        max_retries: int = 3,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        self.async_calls += 1
        user_chunks = json.loads(messages[1]["content"])
        items = [
            _fake_item(
                c["chunk_id"],
                quality="drop" if "Editorial" in c["text"] else "keep",
            )
            for c in user_chunks
        ]
        return {
            "content": json.dumps({"items": items}, ensure_ascii=False),
            "prompt_tokens": 400,
            "completion_tokens": 180,
            "cost_usd": 0.0002,
            "elapsed_seconds": 0.12,
        }

    def submit_batch(self, *, model: str, requests_payload: list[dict[str, Any]]) -> dict[str, Any]:
        self.submitted_batches.append({"model": model, "requests": requests_payload})
        return {"id": "batch-001", "status": "validating"}

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        req = self.submitted_batches[0]["requests"][0]
        user_chunks = json.loads(req["body"]["messages"][1]["content"])
        items = [
            _fake_item(c["chunk_id"], quality="drop" if "Editorial" in c["text"] else "keep")
            for c in user_chunks
        ]
        return {
            "id": batch_id,
            "status": "completed",
            "results": [
                {
                    "custom_id": req["custom_id"],
                    "response": {
                        "body": {
                            "choices": [{"message": {"content": json.dumps({"items": items})}}],
                            "usage": {
                                "prompt_tokens": 400,
                                "completion_tokens": 180,
                                "cost": 0.00015,
                            },
                        }
                    },
                }
            ],
        }


def test_schema_validation() -> None:
    validate_curated_item(_fake_item("aaa1111122223333"))
    bad = _fake_item("aaa1111122223333")
    bad["quality"] = "invalid"
    with pytest.raises(jsonschema.ValidationError):
        validate_curated_item(bad)


def test_dry_run_and_max_cost_guardrail(tmp_path: Path) -> None:
    _seed_chunks(tmp_path)
    dry = curate_corpus(
        tmp_path,
        model="deepseek/deepseek-v4.1-flash-1017",
        target="movil+servidor",
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["pending_chunks"] == 2
    assert dry["estimate"]["estimated_cost_usd"] >= 0

    with pytest.raises(CurationError):
        curate_corpus(
            tmp_path,
            model="deepseek/deepseek-v4.1-flash-1017",
            target="movil+servidor",
            max_cost_usd=0.0,
            client=_FakeOpenRouterClient(),
        )


def test_async_curation_and_resume(tmp_path: Path) -> None:
    _seed_chunks(tmp_path)
    client = _FakeOpenRouterClient()
    report = curate_corpus(
        tmp_path,
        model="deepseek/deepseek-v4.1-flash-1017",
        mode="async",
        target="movil+servidor",
        client=client,
    )
    assert report["totals"]["curated_kept"] == 1
    assert report["totals"]["dropped"] == 1
    assert report["totals"]["failed"] == 0
    assert (tmp_path / "03_curated" / "SHA256SUMS").is_file()
    assert client.async_calls == 1

    # Re-ejecutar con resume=True no debe hacer llamadas nuevas.
    report2 = curate_corpus(
        tmp_path,
        model="deepseek/deepseek-v4.1-flash-1017",
        mode="async",
        target="movil+servidor",
        resume=True,
        client=client,
    )
    assert client.async_calls == 1
    assert report2["totals"]["curated_kept"] == 1


def test_batch_submit_and_collect_cycle(tmp_path: Path) -> None:
    _seed_chunks(tmp_path)
    client = _FakeOpenRouterClient()

    sub = curate_corpus(
        tmp_path,
        model="anthropic/claude-haiku-5.5:batch",
        mode="batch",
        action="submit",
        target="movil+servidor",
        client=client,
    )
    assert sub["jobs_submitted"] == 1
    assert (tmp_path / "03_curated" / "batch_jobs.json").is_file()

    col = curate_corpus(
        tmp_path,
        model="anthropic/claude-haiku-5.5:batch",
        mode="batch",
        action="collect",
        target="movil+servidor",
        client=client,
    )
    assert col["totals"]["curated_kept"] == 1
    assert col["totals"]["dropped"] == 1


def test_compare_models_pilot(tmp_path: Path) -> None:
    _seed_chunks(tmp_path)
    client = _FakeOpenRouterClient()
    res = compare_models_pilot(
        tmp_path,
        ["deepseek/deepseek-v4.1-flash-1017", "anthropic/claude-haiku-5.5"],
        target="movil+servidor",
        limit=2,
        client=client,
    )
    assert len(res["models"]) == 2
    assert all(m["valid_rate_pct"] == 100.0 for m in res["models"])
    assert (tmp_path / "03_curated" / "pilot_ab" / "comparison_report.json").is_file()


def test_estimate_cost_math() -> None:
    est = estimate_curation_cost(
        [{"token_count": 400}] * 100,
        model="deepseek/deepseek-v4.1-flash-1017",
        chunks_per_request=5,
    )
    assert est["requests"] == 20
    assert est["estimated_cost_usd"] > 0
