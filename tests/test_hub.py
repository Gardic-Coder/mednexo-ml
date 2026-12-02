from __future__ import annotations

from pathlib import Path

import pytest

from mednexo_ml.hub import HubClient, HubError


class FakeApi:
    def __init__(self) -> None:
        self.created: list[tuple[str, str, bool]] = []
        self.uploaded: list[tuple[str, str, str]] = []

    def create_repo(self, repo_id: str, repo_type: str, private: bool, exist_ok: bool) -> dict:
        self.created.append((repo_id, repo_type, private))
        return {"repo_id": repo_id}

    def upload_file(
        self,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str,
        commit_message: str,
    ) -> dict:
        self.uploaded.append((repo_id, path_in_repo, commit_message))
        return {"ok": True}


def test_upload_and_create(tmp_path: Path) -> None:
    local = tmp_path / "shard.jsonl"
    local.write_text("hola\n", encoding="utf-8")
    api = FakeApi()
    hub = HubClient(token="x", api=api)

    hub.ensure_repo("Gardic/smoke", repo_type="dataset", private=True)
    hub.upload("Gardic/smoke", local, "shards/shard.jsonl")

    assert api.created == [("Gardic/smoke", "dataset", True)]
    assert api.uploaded[0][0:2] == ("Gardic/smoke", "shards/shard.jsonl")


def test_upload_missing_file(tmp_path: Path) -> None:
    hub = HubClient(token="x", api=FakeApi())
    with pytest.raises(HubError):
        hub.upload("Gardic/smoke", tmp_path / "nope.jsonl")


def test_download_uses_injected_downloader(tmp_path: Path) -> None:
    calls: list[dict] = []

    def downloader(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path / "model.onnx")

    hub = HubClient(token="x", api=FakeApi(), downloader=downloader)
    result = hub.download("Gardic/models", "model.onnx", revision="abc1234")

    assert result.endswith("model.onnx")
    assert calls[0]["revision"] == "abc1234"


def test_verify(tmp_path: Path) -> None:
    local = tmp_path / "file.bin"
    local.write_bytes(b"contenido")
    hub = HubClient(token="x", api=FakeApi())

    digest = hub.sha256(local)
    assert hub.verify(local, digest) == digest
    with pytest.raises(HubError):
        hub.verify(local, "0" * 64)
