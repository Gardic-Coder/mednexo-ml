from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from mednexo_ml.shards.manifest import sha256_file


class HubError(RuntimeError):
    """Error de integración con Hugging Face."""


class HubClient:
    """Envoltorio mínimo sobre ``huggingface_hub``.

    ``api`` y ``downloader`` son inyectables para poder testear sin red.
    El token se lee de ``HF_TOKEN`` si no se pasa explícitamente.
    """

    def __init__(
        self, token: str | None = None, api: Any | None = None, downloader: Any | None = None
    ):
        self.token = token or os.environ.get("HF_TOKEN")
        self._api = api if api is not None else self._default_api()
        self._downloader = downloader if downloader is not None else self._default_downloader

    def _default_api(self) -> Any:
        from huggingface_hub import HfApi

        return HfApi(token=self.token)

    def _default_downloader(self, **kwargs: Any) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(**kwargs, token=self.token)

    def whoami(self) -> dict[str, Any]:
        try:
            return self._api.whoami()
        except Exception as exc:  # pragma: no cover - depende del servicio
            raise HubError(f"no se pudo autenticar con Hugging Face: {exc}") from exc

    def ensure_repo(self, repo_id: str, repo_type: str = "dataset", private: bool = True) -> Any:
        try:
            return self._api.create_repo(
                repo_id=repo_id,
                repo_type=repo_type,
                private=private,
                exist_ok=True,
            )
        except Exception as exc:
            raise HubError(f"no se pudo crear/verificar {repo_id}: {exc}") from exc

    def upload(
        self,
        repo_id: str,
        local_path: str | Path,
        path_in_repo: str | None = None,
        repo_type: str = "dataset",
        commit_message: str | None = None,
    ) -> Any:
        local = Path(local_path)
        if not local.is_file():
            raise HubError(f"no existe el archivo local: {local}")
        target = path_in_repo or local.name
        try:
            return self._api.upload_file(
                path_or_fileobj=str(local),
                path_in_repo=target,
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message=commit_message or f"upload {target}",
            )
        except Exception as exc:
            raise HubError(f"no se pudo subir {local} a {repo_id}: {exc}") from exc

    def download(
        self,
        repo_id: str,
        filename: str,
        revision: str = "main",
        repo_type: str = "dataset",
        local_dir: str | Path | None = None,
    ) -> str:
        try:
            return self._downloader(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                repo_type=repo_type,
                local_dir=str(local_dir) if local_dir is not None else None,
            )
        except Exception as exc:
            raise HubError(f"no se pudo descargar {filename} de {repo_id}: {exc}") from exc

    @staticmethod
    def sha256(path: str | Path) -> str:
        return sha256_file(path)

    def verify(self, path: str | Path, expected: str | None) -> str:
        actual = self.sha256(path)
        if expected and actual != expected:
            raise HubError(f"sha256 no coincide para {path}: {actual} != {expected}")
        return actual

    @staticmethod
    def digest_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
