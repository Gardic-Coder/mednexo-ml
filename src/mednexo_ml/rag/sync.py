"""Sincronización de `rag_artifacts/` hacia un repositorio privado en Hugging Face Hub."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mednexo_ml.hub import HubClient, HubError


def collect_artifact_files(
    artifacts_dir: Path,
    *,
    include_repaired_pdfs: bool = False,
) -> list[Path]:
    """Recolecta los archivos de `rag_artifacts/` a subir a HF privado en orden determinista."""
    if not artifacts_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de artefactos: {artifacts_dir}")

    files: list[Path] = []
    for path in sorted(artifacts_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.endswith(".tmp"):
            continue
        rel_parts = path.relative_to(artifacts_dir).parts
        if not include_repaired_pdfs and "pdfs_repaired" in rel_parts:
            continue
        files.append(path)
    return files


def sync_artifacts_to_hf(
    artifacts_dir: Path,
    *,
    repo_id: str | None = None,
    version_prefix: str = "v0.1.0",
    include_repaired_pdfs: bool = False,
    dry_run: bool = False,
    hub: HubClient | None = None,
) -> dict[str, Any]:
    """Sube los artefactos del pipeline RAG a un dataset privado en Hugging Face."""
    target_repo = repo_id or os.environ.get("HF_RAG_REPO")
    if not target_repo:
        raise HubError("Debes indicar --repo o definir HF_RAG_REPO en el entorno.")

    files = collect_artifact_files(artifacts_dir, include_repaired_pdfs=include_repaired_pdfs)
    total_bytes = sum(p.stat().st_size for p in files)
    planned = [
        {
            "local_path": str(p),
            "path_in_repo": f"{version_prefix}/{p.relative_to(artifacts_dir).as_posix()}",
            "size_bytes": p.stat().st_size,
        }
        for p in files
    ]

    if dry_run:
        return {
            "repo_id": target_repo,
            "version_prefix": version_prefix,
            "dry_run": True,
            "files_count": len(planned),
            "total_bytes": total_bytes,
            "files": planned,
        }

    client = hub or HubClient()
    client.ensure_repo(target_repo, repo_type="dataset", private=True)
    for item in planned:
        client.upload(
            target_repo,
            item["local_path"],
            path_in_repo=item["path_in_repo"],
            repo_type="dataset",
            commit_message=f"rag({version_prefix}): upload {item['path_in_repo']}",
        )

    return {
        "repo_id": target_repo,
        "version_prefix": version_prefix,
        "dry_run": False,
        "files_count": len(planned),
        "total_bytes": total_bytes,
        "files": planned,
    }
