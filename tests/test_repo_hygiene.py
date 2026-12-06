from __future__ import annotations

import subprocess
from pathlib import Path

FORBIDDEN = (
    ".pdf",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".parquet",
    ".tar.gz",
    ".zst",
    ".onnx",
    ".onnx.data",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".ckpt",
    ".pkl",
    ".npz",
    ".wav",
    ".mp3",
    ".m4a",
    ".ogg",
    ".flac",
    ".png",
    ".jpg",
    ".jpeg",
)


def _tracked_files(repo_root: Path) -> list[str]:
    output = subprocess.check_output(["git", "ls-files"], cwd=repo_root, text=True)
    return [line for line in output.splitlines() if line]


def test_no_artifacts_committed(repo_root: Path) -> None:
    offenders = [name for name in _tracked_files(repo_root) if name.lower().endswith(FORBIDDEN)]
    assert not offenders, f"artefactos prohibidos versionados en git: {offenders}"


def test_no_env_file_committed(repo_root: Path) -> None:
    tracked = set(_tracked_files(repo_root))
    assert ".env" not in tracked, "no se commitea .env"


def test_material_rag_pdfs_ignored(repo_root: Path) -> None:
    for sample in ("MaterialRAG/PDF/sample.pdf", "rag_artifacts/02_chunks/chunks_all.jsonl"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", sample],
            cwd=repo_root,
            check=False,
        )
        assert result.returncode == 0, f"{sample} debe estar ignorado en .gitignore"
