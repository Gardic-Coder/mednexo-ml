from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mednexo_ml import __version__
from mednexo_ml.config import ConfigError, load_config
from mednexo_ml.hub import HubClient, HubError
from mednexo_ml.provenance import build_run, write_run


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"mednexo-ml {__version__}")
    return 0


def _cmd_hub_whoami(_args: argparse.Namespace) -> int:
    hub = HubClient()
    info = hub.whoami()
    print(json.dumps({"name": info.get("name"), "type": info.get("type")}, ensure_ascii=False))
    return 0


def _cmd_hub_upload(args: argparse.Namespace) -> int:
    hub = HubClient()
    if args.create_repo:
        hub.ensure_repo(args.repo, repo_type=args.repo_type, private=args.private)
    hub.upload(
        args.repo,
        args.file,
        path_in_repo=args.path_in_repo,
        repo_type=args.repo_type,
        commit_message=args.message,
    )
    print(f"subido {args.file} -> {args.repo}/{args.path_in_repo or Path(args.file).name}")
    return 0


def _cmd_hub_download(args: argparse.Namespace) -> int:
    hub = HubClient()
    path = hub.download(
        args.repo,
        args.filename,
        revision=args.revision,
        repo_type=args.repo_type,
        local_dir=args.out,
    )
    print(path)
    return 0


def _cmd_provenance(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    metrics: dict[str, Any] = {}
    if args.metrics:
        metrics = json.loads(args.metrics)
    run = build_run(
        config,
        metrics=metrics,
        dataset_revision=args.dataset_revision,
        notes=args.notes,
    )
    path = write_run(args.out, run)
    print(path)
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    run = build_run(
        config,
        metrics={"status": "ok"},
        notes="smoke base del repositorio RAG; sin procesamiento de corpus",
    )
    run_path = write_run(out / "run.json", run)

    print(
        json.dumps(
            {
                "out": str(out),
                "task": config["task"],
                "run": str(run_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mednexo-ml",
        description="Flujo de construcción, vectorización y evaluación del RAG clínico de MedNexo.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    version = sub.add_parser("version", help="Muestra la versión")
    version.set_defaults(func=_cmd_version)

    hub = sub.add_parser("hub", help="Hugging Face Hub (artefactos privados)")
    hub_sub = hub.add_subparsers(dest="hub_command", required=True)
    whoami = hub_sub.add_parser("whoami", help="Comprueba el token de HF")
    whoami.set_defaults(func=_cmd_hub_whoami)
    upload = hub_sub.add_parser("upload", help="Sube un archivo")
    upload.add_argument("--repo", required=True)
    upload.add_argument("--file", type=Path, required=True)
    upload.add_argument("--path-in-repo", default=None)
    upload.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    upload.add_argument("--create-repo", action="store_true")
    upload.add_argument("--private", action=argparse.BooleanOptionalAction, default=True)
    upload.add_argument("--message", default=None)
    upload.set_defaults(func=_cmd_hub_upload)
    download = hub_sub.add_parser("download", help="Descarga un archivo")
    download.add_argument("--repo", required=True)
    download.add_argument("--filename", required=True)
    download.add_argument("--revision", default="main")
    download.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    download.add_argument("--out", type=Path, default=None)
    download.set_defaults(func=_cmd_hub_download)

    provenance = sub.add_parser("provenance", help="Escribe run.json")
    provenance.add_argument("--config", type=Path, required=True)
    provenance.add_argument("--out", type=Path, required=True)
    provenance.add_argument("--metrics", default=None, help="JSON de métricas")
    provenance.add_argument("--dataset-revision", default=None)
    provenance.add_argument("--notes", default=None)
    provenance.set_defaults(func=_cmd_provenance)

    smoke = sub.add_parser("smoke", help="Valida configuración y generación de procedencia")
    smoke.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    smoke.add_argument("--out", type=Path, required=True)
    smoke.set_defaults(func=_cmd_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, HubError, ValueError, ImportError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
