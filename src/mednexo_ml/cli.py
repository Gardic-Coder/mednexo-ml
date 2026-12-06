from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mednexo_ml import __version__
from mednexo_ml.config import ConfigError, load_config, load_dotenv
from mednexo_ml.hub import HubClient, HubError
from mednexo_ml.provenance import build_run, write_run
from mednexo_ml.rag import (
    CurationError,
    EmbedError,
    PackageError,
    SourcesError,
    chunk_corpus,
    compare_models_pilot,
    curate_corpus,
    embed_corpus,
    evaluate_rag,
    extract_corpus,
    generate_attributions_markdown,
    generate_ed25519_keypair,
    load_golden_set,
    make_sqlite_fts5_retriever,
    pack_release,
    query_sqlite_rag,
    sync_artifacts_to_hf,
    validate_corpus,
    validate_sources_registry,
    verify_release,
    write_eval_reports,
)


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


def _cmd_rag_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    inputs = config.get("inputs", {})
    val_cfg = config.get("validation", {})
    routing = config.get("routing", {})
    artifacts_dir = Path(args.artifacts_dir or config.get("artifacts_dir", "rag_artifacts"))

    report = validate_corpus(
        pdfs_dir=Path(args.pdfs_dir or inputs.get("pdfs_dir", "MaterialRAG/PDF")),
        cie10_csv=Path(args.cie10_csv or inputs.get("cie10_csv", "MaterialRAG/cie-10.csv")),
        artifacts_dir=artifacts_dir,
        min_chars_per_page=int(val_cfg.get("min_chars_per_page", 40)),
        solo_servidor_patterns=routing.get("solo_servidor_patterns", ["*Farreras*"]),
        default_target=str(routing.get("default_target", "movil+servidor")),
        auto_repair=not args.no_repair and bool(val_cfg.get("auto_repair", True)),
        only=args.only,
        limit=args.limit,
    )
    print(json.dumps({"totals": report["totals"], "cie10": report["cie10"]}, indent=2))
    return 0


def _cmd_rag_extract(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    val_cfg = config.get("validation", {})
    ext_cfg = config.get("extraction", {})
    artifacts_dir = Path(args.artifacts_dir or config.get("artifacts_dir", "rag_artifacts"))

    report = extract_corpus(
        artifacts_dir=artifacts_dir,
        batch_pages=int(args.batch_pages or ext_cfg.get("batch_pages", 25)),
        min_chars_per_page=int(val_cfg.get("min_chars_per_page", 40)),
        resume=not args.no_resume and bool(ext_cfg.get("resume", True)),
        only=args.only,
        limit=args.limit,
    )
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    return 0


def _cmd_rag_chunk(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    chunk_cfg = config.get("chunking", {})
    artifacts_dir = Path(args.artifacts_dir or config.get("artifacts_dir", "rag_artifacts"))

    report = chunk_corpus(
        artifacts_dir=artifacts_dir,
        target_tokens=int(chunk_cfg.get("target_tokens", 450)),
        max_tokens=int(chunk_cfg.get("max_tokens", 512)),
        overlap_tokens=int(chunk_cfg.get("overlap_tokens", 50)),
        min_chunk_tokens=int(chunk_cfg.get("min_chunk_tokens", 40)),
        prune_headings=chunk_cfg.get("prune_headings", ()),
        only=args.only,
    )
    run = build_run(
        config,
        metrics=report["totals"],
        notes="Fases 0–2 (#221): validación, extracción Markdown y chunking semántico",
    )
    write_run(artifacts_dir / "run.json", run)
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    return 0


def _cmd_rag_curate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cur_cfg = config.get("curation", {})
    artifacts_dir = Path(args.artifacts_dir or config.get("artifacts_dir", "rag_artifacts"))

    if args.compare:
        summary = compare_models_pilot(
            artifacts_dir=artifacts_dir,
            models=args.compare,
            target=args.target,
            limit=args.limit or 25,
            chunks_per_request=int(args.chunks_per_request or cur_cfg.get("chunks_per_request", 5)),
            concurrency=int(args.concurrency or cur_cfg.get("concurrency", 5)),
            temperature=float(cur_cfg.get("temperature", 0.0)),
            max_retries=int(cur_cfg.get("max_retries", 3)),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    report = curate_corpus(
        artifacts_dir=artifacts_dir,
        model=str(args.model or cur_cfg.get("model", "deepseek/deepseek-v4.1-flash-1017")),
        mode=str(args.mode or cur_cfg.get("mode", "async")),
        action=args.action,
        target=args.target,
        chunks_per_request=int(args.chunks_per_request or cur_cfg.get("chunks_per_request", 5)),
        batch_size_requests=int(cur_cfg.get("batch_size_requests", 500)),
        concurrency=int(args.concurrency or cur_cfg.get("concurrency", 12)),
        temperature=float(cur_cfg.get("temperature", 0.0)),
        max_retries=int(cur_cfg.get("max_retries", 3)),
        max_cost_usd=float(
            args.max_cost_usd if args.max_cost_usd is not None else cur_cfg.get("max_cost_usd", 3.0)
        ),
        limit=args.limit,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    if not args.dry_run and "totals" in report:
        run = build_run(
            config,
            metrics={**report["totals"], **report["usage"]},
            notes=f"Fase 3 (#222): curación OpenRouter ({report['model']})",
        )
        write_run(artifacts_dir / "run.json", run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_rag_embed(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    emb_cfg = config.get("embeddings", {})
    srv_cfg = emb_cfg.get("server", {})
    mob_cfg = emb_cfg.get("mobile", {})
    artifacts_dir = Path(args.artifacts_dir or config.get("artifacts_dir", "rag_artifacts"))

    report = embed_corpus(
        artifacts_dir=artifacts_dir,
        server_model=str(args.server_model or srv_cfg.get("model", "BAAI/bge-m3")),
        mobile_model=str(
            args.mobile_model or mob_cfg.get("model", "intfloat/multilingual-e5-small")
        ),
        mobile_passage_prefix=str(mob_cfg.get("passage_prefix", "passage: ")),
        server_batch_size=int(srv_cfg.get("batch_size", 64)),
        mobile_batch_size=int(mob_cfg.get("batch_size", 128)),
        include_cie10_server=bool(srv_cfg.get("include_cie10", True)),
        device=args.device,
        limit=args.limit,
        skip_server=args.skip_server,
        skip_mobile=args.skip_mobile,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_rag_pack(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    emb_mob = config.get("embeddings", {}).get("mobile", {})
    rel_cfg = config.get("release", {})
    artifacts_dir = Path(args.artifacts_dir or config.get("artifacts_dir", "rag_artifacts"))
    version = str(args.version or config.get("version", "0.1.0"))

    priv_pem = (
        Path(args.private_key_file).read_text(encoding="utf-8") if args.private_key_file else None
    )
    summary = pack_release(
        artifacts_dir=artifacts_dir,
        version=version,
        previous_version=args.previous_version,
        min_app=str(args.min_app or rel_cfg.get("min_app", "0.2.0")),
        max_compressed_mb=float(emb_mob.get("max_compressed_mb", 150.0)),
        private_key_pem=priv_pem,
        query_prefix=str(emb_mob.get("query_prefix", "query: ")),
        passage_prefix=str(emb_mob.get("passage_prefix", "passage: ")),
        onnx_model_path=args.onnx_model,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_rag_verify(args: argparse.Namespace) -> int:
    pub_pem = (
        Path(args.public_key_file).read_text(encoding="utf-8") if args.public_key_file else None
    )
    result = verify_release(
        args.release_dir,
        platform=args.platform,
        app_version=args.app_version,
        public_key_pem=pub_pem,
        max_compressed_mb=args.max_compressed_mb,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_rag_keygen(args: argparse.Namespace) -> int:
    priv_pem, pub_pem = generate_ed25519_keypair()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_path = out_dir / "rag_signing_private.pem"
    pub_path = out_dir / "rag_signing_public.pem"
    priv_path.write_text(priv_pem, encoding="utf-8")
    pub_path.write_text(pub_pem, encoding="utf-8")
    print(
        json.dumps(
            {
                "private_key": str(priv_path),
                "public_key": str(pub_path),
                "warning": "NUNCA commitees rag_signing_private.pem; guárdala en .env o Colab Secrets.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_rag_sources(args: argparse.Namespace) -> int:
    report = validate_sources_registry(
        args.registry,
        profile=args.profile,
        verify_files_dir=args.verify_files_dir,
    )
    if args.attributions_out:
        out_path = generate_attributions_markdown(args.registry, args.attributions_out)
        report["attributions_path"] = str(out_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_rag_eval(args: argparse.Namespace) -> int:
    golden = load_golden_set(args.golden)
    if args.retriever == "fts5":
        retriever = make_sqlite_fts5_retriever(args.db)
    else:
        from mednexo_ml.rag.embed import SentenceTransformerEmbedder

        emb = SentenceTransformerEmbedder(args.model, device=args.device)

        def retriever(query: str, top_k: int) -> list[dict[str, Any]]:
            q_vec = emb.encode([f"{args.query_prefix}{query}"])[0]
            return query_sqlite_rag(args.db, q_vec, top_k=top_k)

    report = evaluate_rag(
        golden,
        retriever,
        platform=args.platform,
        top_k=args.top_k,
        min_score_threshold=args.min_score,
        min_recall_at_5=args.min_recall_at_5,
        min_citation_accuracy=args.min_citation_accuracy,
        min_abstention_accuracy=args.min_abstention_accuracy,
    )
    json_p, md_p = write_eval_reports(report, args.out)
    print(
        json.dumps(
            {
                "platform": report["platform"],
                "gate_passed": report["gate"]["passed"],
                "metrics": report["metrics"],
                "json_report": str(json_p),
                "md_report": str(md_p),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.fail_on_gate and not report["gate"]["passed"]:
        return 1
    return 0


def _cmd_rag_sync_hf(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    artifacts_dir = Path(args.artifacts_dir or config.get("artifacts_dir", "rag_artifacts"))
    version = args.version or f"v{config.get('version', '0.1.0')}"

    summary = sync_artifacts_to_hf(
        artifacts_dir=artifacts_dir,
        repo_id=args.repo,
        version_prefix=version,
        include_repaired_pdfs=args.include_repaired_pdfs,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "files"},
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

    rag = sub.add_parser("rag", help="Pipeline de construcción del RAG clínico (#221+)")
    rag_sub = rag.add_subparsers(dest="rag_command", required=True)

    r_val = rag_sub.add_parser("validate", help="Fase 0: validar/reparar PDFs y limpiar CIE-10")
    r_val.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    r_val.add_argument("--pdfs-dir", type=Path, default=None)
    r_val.add_argument("--cie10-csv", type=Path, default=None)
    r_val.add_argument("--artifacts-dir", type=Path, default=None)
    r_val.add_argument("--only", action="append", default=None)
    r_val.add_argument("--limit", type=int, default=None)
    r_val.add_argument("--no-repair", action="store_true")
    r_val.set_defaults(func=_cmd_rag_validate)

    r_ext = rag_sub.add_parser("extract", help="Fase 1: extraer PDFs a Markdown (PyMuPDF4LLM)")
    r_ext.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    r_ext.add_argument("--artifacts-dir", type=Path, default=None)
    r_ext.add_argument("--batch-pages", type=int, default=None)
    r_ext.add_argument("--only", action="append", default=None)
    r_ext.add_argument("--limit", type=int, default=None)
    r_ext.add_argument("--no-resume", action="store_true")
    r_ext.set_defaults(func=_cmd_rag_extract)

    r_chk = rag_sub.add_parser("chunk", help="Fase 2: limpiar, podar y generar chunks JSONL")
    r_chk.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    r_chk.add_argument("--artifacts-dir", type=Path, default=None)
    r_chk.add_argument("--only", action="append", default=None)
    r_chk.set_defaults(func=_cmd_rag_chunk)

    r_cur = rag_sub.add_parser("curate", help="Fase 3: curación Batch/Async con OpenRouter")
    r_cur.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    r_cur.add_argument("--artifacts-dir", type=Path, default=None)
    r_cur.add_argument("--model", default=None)
    r_cur.add_argument("--mode", choices=["async", "batch"], default=None)
    r_cur.add_argument("--action", choices=["run", "submit", "status", "collect"], default="run")
    r_cur.add_argument(
        "--target", choices=["all", "movil+servidor", "solo_servidor"], default="all"
    )
    r_cur.add_argument("--chunks-per-request", type=int, default=None)
    r_cur.add_argument("--concurrency", type=int, default=None)
    r_cur.add_argument("--max-cost-usd", type=float, default=None)
    r_cur.add_argument("--limit", type=int, default=None)
    r_cur.add_argument("--no-resume", action="store_true")
    r_cur.add_argument("--dry-run", action="store_true")
    r_cur.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Compara 2 o más modelos sobre la misma muestra piloto",
    )
    r_cur.set_defaults(func=_cmd_rag_curate)

    r_emb = rag_sub.add_parser("embed", help="Fase 4A (#223): vectorización dual (bge-m3 + e5)")
    r_emb.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    r_emb.add_argument("--artifacts-dir", type=Path, default=None)
    r_emb.add_argument("--server-model", default=None)
    r_emb.add_argument("--mobile-model", default=None)
    r_emb.add_argument("--device", default=None)
    r_emb.add_argument("--limit", type=int, default=None)
    r_emb.add_argument("--skip-server", action="store_true")
    r_emb.add_argument("--skip-mobile", action="store_true")
    r_emb.set_defaults(func=_cmd_rag_embed)

    r_pack = rag_sub.add_parser("pack", help="Fase 4B (#224): empaquetar SQLite y firmar release")
    r_pack.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    r_pack.add_argument("--artifacts-dir", type=Path, default=None)
    r_pack.add_argument("--version", default=None)
    r_pack.add_argument("--previous-version", default=None)
    r_pack.add_argument("--min-app", default=None)
    r_pack.add_argument("--private-key-file", type=Path, default=None)
    r_pack.add_argument("--onnx-model", type=Path, default=None)
    r_pack.set_defaults(func=_cmd_rag_pack)

    r_ver = rag_sub.add_parser(
        "verify", help="Verificar integridad, firma y plataforma del release"
    )
    r_ver.add_argument("--release-dir", type=Path, required=True)
    r_ver.add_argument("--platform", default="android")
    r_ver.add_argument("--app-version", default="0.2.0")
    r_ver.add_argument("--public-key-file", type=Path, default=None)
    r_ver.add_argument("--max-compressed-mb", type=float, default=150.0)
    r_ver.set_defaults(func=_cmd_rag_verify)

    r_key = rag_sub.add_parser("keygen", help="Generar par de claves Ed25519 para firmar releases")
    r_key.add_argument("--out-dir", type=Path, default=Path("rag_artifacts/keys"))
    r_key.set_defaults(func=_cmd_rag_keygen)

    r_src = rag_sub.add_parser(
        "sources", help="Fase 0A (#220): validar registro de fuentes y licencias"
    )
    r_src.add_argument("--registry", type=Path, default=Path("configs/sources.yaml"))
    r_src.add_argument("--profile", choices=["dev", "production"], default="dev")
    r_src.add_argument("--verify-files-dir", type=Path, default=None)
    r_src.add_argument("--attributions-out", type=Path, default=None)
    r_src.set_defaults(func=_cmd_rag_sources)

    r_eval = rag_sub.add_parser("eval", help="Gate (#225): evaluar Recall@5, MRR, citas y 0 PII")
    r_eval.add_argument("--db", type=Path, required=True)
    r_eval.add_argument("--golden", type=Path, default=Path("configs/eval_golden.jsonl"))
    r_eval.add_argument("--out", type=Path, default=Path("rag_artifacts/06_eval"))
    r_eval.add_argument("--platform", choices=["mobile_dlc", "server_pwa"], default="mobile_dlc")
    r_eval.add_argument("--retriever", choices=["dense", "fts5"], default="dense")
    r_eval.add_argument("--model", default="intfloat/multilingual-e5-small")
    r_eval.add_argument("--query-prefix", default="query: ")
    r_eval.add_argument("--device", default=None)
    r_eval.add_argument("--top-k", type=int, default=5)
    r_eval.add_argument("--min-score", type=float, default=0.72)
    r_eval.add_argument("--min-recall-at-5", type=float, default=0.75)
    r_eval.add_argument("--min-citation-accuracy", type=float, default=0.90)
    r_eval.add_argument("--min-abstention-accuracy", type=float, default=0.80)
    r_eval.add_argument("--fail-on-gate", action="store_true")
    r_eval.set_defaults(func=_cmd_rag_eval)

    r_sync = rag_sub.add_parser("sync-hf", help="Subir rag_artifacts/ a Hugging Face privado")
    r_sync.add_argument("--config", type=Path, default=Path("configs/rag.yaml"))
    r_sync.add_argument("--artifacts-dir", type=Path, default=None)
    r_sync.add_argument("--repo", default=None)
    r_sync.add_argument("--version", default=None)
    r_sync.add_argument("--include-repaired-pdfs", action="store_true")
    r_sync.add_argument("--dry-run", action="store_true")
    r_sync.set_defaults(func=_cmd_rag_sync_hf)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (
        ConfigError,
        HubError,
        CurationError,
        EmbedError,
        PackageError,
        SourcesError,
        FileNotFoundError,
        ValueError,
        ImportError,
    ) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
