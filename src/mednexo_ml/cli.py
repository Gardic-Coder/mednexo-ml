from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mednexo_ml import __version__
from mednexo_ml.catalog import CatalogError, validate_catalog
from mednexo_ml.config import ConfigError, load_config
from mednexo_ml.corpus import generate
from mednexo_ml.eval.metrics import char_error_rate
from mednexo_ml.eval.suite import evaluate_suite
from mednexo_ml.export.onnx import build_smoke_model
from mednexo_ml.fieldmap.data import (
    dataset_stats,
    examples_from,
    load_documents,
    write_examples,
)
from mednexo_ml.hub import HubClient, HubError
from mednexo_ml.provenance import build_run, write_run
from mednexo_ml.shards import (
    ManifestError,
    make_record,
    pending,
    read_manifest,
    summarize,
    verify,
    write_manifest,
)
from mednexo_ml.shards.build import build_from_corpus
from mednexo_ml.synth.pipeline import BuildConfig, build_dataset
from mednexo_ml.train.dummy import train_from_manifest


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"mednexo-ml {__version__}")
    return 0


def _cmd_corpus_generate(args: argparse.Namespace) -> int:
    cases = generate(args.out, count=args.count, seed=args.seed)
    print(json.dumps({"generated": len(cases), "out": str(args.out)}, ensure_ascii=False))
    return 0


def _cmd_synth_build(args: argparse.Namespace) -> int:
    result = build_dataset(
        BuildConfig(
            out=args.out,
            count=args.count,
            seed=args.seed,
            shard_size=args.shard_size,
            valid_fraction=args.valid_fraction,
            test_fraction=args.test_fraction,
            templates_dir=args.templates,
            resume=args.resume,
        )
    )
    payload = {key: value for key, value in result.items() if key != "stats"}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_fieldmap_data(args: argparse.Namespace) -> int:
    splits = tuple(item.strip() for item in args.splits.split(",") if item.strip())
    documents = load_documents(
        args.shards,
        splits=splits,
        augment=args.augment,
        seed=args.seed,
        uncertain_weight=args.uncertain_weight,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = examples_from(documents)
    stats = dataset_stats(documents)
    for split in splits:
        write_examples(
            [row for row in rows if row["split"] == split],
            out / f"{split}.jsonl",
        )
    (out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "stats": stats}, ensure_ascii=False, indent=2))
    return 0


def _cmd_fieldmap_spike(args: argparse.Namespace) -> int:
    from mednexo_ml.fieldmap.spike import SpikeConfig, run_spike

    candidates = tuple(item.strip() for item in args.candidates.split(",") if item.strip())
    report = run_spike(
        args.shards,
        args.out,
        SpikeConfig(
            encoder=args.encoder,
            epochs=args.epochs,
            batch_docs=args.batch_docs,
            batch_qa=args.batch_qa,
            max_length=args.max_length,
            max_width=args.max_width,
            lr_encoder=args.lr_encoder,
            lr_head=args.lr_head,
            seed=args.seed,
            limit_train=args.limit_train,
            limit_valid=args.limit_valid,
            require_gpu=args.require_gpu,
            candidates=candidates,
        ),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_shard_build(args: argparse.Namespace) -> int:
    records = build_from_corpus(
        args.corpus,
        args.out,
        shard_size=args.shard_size,
        task=args.task,
    )
    print(json.dumps(summarize(records), ensure_ascii=False))
    return 0


def _cmd_shard_status(args: argparse.Namespace) -> int:
    records = read_manifest(args.manifest)
    print(
        json.dumps(
            {"summary": summarize(records), "pending": pending(records)},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_shard_verify(args: argparse.Namespace) -> int:
    errors = verify(read_manifest(args.manifest), args.root)
    if errors:
        for error in errors:
            print(f"[error] {error}", file=sys.stderr)
        return 1
    print("manifest OK")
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


def _cmd_train(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if not args.smoke:
        print(
            "El entrenamiento real de esta tarea aún no está implementado. "
            "Usa --smoke para validar la plomería. Ver #60, #61 y #62.",
            file=sys.stderr,
        )
        return 2

    if args.manifest:
        records = read_manifest(args.manifest)
    else:
        records = [make_record("smoke-000", status="done", rows=8, path="smoke.jsonl")]

    metrics = train_from_manifest(records, config)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    path = build_smoke_model(args.out)
    print(f"ONNX de smoke en {path}")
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


def _cmd_catalog_validate(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    validate_catalog(data)
    print("catálogo OK")
    return 0


def _cmd_eval_suite(args: argparse.Namespace) -> int:
    report = evaluate_suite(args.suite, args.out)

    summary: dict[str, Any] = {"suite": report["suite"], "out": str(args.out), "tasks": {}}
    failed = 0
    for task, block in report["tasks"].items():
        summary["tasks"][task] = {}
        for name, candidate in block["candidates"].items():
            if candidate["baseline"]:
                summary["tasks"][task][name] = "base"
                continue
            if not candidate.get("gate_enabled", True):
                summary["tasks"][task][name] = "ref"
                continue
            passed = candidate["gate"]["passed"]
            summary["tasks"][task][name] = "pasa" if passed else "falla"
            if not passed:
                failed += 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.fail_on_gate and failed:
        print(f"[error] {failed} candidato(s) no superan el gate", file=sys.stderr)
        return 1
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = generate(out / "corpus", count=8, seed=7)
    records = build_from_corpus(out / "corpus", out / "shards", shard_size=4, task="smoke")
    manifest = out / "shards" / "manifest.jsonl"

    # Marcamos el primer shard como hecho para ejercitar la reanudación.
    records = [
        {**record, "status": "done"} if index == 0 else record
        for index, record in enumerate(records)
    ]
    write_manifest(manifest, records)
    remaining = pending(records)

    metrics = train_from_manifest(records, {"task": "smoke", "epochs": 1})
    metrics["cer_identity"] = char_error_rate(str(cases[0]["text"]), str(cases[0]["text"]))

    model = build_smoke_model(out / "models" / "smoke.onnx")
    run = build_run(
        {"task": "smoke", "seed": 7, "shard_size": 4},
        metrics=metrics,
        notes="pipeline local de #59; no es un modelo clínico",
    )
    run_path = write_run(out / "run.json", run)

    print(
        json.dumps(
            {
                "out": str(out),
                "corpus": len(cases),
                "shards": summarize(records),
                "pending": remaining,
                "metrics": metrics,
                "model": str(model),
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
        description="Entrenamiento y evaluación de modelos propios de MedNexo.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    version = sub.add_parser("version", help="Muestra la versión")
    version.set_defaults(func=_cmd_version)

    corpus = sub.add_parser("corpus", help="Corpus sintético")
    corpus_sub = corpus.add_subparsers(dest="corpus_command", required=True)
    gen = corpus_sub.add_parser("generate", help="Genera reportes sintéticos")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--count", type=int, default=40)
    gen.add_argument("--seed", type=int, default=7)
    gen.set_defaults(func=_cmd_corpus_generate)

    synth = sub.add_parser("synth", help="Dataset clínico sintético con spans")
    synth_sub = synth.add_subparsers(dest="synth_command", required=True)
    synth_build = synth_sub.add_parser("build", help="Genera el dataset sintético por shards")
    synth_build.add_argument("--out", type=Path, required=True)
    synth_build.add_argument("--count", type=int, default=2000)
    synth_build.add_argument("--seed", type=int, default=67)
    synth_build.add_argument("--shard-size", type=int, default=250)
    synth_build.add_argument("--valid-fraction", type=float, default=0.15)
    synth_build.add_argument("--test-fraction", type=float, default=0.15)
    synth_build.add_argument("--templates", type=Path, default=None)
    synth_build.add_argument(
        "--resume",
        action="store_true",
        help="Reutiliza shards ya verificados sin regenerarlos",
    )
    synth_build.set_defaults(func=_cmd_synth_build)

    fieldmap = sub.add_parser("fieldmap", help="Extractor schema-aware de campos")
    fieldmap_sub = fieldmap.add_subparsers(dest="fieldmap_command", required=True)
    fieldmap_data = fieldmap_sub.add_parser(
        "data", help="Convierte los shards sintéticos en ejemplos de entrenamiento"
    )
    fieldmap_data.add_argument("--shards", type=Path, required=True)
    fieldmap_data.add_argument("--out", type=Path, required=True)
    fieldmap_data.add_argument("--splits", default="train,valid,test")
    fieldmap_data.add_argument("--seed", type=int, default=67)
    fieldmap_data.add_argument("--uncertain-weight", type=float, default=0.5)
    fieldmap_data.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Varía la descripción de cada campo (solo debería usarse en train)",
    )
    fieldmap_data.set_defaults(func=_cmd_fieldmap_data)

    fieldmap_spike = fieldmap_sub.add_parser(
        "spike", help="Compara arquitecturas candidatas (requiere torch)"
    )
    fieldmap_spike.add_argument("--shards", type=Path, required=True)
    fieldmap_spike.add_argument("--out", type=Path, required=True)
    fieldmap_spike.add_argument("--encoder", default="PlanTL-GOB-ES/bsc-bio-ehr-es")
    fieldmap_spike.add_argument("--candidates", default="biencoder,qa")
    fieldmap_spike.add_argument("--epochs", type=int, default=2)
    fieldmap_spike.add_argument("--limit-train", type=int, default=None)
    fieldmap_spike.add_argument("--limit-valid", type=int, default=None)
    fieldmap_spike.add_argument("--max-length", type=int, default=320)
    fieldmap_spike.add_argument("--max-width", type=int, default=10)
    fieldmap_spike.add_argument("--batch-docs", type=int, default=8)
    fieldmap_spike.add_argument("--batch-qa", type=int, default=16)
    fieldmap_spike.add_argument("--lr-encoder", type=float, default=3e-5)
    fieldmap_spike.add_argument("--lr-head", type=float, default=1e-3)
    fieldmap_spike.add_argument("--seed", type=int, default=67)
    fieldmap_spike.add_argument(
        "--require-gpu", action="store_true", help="Falla si no hay CUDA disponible"
    )
    fieldmap_spike.set_defaults(func=_cmd_fieldmap_spike)

    shard = sub.add_parser("shard", help="Shards y manifiestos")
    shard_sub = shard.add_subparsers(dest="shard_command", required=True)
    build = shard_sub.add_parser("build", help="Agrupa un corpus en shards")
    build.add_argument("--corpus", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--shard-size", type=int, default=100)
    build.add_argument("--task", default="generic")
    build.set_defaults(func=_cmd_shard_build)
    status = shard_sub.add_parser("status", help="Resume un manifiesto")
    status.add_argument("--manifest", type=Path, required=True)
    status.set_defaults(func=_cmd_shard_status)
    check = shard_sub.add_parser("verify", help="Verifica sha256 de los shards done")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--root", type=Path, required=True)
    check.set_defaults(func=_cmd_shard_verify)

    hub = sub.add_parser("hub", help="Hugging Face Hub")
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

    train = sub.add_parser("train", help="Entrena (o valida con --smoke)")
    train.add_argument("--task", required=True, choices=["fieldmap", "ocr", "asr"])
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--manifest", type=Path, default=None)
    train.add_argument("--smoke", action="store_true")
    train.set_defaults(func=_cmd_train)

    export = sub.add_parser("export", help="Exporta ONNX")
    export.add_argument("--out", type=Path, required=True)
    export.set_defaults(func=_cmd_export)

    provenance = sub.add_parser("provenance", help="Escribe run.json")
    provenance.add_argument("--config", type=Path, required=True)
    provenance.add_argument("--out", type=Path, required=True)
    provenance.add_argument("--metrics", default=None, help="JSON de métricas")
    provenance.add_argument("--dataset-revision", default=None)
    provenance.add_argument("--notes", default=None)
    provenance.set_defaults(func=_cmd_provenance)

    catalog = sub.add_parser("catalog", help="Catálogo de modelos")
    catalog_sub = catalog.add_subparsers(dest="catalog_command", required=True)
    catalog_check = catalog_sub.add_parser("validate", help="Valida un catálogo")
    catalog_check.add_argument("--file", type=Path, required=True)
    catalog_check.set_defaults(func=_cmd_catalog_validate)

    evaluate = sub.add_parser("eval", help="Evaluación por tarea")
    eval_sub = evaluate.add_subparsers(dest="eval_command", required=True)
    eval_suite = eval_sub.add_parser("suite", help="Evalúa una suite golden vs candidatos")
    eval_suite.add_argument("--suite", type=Path, required=True)
    eval_suite.add_argument("--out", type=Path, required=True)
    eval_suite.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Sale con error si algún candidato no supera el gate",
    )
    eval_suite.set_defaults(func=_cmd_eval_suite)

    smoke = sub.add_parser("smoke", help="Pipeline local completo con datos sintéticos")
    smoke.add_argument("--out", type=Path, required=True)
    smoke.set_defaults(func=_cmd_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ManifestError, CatalogError, HubError, ValueError, ImportError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
