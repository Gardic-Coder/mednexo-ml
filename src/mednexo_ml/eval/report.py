"""Informe de evaluación en JSON/Markdown y model cards derivadas."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TASK_LABELS = {
    "fieldmap": "Extracción de campos",
    "ocr": "OCR",
    "asr": "ASR",
}

TASK_COLUMNS = {
    "fieldmap": [
        ("f1", "F1"),
        ("value_exact", "Valor"),
        ("span_exact", "Span"),
        ("empty_precision", "Vacíos"),
        ("correction_precision", "Corrector"),
        ("digit_changes", "Dígitos"),
        ("hallucinations", "Alucin."),
        ("latency_p95_ms", "p95 ms"),
    ],
    "ocr": [
        ("cer", "CER"),
        ("exact_match", "Exacto"),
        ("term_recall", "Términos"),
        ("latency_p95_ms", "p95 ms"),
        ("model_bytes", "Bytes"),
    ],
    "asr": [
        ("wer", "WER"),
        ("cer", "CER"),
        ("term_recall", "Términos"),
        ("rtf", "RTF"),
        ("latency_p95_ms", "p95 ms"),
    ],
}


def build_report(
    *,
    suite: str,
    dataset_revision: str | None,
    tasks: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": 1,
        "suite": suite,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_revision": dataset_revision,
        "provenance": provenance,
        "tasks": tasks,
    }


def _format(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "sí" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _format_bytes(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value / (1024 * 1024):.1f} MiB"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Informe de evaluación — {report['suite']}", ""]
    lines.append(f"- Dataset: `{report.get('dataset_revision')}`")
    lines.append(f"- Generado: {report.get('created_at')}")
    provenance = report.get("provenance") or {}
    lines.append(f"- Git: `{provenance.get('git_sha')}` (dirty: {provenance.get('git_dirty')})")
    lines.append("")

    for task, block in report["tasks"].items():
        lines.append(f"## {TASK_LABELS.get(task, task)}")
        lines.append("")
        columns = TASK_COLUMNS.get(task, [])
        header = ["Modelo"] + [label for _, label in columns] + ["Gate"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] + ["---:"] * len(columns) + ["---"]) + "|")
        for name, candidate in block["candidates"].items():
            metrics = candidate["metrics"]
            row = [f"`{name}`"]
            for key, _ in columns:
                value = metrics.get(key)
                row.append(_format_bytes(value) if key == "model_bytes" else _format(value))
            if candidate.get("baseline"):
                row.append("base")
            elif not candidate.get("gate_enabled", True):
                row.append("ref")
            else:
                row.append("pasa" if candidate["gate"]["passed"] else "falla")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        for name, candidate in block["candidates"].items():
            if candidate.get("baseline") or not candidate.get("gate_enabled", True):
                continue
            lines.append(
                f"### Gate — `{name}`: {'pasa' if candidate['gate']['passed'] else 'falla'}"
            )
            lines.append("")
            for item in candidate["gate"]["checks"]:
                mark = "x" if item["passed"] else " "
                if item["skipped"]:
                    lines.append(f"- [ ] {item['label']}: omitido")
                else:
                    lines.append(
                        f"- [{mark}] {item['label']}: {_format(item['value'])} "
                        f"{item['op']} {_format(item['threshold'])}"
                    )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_model_card(report: dict[str, Any], task: str, candidate_name: str) -> str:
    block = report["tasks"][task]
    candidate = block["candidates"][candidate_name]
    metrics = candidate["metrics"]
    model = candidate.get("model") or {}
    provenance = report.get("provenance") or {}

    lines = [f"# Model card — {model.get('name') or candidate_name} ({task})", ""]
    lines.append("| Campo | Valor |")
    lines.append("|---|---|")
    lines.append(f"| Tarea | `{task}` |")
    lines.append(f"| Versión | `{model.get('version') or '—'}` |")
    lines.append(f"| Licencia | `{model.get('license') or '—'}` |")
    lines.append(f"| Tamaño | {_format_bytes(model.get('bytes'))} |")
    lines.append(f"| Dataset | `{report.get('dataset_revision')}` |")
    lines.append(f"| Git | `{provenance.get('git_sha')}` |")
    if not candidate.get("gate_enabled", True):
        status = "referencia (sin gate)"
    elif candidate.get("baseline"):
        status = "base"
    else:
        status = "pasa" if candidate["gate"]["passed"] else "falla"
    lines.append(f"| Gate | {status} |")
    lines.append("")
    lines.append("## Métricas")
    lines.append("")
    lines.append("| Métrica | Valor |")
    lines.append("|---|---:|")
    for key, label in TASK_COLUMNS.get(task, []):
        lines.append(f"| {label} | {_format(metrics.get(key))} |")
    lines.append("")
    lines.append("## Límites")
    lines.append("")
    lines.append(
        "- Evaluado sobre un set golden sintético; no sustituye validación con datos reales."
    )
    lines.append("- La comparación de producto y la sustitución en la app son del flujo principal.")
    lines.append("")
    return "\n".join(lines)


def write_report(out_dir: str | Path, report: dict[str, Any]) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "report.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    markdown_path = out / "report.md"
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    cards_dir = out / "model-cards"
    for task, block in report["tasks"].items():
        for name, candidate in block["candidates"].items():
            if not candidate.get("model"):
                continue
            cards_dir.mkdir(parents=True, exist_ok=True)
            card_path = cards_dir / f"{task}-{name}.md"
            card_path.write_text(render_model_card(report, task, name), encoding="utf-8")

    return json_path, markdown_path
