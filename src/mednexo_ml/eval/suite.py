"""Orquestación de la suite: golden + candidatos → informe y model cards.

Una suite es un archivo YAML/JSON que declara, por tarea, el set golden y los
candidatos a comparar (modelo público, propio y maestro). El golden nunca se
toca durante el entrenamiento; este módulo solo lo lee.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mednexo_ml.eval import gates
from mednexo_ml.eval.loaders import EvalError, load_task
from mednexo_ml.eval.report import build_report, write_report
from mednexo_ml.eval.runners import asr, fieldmap, ocr
from mednexo_ml.provenance.run import build_run

RUNNERS = {
    "fieldmap": fieldmap.evaluate,
    "ocr": ocr.evaluate,
    "asr": asr.evaluate,
}

TASKS = tuple(RUNNERS)


@dataclass(frozen=True)
class CandidateSpec:
    """Un candidato: sus predicciones y, opcionalmente, sus metadatos de modelo."""

    path: Path
    model: dict[str, Any] | None = None
    gate: bool = True


@dataclass(frozen=True)
class TaskSpec:
    golden: Path
    candidates: dict[str, CandidateSpec]
    baseline: str | None = None


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    dataset_revision: str | None
    tasks: dict[str, TaskSpec]
    raw: dict[str, Any]


def _read_mapping(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvalError(f"no se pudo leer {path}: {exc}") from exc

    try:
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise EvalError(f"{path}: suite inválida: {exc}") from exc

    if not isinstance(data, dict):
        raise EvalError(f"{path}: la suite debe ser un objeto")
    return data


def _resolve(base: Path, value: Any) -> Path:
    if not isinstance(value, (str, Path)) or str(value).strip() == "":
        raise EvalError(f"ruta inválida en la suite: {value!r}")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else (base / candidate)


def _parse_candidate(name: str, raw: Any, base: Path) -> CandidateSpec:
    if isinstance(raw, str):
        return CandidateSpec(path=_resolve(base, raw))
    if not isinstance(raw, dict):
        raise EvalError(f"candidato '{name}': se esperaba ruta o configuración")

    path = raw.get("path")
    if path is None:
        raise EvalError(f"candidato '{name}': falta 'path'")
    model = raw.get("model")
    if model is not None and not isinstance(model, dict):
        raise EvalError(f"candidato '{name}': 'model' debe ser un objeto")
    gate = raw.get("gate", True)
    if not isinstance(gate, bool):
        raise EvalError(f"candidato '{name}': 'gate' debe ser booleano")
    return CandidateSpec(path=_resolve(base, path), model=model, gate=gate)


def load_suite(path: str | Path) -> SuiteSpec:
    """Carga y valida una suite declarativa."""
    suite_path = Path(path)
    data = _read_mapping(suite_path)
    base = suite_path.parent

    name = data.get("suite") or suite_path.stem
    if not isinstance(name, str) or not name.strip():
        raise EvalError(f"{suite_path}: 'suite' debe ser texto")

    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, dict) or not raw_tasks:
        raise EvalError(f"{suite_path}: 'tasks' debe declarar al menos una tarea")

    default_baseline = data.get("baseline")

    tasks: dict[str, TaskSpec] = {}
    for task_name, raw_task in raw_tasks.items():
        if task_name not in RUNNERS:
            raise EvalError(
                f"{suite_path}: tarea desconocida '{task_name}' (válidas: {', '.join(TASKS)})"
            )
        if not isinstance(raw_task, dict):
            raise EvalError(f"{suite_path}: tarea '{task_name}' inválida")

        golden = raw_task.get("golden")
        if golden is None:
            raise EvalError(f"{suite_path}: tarea '{task_name}' sin 'golden'")

        raw_candidates = raw_task.get("candidates")
        if not isinstance(raw_candidates, dict) or not raw_candidates:
            raise EvalError(f"{suite_path}: tarea '{task_name}' sin candidatos")

        candidates = {
            candidate_name: _parse_candidate(candidate_name, entry, base)
            for candidate_name, entry in raw_candidates.items()
        }

        baseline = raw_task.get("baseline", default_baseline)
        if baseline is not None and baseline not in candidates:
            raise EvalError(
                f"{suite_path}: baseline '{baseline}' no está entre los candidatos de '{task_name}'"
            )

        tasks[task_name] = TaskSpec(
            golden=_resolve(base, golden),
            candidates=candidates,
            baseline=baseline,
        )

    dataset_revision = data.get("dataset_revision")
    if dataset_revision is not None and not isinstance(dataset_revision, str):
        raise EvalError(f"{suite_path}: 'dataset_revision' debe ser texto")

    return SuiteSpec(
        name=name,
        dataset_revision=dataset_revision,
        tasks=tasks,
        raw=data,
    )


def _gate(task: str, metrics: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    if task == "fieldmap":
        return gates.fieldmap_gate(metrics)
    if task == "ocr":
        return gates.ocr_gate(metrics, baseline)
    return gates.asr_gate(metrics, baseline)


def evaluate_suite(suite_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Evalúa todas las tareas de una suite y escribe el informe."""
    spec = load_suite(suite_path)
    report_tasks: dict[str, Any] = {}

    for task_name, task in spec.tasks.items():
        golden, predictions = load_task(
            task.golden,
            {name: candidate.path for name, candidate in task.candidates.items()},
        )

        results = {
            name: RUNNERS[task_name](golden, predicted) for name, predicted in predictions.items()
        }
        baseline_metrics = results.get(task.baseline) if task.baseline else None

        candidates: dict[str, Any] = {}
        for name, metrics in results.items():
            model = task.candidates[name].model or {}
            metrics = dict(metrics)
            if model.get("bytes") is not None and "model_bytes" not in metrics:
                metrics["model_bytes"] = model["bytes"]
            if model.get("version") is not None:
                metrics.setdefault("model_version", model["version"])

            is_baseline = name == task.baseline
            gate_enabled = task.candidates[name].gate and not is_baseline
            gate_result = _gate(
                task_name,
                metrics,
                None if is_baseline else baseline_metrics,
            )
            candidates[name] = {
                "model": task.candidates[name].model,
                "metrics": metrics,
                "baseline": is_baseline,
                "gate_enabled": gate_enabled,
                "gate": gate_result,
            }

        report_tasks[task_name] = {
            "golden": str(task.golden),
            "baseline": task.baseline,
            "candidates": candidates,
        }

    report = build_report(
        suite=spec.name,
        dataset_revision=spec.dataset_revision,
        tasks=report_tasks,
        provenance=build_run(
            {"suite": spec.name, "tasks": list(spec.tasks)},
            dataset_revision=spec.dataset_revision,
            notes=f"suite de evaluación {suite_path}",
        ),
    )
    write_report(out_dir, report)
    return report
