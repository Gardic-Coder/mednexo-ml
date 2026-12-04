"""Spike de arquitectura del extractor de campos (#60.2).

Compara, con el mismo dataset y el mismo encoder, dos familias:

- ``biencoder``: estilo GLiNER, una pasada de texto y etiquetas cacheadas.
- ``qa``: cross-encoder por campo, ``prompt + texto`` con cabezas de inicio/fin.

Escribe un informe JSON con métricas del arnés #63, tamaño del artefacto y
latencia en CPU. No es el entrenamiento final (#60.3).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from mednexo_ml.eval.runners.fieldmap import evaluate as evaluate_fieldmap
from mednexo_ml.fieldmap.data import Document, dataset_stats, load_documents
from mednexo_ml.fieldmap.models import (
    EncoderBundle,
    QACrossEncoder,
    SpanBiEncoder,
    char_span_to_tokens,
    count_parameters,
    greedy_spans,
    mean_pool,
)

SEPARATOR = "\n"


@dataclass
class SpikeConfig:
    encoder: str = "PlanTL-GOB-ES/bsc-bio-ehr-es"
    epochs: int = 2
    batch_docs: int = 8
    batch_qa: int = 16
    lr_encoder: float = 3e-5
    lr_head: float = 1e-3
    max_length: int = 320
    max_width: int = 10
    positive_weight: float = 50.0
    seed: int = 67
    limit_train: int | None = None
    limit_valid: int | None = None
    require_gpu: bool = False
    candidates: tuple[str, ...] = ("biencoder", "qa")


@dataclass
class CandidateResult:
    name: str
    metrics: dict[str, Any]
    parameters: int
    train_seconds: float
    latency: dict[str, float]
    threshold: float
    extra: dict[str, Any] = field(default_factory=dict)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def golden_rows(documents: list[Document]) -> list[dict[str, Any]]:
    """Formato ``golden.jsonl`` del arnés #63."""
    rows = []
    for document in documents:
        fields = {}
        for task in document.tasks:
            fields[task.field_id] = {
                "value": task.value,
                "span": [task.start, task.end] if task.start is not None else None,
            }
        rows.append({"id": document.id, "text": document.text, "fields": fields})
    return rows


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(ratio * len(ordered)) - 1))
    return float(ordered[index])


# --------------------------------------------------------------------------- #
# Bi-encoder
# --------------------------------------------------------------------------- #


class _BiDataset(Dataset):
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, index: int) -> Document:
        return self.documents[index]


def _bi_collate(
    bundle: EncoderBundle, documents: list[Document], max_length: int, max_width: int
) -> dict[str, torch.Tensor]:
    texts = [document.text for document in documents]
    text_batch = bundle.tokenize(texts, max_length=max_length)
    label_texts: list[str] = []
    offsets: list[int] = []
    for document in documents:
        offsets.append(len(label_texts))
        label_texts.extend(task.prompt_text for task in document.tasks)
    label_batch = bundle.tokenize(label_texts, max_length=64)
    batch_size = len(documents)
    labels_max = max(len(document.tasks) for document in documents)
    tokens = text_batch.input_ids.shape[1]
    targets = torch.zeros((batch_size, labels_max, max_width, tokens))
    label_valid = torch.zeros((batch_size, labels_max), dtype=torch.bool)

    for doc_index, document in enumerate(documents):
        for task_index, task in enumerate(document.tasks):
            label_valid[doc_index, task_index] = True
            if task.start is None or task.end is None:
                continue
            span = char_span_to_tokens(text_batch.offsets[doc_index], task.start, task.end)
            if span is None:
                continue
            start, end = span
            width = end - start
            if width >= max_width or start >= tokens:
                continue
            targets[doc_index, task_index, width, start] = 1.0

    # Padding de etiquetas: se repiten las últimas para completar el tensor.
    total_labels = len(label_texts)
    padded_labels = labels_max * len(documents) - total_labels
    label_ids = label_batch.input_ids
    label_mask = label_batch.attention_mask
    if padded_labels:
        label_ids = torch.cat([label_ids, label_ids[-1:].repeat(padded_labels, 1)], dim=0)
        label_mask = torch.cat(
            [label_mask, torch.zeros((padded_labels, label_mask.shape[1]), dtype=label_mask.dtype)],
            dim=0,
        )
    label_ids = label_ids.view(len(documents), labels_max, -1)
    label_mask = label_mask.view(len(documents), labels_max, -1)

    return {
        "text_ids": text_batch.input_ids,
        "text_mask": text_batch.attention_mask,
        "label_ids": label_ids,
        "label_mask": label_mask,
        "targets": targets,
        "label_valid": label_valid,
    }


def train_biencoder(
    bundle: EncoderBundle, train_docs: list[Document], cfg: SpikeConfig, device: torch.device
) -> SpanBiEncoder:
    model = SpanBiEncoder(bundle.encoder, bundle.hidden, max_width=cfg.max_width).to(device)
    head_parameters = [
        parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg.lr_encoder},
            {"params": head_parameters, "lr": cfg.lr_head},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loader = DataLoader(
        _BiDataset(train_docs),
        batch_size=cfg.batch_docs,
        shuffle=True,
        collate_fn=lambda batch: _bi_collate(bundle, batch, cfg.max_length, cfg.max_width),
    )
    model.train()
    for epoch in range(cfg.epochs):
        total = 0.0
        steps = 0
        for batch in loader:
            text_ids = batch["text_ids"].to(device)
            text_mask = batch["text_mask"].to(device)
            label_ids = batch["label_ids"].to(device)
            label_mask = batch["label_mask"].to(device)
            targets = batch["targets"].to(device)
            valid = batch["label_valid"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                text_hidden = model.encode(text_ids, text_mask)
                label_hidden = model.encode(
                    label_ids.view(-1, label_ids.shape[-1]),
                    label_mask.view(-1, label_mask.shape[-1]),
                )
                flat_mask = label_mask.view(-1, label_mask.shape[-1])
                pooled = mean_pool(label_hidden, flat_mask).view(
                    label_ids.shape[0], label_ids.shape[1], -1
                )
                scores = model.span_scores(text_hidden, pooled, text_mask)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    scores.float()[valid],
                    targets[valid],
                    pos_weight=torch.tensor(cfg.positive_weight, device=device),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.item())
            steps += 1
        print(
            f"  biencoder epoch {epoch + 1}/{cfg.epochs} loss={total / max(steps, 1):.4f}",
            flush=True,
        )
    return model


@torch.no_grad()
def predict_biencoder(
    model: SpanBiEncoder,
    bundle: EncoderBundle,
    documents: list[Document],
    *,
    max_length: int,
    threshold: float,
) -> tuple[dict[str, dict[str, Any]], list[float]]:
    device = next(model.parameters()).device
    model.eval()
    predictions: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    for document in documents:
        start_time = time.perf_counter()
        text_batch = bundle.tokenize([document.text], max_length=max_length)
        label_texts = [task.prompt_text for task in document.tasks]
        label_batch = bundle.tokenize(label_texts, max_length=48)
        scores = model.predict(
            text_batch.input_ids.to(device),
            text_batch.attention_mask.to(device),
            label_batch.input_ids.to(device),
            label_batch.attention_mask.to(device),
        )
        spans = greedy_spans(scores.cpu(), threshold=threshold)[0]
        fields: dict[str, Any] = {}
        offsets = text_batch.offsets[0]
        for label, start_token, end_token, score in spans:
            if label >= len(document.tasks):
                continue
            task = document.tasks[label]
            if start_token >= len(offsets) or end_token >= len(offsets):
                continue
            char_start = offsets[start_token][0]
            char_end = offsets[end_token][1]
            value = document.text[char_start:char_end]
            if not value.strip():
                continue
            current = fields.get(task.field_id)
            if current is None or score > current["confidence"]:
                fields[task.field_id] = {
                    "value": value,
                    "span": [char_start, char_end],
                    "confidence": round(score, 4),
                }
        latencies.append((time.perf_counter() - start_time) * 1000)
        predictions[document.id] = {"fields": fields}
    for document, latency in zip(documents, latencies, strict=True):
        predictions[document.id]["latency_ms"] = latency
    return predictions, latencies


# --------------------------------------------------------------------------- #
# QA cross-encoder
# --------------------------------------------------------------------------- #


class _QADataset(Dataset):
    def __init__(self, documents: list[Document]) -> None:
        self.rows: list[tuple[Document, int]] = [
            (document, index) for document in documents for index in range(len(document.tasks))
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Document, int]:
        return self.rows[index]


def _qa_encode(
    bundle: EncoderBundle,
    document: Document,
    task_index: int,
    max_length: int,
) -> tuple[list[int], list[int], list[int], int, int, list[tuple[int, int]]]:
    task = document.tasks[task_index]
    prompt = task.prompt_text
    combined = f"{prompt}{SEPARATOR}{document.text}"
    encoded = bundle.tokenizer(
        combined,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
    answer_from = len(prompt) + len(SEPARATOR)
    answer_mask = [1 if start >= answer_from and end > start else 0 for start, end in offsets]
    # El índice 0 (CLS) es la respuesta "campo vacío".
    answer_mask[0] = 1
    start_target = end_target = 0
    if task.start is not None and task.end is not None:
        span = char_span_to_tokens(offsets, task.start + answer_from, task.end + answer_from)
        if span is not None and answer_mask[span[0]]:
            start_target, end_target = span
        else:
            start_target = end_target = -100
    return (
        encoded["input_ids"],
        encoded["attention_mask"],
        answer_mask,
        start_target,
        end_target,
        offsets,
    )


def _qa_collate(
    bundle: EncoderBundle, rows: list[tuple[Document, int]], max_length: int
) -> dict[str, torch.Tensor]:
    input_ids, attention, masks, starts, ends = [], [], [], [], []
    for document, task_index in rows:
        ids, mask, answer_mask, start, end, _offsets = _qa_encode(
            bundle, document, task_index, max_length
        )
        input_ids.append(ids)
        attention.append(mask)
        masks.append(answer_mask)
        starts.append(start)
        ends.append(end)
    pad_id = bundle.tokenizer.pad_token_id or 1
    length = max(len(row) for row in input_ids)
    padded_ids, padded_attention, padded_masks = [], [], []
    for ids, mask, answer_mask in zip(input_ids, attention, masks, strict=True):
        padding = length - len(ids)
        padded_ids.append(ids + [pad_id] * padding)
        padded_attention.append(mask + [0] * padding)
        padded_masks.append(answer_mask + [0] * padding)
    return {
        "input_ids": torch.tensor(padded_ids),
        "attention_mask": torch.tensor(padded_attention),
        "answer_mask": torch.tensor(padded_masks),
        "starts": torch.tensor(starts),
        "ends": torch.tensor(ends),
    }


def train_qa(
    bundle: EncoderBundle, train_docs: list[Document], cfg: SpikeConfig, device: torch.device
) -> QACrossEncoder:
    model = QACrossEncoder(bundle.encoder, bundle.hidden).to(device)
    head_parameters = [
        parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg.lr_encoder},
            {"params": head_parameters, "lr": cfg.lr_head},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loader = DataLoader(
        _QADataset(train_docs),
        batch_size=cfg.batch_qa,
        shuffle=True,
        collate_fn=lambda batch: _qa_collate(bundle, batch, cfg.max_length),
    )
    model.train()
    for epoch in range(cfg.epochs):
        total = 0.0
        steps = 0
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention = batch["attention_mask"].to(device)
            answer_mask = batch["answer_mask"].to(device)
            starts = batch["starts"].to(device)
            ends = batch["ends"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                start_logits, end_logits = model(input_ids, attention, answer_mask)
                loss = torch.nn.functional.cross_entropy(start_logits, starts)
                loss = loss + torch.nn.functional.cross_entropy(end_logits, ends)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.item())
            steps += 1
        print(f"  qa epoch {epoch + 1}/{cfg.epochs} loss={total / max(steps, 1):.4f}", flush=True)
    return model


@torch.no_grad()
def predict_qa(
    model: QACrossEncoder,
    bundle: EncoderBundle,
    documents: list[Document],
    *,
    max_length: int,
    threshold: float,
) -> tuple[dict[str, dict[str, Any]], list[float]]:
    device = next(model.parameters()).device
    model.eval()
    predictions: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    for document in documents:
        start_time = time.perf_counter()
        fields: dict[str, Any] = {}
        for index, task in enumerate(document.tasks):
            ids, mask, answer_mask, _, _, offsets = _qa_encode(bundle, document, index, max_length)
            input_ids = torch.tensor([ids], device=device)
            attention = torch.tensor([mask], device=device)
            answers = torch.tensor([answer_mask], device=device)
            start_logits, end_logits = model.predict(input_ids, attention, answers)
            start_probs = torch.softmax(start_logits, dim=-1)[0]
            end_probs = torch.softmax(end_logits, dim=-1)[0]
            best = (0.0, 0, 0)
            for start in range(len(ids)):
                if not answer_mask[start]:
                    continue
                for end in range(start, min(start + 30, len(ids))):
                    if not answer_mask[end]:
                        continue
                    score = float(start_probs[start] * end_probs[end])
                    if score > best[0]:
                        best = (score, start, end)
            if best[0] < threshold or best[1] == 0:
                continue
            _, start, end = best
            char_start = offsets[start][0]
            char_end = offsets[end][1]
            value = document.text[char_start:char_end]
            if not value.strip():
                continue
            fields[task.field_id] = {
                "value": value,
                "span": [char_start, char_end],
                "confidence": round(best[0], 4),
            }
        latencies.append((time.perf_counter() - start_time) * 1000)
        predictions[document.id] = {"fields": fields, "latency_ms": latencies[-1]}
    return predictions, latencies


# --------------------------------------------------------------------------- #
# Evaluación y orquestación
# --------------------------------------------------------------------------- #


def tune_threshold(
    model: Any,
    bundle: EncoderBundle,
    documents: list[Document],
    predictor: Any,
    *,
    max_length: int,
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7),
    limit: int = 80,
) -> tuple[float, dict[str, Any]]:
    sample = documents[:limit]
    golden = golden_rows(sample)
    best = (-1.0, 0.5, {})
    for threshold in thresholds:
        predictions, _ = predictor(
            model, bundle, sample, max_length=max_length, threshold=threshold
        )
        metrics = evaluate_fieldmap(golden, predictions)
        f1 = float(metrics.get("f1", 0.0))
        if f1 > best[0]:
            best = (f1, threshold, metrics)
    return best[1], best[2]


class _BiExportWrapper(torch.nn.Module):
    """Envoltorio de exportación: texto (B=1) + etiquetas (L)."""

    def __init__(self, model: SpanBiEncoder) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        label_ids: torch.Tensor,
        label_mask: torch.Tensor,
    ) -> torch.Tensor:
        text_hidden = self.model.encode(text_ids, text_mask)
        label_hidden = self.model.encode(label_ids, label_mask)
        weights = label_mask.unsqueeze(-1).to(label_hidden.dtype)
        pooled = (label_hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-6)
        return self.model.span_scores(text_hidden, pooled.unsqueeze(0), text_mask)


def export_biencoder_onnx(
    model: SpanBiEncoder, bundle: EncoderBundle, path: Path, *, max_length: int
) -> Path:
    """Exporta el bi-encoder con etiquetas y texto de longitud dinámica."""
    model.eval()
    device = next(model.parameters()).device
    wrapper = _BiExportWrapper(model)
    text = bundle.tokenize(["Paciente de prueba."], max_length=max_length)
    labels = bundle.tokenize(["Paciente — nombre completo. Tipo: texto."], max_length=48)
    target = path
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (
            text.input_ids.to(device),
            text.attention_mask.to(device),
            labels.input_ids.to(device),
            labels.attention_mask.to(device),
        ),
        str(target),
        input_names=["text_ids", "text_mask", "label_ids", "label_mask"],
        output_names=["scores"],
        dynamic_axes={
            "text_ids": {0: "batch", 1: "tokens"},
            "text_mask": {0: "batch", 1: "tokens"},
            "label_ids": {0: "labels", 1: "label_tokens"},
            "label_mask": {0: "labels", 1: "label_tokens"},
            "scores": {0: "batch", 1: "labels", 2: "widths", 3: "tokens"},
        },
        opset_version=17,
    )
    return target


def quantize_int8(source: Path, target: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)
    return target


def run_spike(
    shards: Path,
    out: Path,
    cfg: SpikeConfig,
    *,
    splits: tuple[str, str] = ("train", "valid"),
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    device = _device()
    if cfg.require_gpu and device.type != "cuda":
        raise RuntimeError("este spike necesita GPU; cambia el entorno de Colab a T4")
    print(f"device={device} encoder={cfg.encoder}", flush=True)
    train_docs = load_documents(
        shards, splits=[splits[0]], augment=True, seed=cfg.seed, limit=cfg.limit_train
    )
    valid_docs = load_documents(
        shards,
        splits=[splits[1]],
        augment=False,
        seed=cfg.seed,
        limit=cfg.limit_valid,
    )
    print(
        json.dumps(
            {"train": dataset_stats(train_docs), "valid": dataset_stats(valid_docs)},
            ensure_ascii=False,
        ),
        flush=True,
    )
    out.mkdir(parents=True, exist_ok=True)
    golden = golden_rows(valid_docs)
    (out / "golden.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in golden) + "\n",
        encoding="utf-8",
    )

    bundle = EncoderBundle.load(cfg.encoder)
    results: list[CandidateResult] = []

    if "biencoder" in cfg.candidates:
        bundle = EncoderBundle.load(cfg.encoder)
        started = time.perf_counter()
        model = train_biencoder(bundle, train_docs, cfg, device)
        train_seconds = time.perf_counter() - started
        threshold, metrics = tune_threshold(
            model,
            bundle,
            valid_docs,
            predict_biencoder,
            max_length=cfg.max_length,
            thresholds=(0.2, 0.3, 0.4, 0.5, 0.7, 0.9),
        )
        predictions, latencies = predict_biencoder(
            model, bundle, valid_docs, max_length=cfg.max_length, threshold=threshold
        )
        predictions_path = out / "predictions-biencoder.jsonl"
        predictions_path.write_text(
            "\n".join(
                json.dumps({"id": key, **value}, ensure_ascii=False)
                for key, value in predictions.items()
            )
            + "\n",
            encoding="utf-8",
        )
        onnx_path = export_biencoder_onnx(
            model, bundle, out / "biencoder.onnx", max_length=cfg.max_length
        )
        results.append(
            CandidateResult(
                name="biencoder",
                metrics=metrics,
                parameters=count_parameters(model),
                train_seconds=train_seconds,
                latency={
                    "p50_ms": _percentile(latencies, 0.50),
                    "p95_ms": _percentile(latencies, 0.95),
                },
                threshold=threshold,
                extra={"onnx_bytes": onnx_path.stat().st_size},
            )
        )

    if "qa" in cfg.candidates:
        bundle = EncoderBundle.load(cfg.encoder)
        started = time.perf_counter()
        model = train_qa(bundle, train_docs, cfg, device)
        train_seconds = time.perf_counter() - started
        threshold, metrics = tune_threshold(
            model,
            bundle,
            valid_docs,
            predict_qa,
            max_length=cfg.max_length,
            thresholds=(1e-6, 1e-5, 1e-4, 1e-3),
        )
        predictions, latencies = predict_qa(
            model, bundle, valid_docs, max_length=cfg.max_length, threshold=threshold
        )
        predictions_path = out / "predictions-qa.jsonl"
        predictions_path.write_text(
            "\n".join(
                json.dumps({"id": key, **value}, ensure_ascii=False)
                for key, value in predictions.items()
            )
            + "\n",
            encoding="utf-8",
        )
        results.append(
            CandidateResult(
                name="qa",
                metrics=metrics,
                parameters=count_parameters(model),
                train_seconds=train_seconds,
                latency={
                    "p50_ms": _percentile(latencies, 0.50),
                    "p95_ms": _percentile(latencies, 0.95),
                },
                threshold=threshold,
            )
        )

    report = {
        "encoder": cfg.encoder,
        "device": str(device),
        "config": {
            "epochs": cfg.epochs,
            "batch_docs": cfg.batch_docs,
            "batch_qa": cfg.batch_qa,
            "max_length": cfg.max_length,
            "max_width": cfg.max_width,
            "lr_encoder": cfg.lr_encoder,
            "lr_head": cfg.lr_head,
            "seed": cfg.seed,
            "limit_train": cfg.limit_train,
            "limit_valid": cfg.limit_valid,
        },
        "candidates": [
            {
                "name": result.name,
                "parameters": result.parameters,
                "int8_mb_estimate": round(result.parameters / 1024 / 1024, 1),
                "train_seconds": round(result.train_seconds, 1),
                "threshold": result.threshold,
                "latency": result.latency,
                "metrics": result.metrics,
                **result.extra,
            }
            for result in results
        ],
    }
    (out / "spike_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report
