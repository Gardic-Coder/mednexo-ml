"""Arquitecturas candidatas del extractor schema-aware (#60.2).

Solo se importan en entornos con ``torch`` y ``transformers`` (Colab o GPU
local). El paquete base del repo no depende de ellos.

Dos familias:

- ``SpanBiEncoder``: estilo GLiNER. Una pasada de texto y una pasada de
  etiquetas (cacheable por plantilla). Es la candidata a producción.
- ``QACrossEncoder``: estilo SQuAD. Una pasada por campo; más precisa en
  teoría, más lenta por construcción.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

try:  # pragma: no cover - depende del extra train
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("falta 'torch'. Instala con: pip install -e '.[train]'") from exc


@dataclass(frozen=True)
class Tokenized:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    offsets: list[list[tuple[int, int]]]


@dataclass
class EncoderBundle:
    """Encoder compartido y su tokenizer."""

    name: str
    tokenizer: Any
    encoder: nn.Module
    hidden: int

    @classmethod
    def load(cls, name: str) -> EncoderBundle:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
        encoder = AutoModel.from_pretrained(name)
        return cls(
            name=name, tokenizer=tokenizer, encoder=encoder, hidden=encoder.config.hidden_size
        )

    def tokenize(self, texts: list[str], max_length: int) -> Tokenized:
        batch = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = [
            [(int(start), int(end)) for start, end in row]
            for row in batch.pop("offset_mapping").tolist()
        ]
        return Tokenized(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            offsets=offsets,
        )


def char_span_to_tokens(
    offsets: list[tuple[int, int]], start: int, end: int
) -> tuple[int, int] | None:
    """Traduce un span de caracteres a índices de token inclusivos."""
    first: int | None = None
    last: int | None = None
    for index, (token_start, token_end) in enumerate(offsets):
        if token_start == token_end:
            continue
        if first is None and token_end > start:
            first = index
        if token_start < end:
            last = index
        elif first is not None:
            break
    if first is None or last is None or last < first:
        return None
    return first, last


class SpanBiEncoder(nn.Module):
    """Puntuador de spans condicionado por la descripción del campo."""

    def __init__(
        self,
        encoder: nn.Module,
        hidden: int,
        *,
        projection: int = 256,
        max_width: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.max_width = max_width
        self.text_projection = nn.Linear(hidden, projection)
        self.label_projection = nn.Linear(hidden, projection)
        self.span_mlp = nn.Sequential(
            nn.Linear(projection * 3, projection),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection, projection),
        )
        self.dropout = nn.Dropout(dropout)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state

    def span_scores(
        self, text_hidden: torch.Tensor, label_hidden: torch.Tensor, text_mask: torch.Tensor
    ) -> torch.Tensor:
        """Devuelve ``(batch, labels, widths, starts)`` con logits por span."""
        batch, tokens, _ = text_hidden.shape
        width_max = min(self.max_width, tokens)
        hidden = self.text_projection(text_hidden)

        starts = hidden.unsqueeze(2)  # (B, T, 1, d)
        offsets = torch.arange(width_max, device=hidden.device).view(1, 1, width_max)
        positions = torch.arange(tokens, device=hidden.device).view(1, tokens, 1) + offsets
        inside = positions < tokens
        ends = hidden.gather(
            1, positions.clamp(max=tokens - 1).reshape(1, -1, 1).expand(batch, -1, hidden.shape[-1])
        ).view(batch, tokens, width_max, hidden.shape[-1])

        features = torch.cat([starts.expand_as(ends), ends, starts.expand_as(ends) * ends], dim=-1)
        span_vectors = self.span_mlp(features)  # (B, T, W, d)
        labels = self.label_projection(label_hidden)  # (B, L, d)
        scores = torch.einsum("btwd,bld->bltw", span_vectors, labels) / math.sqrt(
            span_vectors.shape[-1]
        )

        valid = inside & text_mask.bool().unsqueeze(-1)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e4)
        return scores.permute(0, 1, 3, 2)

    def forward(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        label_ids: torch.Tensor,
        label_mask: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        text_hidden = self.encode(text_ids, text_mask)
        flat_ids = label_ids.view(-1, label_ids.shape[-1])
        flat_mask = label_mask.view(-1, label_mask.shape[-1])
        label_hidden = self.encode(flat_ids, flat_mask)
        pooled = mean_pool(label_hidden, flat_mask).view(label_ids.shape[0], label_ids.shape[1], -1)
        scores = self.span_scores(text_hidden, pooled, text_mask)
        return torch.nn.functional.binary_cross_entropy_with_logits(scores, targets)

    @torch.no_grad()
    def predict(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        label_ids: torch.Tensor,
        label_mask: torch.Tensor,
    ) -> torch.Tensor:
        text_hidden = self.encode(text_ids, text_mask)
        label_hidden = self.encode(label_ids, label_mask)
        pooled = mean_pool(label_hidden, label_mask)
        return self.span_scores(text_hidden, pooled.unsqueeze(0), text_mask)


class QACrossEncoder(nn.Module):
    """Cross-encoder tipo SQuAD: prompt + texto → inicio y fin."""

    def __init__(self, encoder: nn.Module, hidden: int, *, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        self.qa_outputs = nn.Linear(hidden, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        answer_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits = self.qa_outputs(self.dropout(hidden))
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)
        # El prompt no puede ser respuesta: se enmascara con -1e4.
        mask = answer_mask.bool()
        start_logits = start_logits.masked_fill(~mask, -1e4)
        end_logits = end_logits.masked_fill(~mask, -1e4)
        return start_logits, end_logits

    @torch.no_grad()
    def predict(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, answer_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(input_ids, attention_mask, answer_mask)


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-6)


def count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def greedy_spans(
    scores: torch.Tensor, threshold: float = 0.5, max_candidates: int = 5
) -> list[list[tuple[int, int, int, float]]]:
    """Extrae spans por etiqueta resolviendo solapamientos por puntuación.

    Devuelve, por documento, una lista de ``(label, start, end, score)`` con
    índices de token inclusivos.
    """
    probabilities = torch.sigmoid(scores)
    batch, labels, widths, tokens = probabilities.shape
    output: list[list[tuple[int, int, int, float]]] = []
    for index in range(batch):
        candidates: list[tuple[float, int, int, int]] = []
        for label in range(labels):
            for width in range(widths):
                row = probabilities[index, label, width]
                top = torch.topk(row, k=min(max_candidates, row.numel()))
                for score, start in zip(top.values.tolist(), top.indices.tolist(), strict=True):
                    if score < threshold:
                        continue
                    candidates.append((score, label, start, start + width))
        candidates.sort(reverse=True)
        chosen: list[tuple[int, int, int, float]] = []
        used_per_label: dict[int, list[tuple[int, int]]] = {}
        for score, label, start, end in candidates:
            if any(
                start <= used_end and end >= used_start
                for used_start, used_end in used_per_label.get(label, [])
            ):
                continue
            used_per_label.setdefault(label, []).append((start, end))
            chosen.append((label, start, end, float(score)))
        output.append(chosen)
    return output
