"""Fase 3 (#222): curación Batch/Async con OpenRouter y metadatos JSON validados."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import jsonschema

from mednexo_ml.hashing import sha256_file

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Tarifas de referencia (USD por 1M tokens) usadas en --dry-run si no se consulta la API.
KNOWN_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "deepseek/deepseek-v4.1-flash-1017": (0.020, 0.200),
    "deepseek/deepseek-v4.1-flash-1017:batch": (0.035, 0.149),
    "anthropic/claude-haiku-5.5": (0.100, 0.500),
    "anthropic/claude-haiku-5.5:batch": (0.050, 0.250),
    "openai/gpt-6-luna": (0.100, 0.500),
    "openai/gpt-6-luna:batch": (0.050, 0.250),
    "openai/gpt-4o-mini": (0.150, 0.600),
    "openai/gpt-4o-mini:batch": (0.075, 0.300),
}

_SCHEMA_PATH = Path(__file__).with_name("curate_schema.json")
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

SYSTEM_PROMPT = """Eres un curador médico experto construyendo metadatos estructurados para un RAG clínico en español.
Recibirás una lista JSON de fragmentos (chunks) de libros y guías médicas públicas/autorizadas (NUNCA datos de pacientes).

Responde ÚNICAMENTE con un objeto JSON válido con la clave "items", que contenga exactamente un objeto por cada chunk recibido (mismo "chunk_id"), siguiendo este esquema estricto:
{
  "items": [
    {
      "chunk_id": "<id exacto recibido>",
      "quality": "keep" | "fix" | "drop",
      "drop_reason": null | "<motivo breve si quality=drop>",
      "specialty": "<especialidad en minúsculas sin acentos, ej: medicina_interna, cardiologia, infectologia, urgencias_trauma, semiologia, pediatria, ginecologia_obstetricia, farmacologia, salud_publica, neurologia, neumologia, gastroenterologia, endocrinologia, nefrologia, hematologia, general>",
      "pathology": ["<patología o síndrome principal en español>"],
      "content_type": "diagnostico" | "tratamiento" | "semiologia" | "fisiopatologia" | "prevencion" | "protocolo_urgencia" | "farmacologia" | "epidemiologia" | "referencia",
      "entities": ["<fármacos, signos, pruebas o agentes clave, máx 8>"],
      "summary": "<resumen clínico de 1 oración en español, <=180 caracteres>",
      "clean_text": null
    }
  ]
}

Reglas críticas:
1. Usa "keep" por defecto y deja "clean_text": null (conserva el texto original para citas médicas fieles).
2. Usa "fix" y provee "clean_text" SOLO si el texto tiene corrupción severa de extracción (palabras pegadas/rotas ilegibles), SIN alterar jamás dosis, cifras ni unidades.
3. Usa "drop" SOLO para ruido puro (portadas, créditos, listas de autores, índices residuales sin valor clínico).
4. Nunca inventes información fuera del fragmento. No incluyas texto fuera del JSON."""


class CurationError(RuntimeError):
    """Error durante la curación con OpenRouter."""


def load_curate_schema() -> dict[str, Any]:
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


_ALLOWED_ITEM_KEYS = frozenset(
    {
        "chunk_id",
        "quality",
        "drop_reason",
        "specialty",
        "pathology",
        "content_type",
        "entities",
        "summary",
        "clean_text",
    }
)


def sanitize_curated_item(item: dict[str, Any]) -> dict[str, Any]:
    """Elimina claves vacías o inesperadas antes de validar contra el JSON Schema."""
    return {k: v for k, v in item.items() if k in _ALLOWED_ITEM_KEYS}


def validate_curated_item(item: dict[str, Any], schema: dict[str, Any] | None = None) -> None:
    target_schema = schema or load_curate_schema()
    jsonschema.validate(instance=item, schema=target_schema)


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extrae un objeto JSON incluso si el modelo lo envolvió en bloques ```json."""
    cleaned = _JSON_FENCE_RE.sub("", raw_text.strip()).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("La respuesta JSON debe ser un objeto con clave 'items'.")
    return data


def build_curation_messages(batch_chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    payload = [
        {
            "chunk_id": c["chunk_id"],
            "source_file": c["source_file"],
            "section": c["section"],
            "text": c["text"],
        }
        for c in batch_chunks
    ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def estimate_curation_cost(
    chunks: list[dict[str, Any]],
    *,
    model: str,
    chunks_per_request: int = 5,
    pricing_per_m: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Estima tokens de entrada/salida y coste en USD antes de llamar a OpenRouter."""
    in_price, out_price = pricing_per_m or KNOWN_PRICING_PER_M.get(model, (0.10, 0.50))
    num_chunks = len(chunks)
    num_requests = (num_chunks + chunks_per_request - 1) // chunks_per_request if num_chunks else 0
    chunk_tokens = sum(int(c.get("token_count", 250)) for c in chunks)
    prompt_overhead = num_requests * 280
    est_input_tokens = chunk_tokens + prompt_overhead
    est_output_tokens = num_chunks * 115
    est_cost_usd = (est_input_tokens / 1e6) * in_price + (est_output_tokens / 1e6) * out_price

    return {
        "model": model,
        "chunks": num_chunks,
        "requests": num_requests,
        "price_in_per_m": in_price,
        "price_out_per_m": out_price,
        "estimated_input_tokens": est_input_tokens,
        "estimated_output_tokens": est_output_tokens,
        "estimated_cost_usd": round(est_cost_usd, 4),
    }


def _compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = KNOWN_PRICING_PER_M.get(model, (0.10, 0.50))
    return (prompt_tokens / 1e6) * in_price + (completion_tokens / 1e6) * out_price


class OpenRouterClient:
    """Cliente mínimo para OpenRouter (Chat Completions Async y Batch API)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        timeout: float = 90.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise CurationError("Falta OPENROUTER_API_KEY en .env o en el entorno.")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/Gardic-Coder/mednexo-ml",
            "X-Title": "MedNexo RAG Curation",
        }

    async def complete_async(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 3072,
        max_retries: int = 3,
        disable_reasoning: bool = True,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        import httpx

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if disable_reasoning:
            body["reasoning"] = {"effort": "none"}
        url = f"{self.base_url}/chat/completions"

        async def _send(client: httpx.AsyncClient) -> dict[str, Any]:
            last_exc: Exception | None = None
            for attempt in range(max_retries):
                started = time.monotonic()
                try:
                    resp = await client.post(url, headers=self._headers(), json=body)
                    elapsed = time.monotonic() - started
                    if resp.status_code in (429, 500, 502, 503, 504):
                        last_exc = CurationError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                        await asyncio.sleep(min(2**attempt, 8))
                        continue
                    if resp.status_code >= 400:
                        raise CurationError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    usage = data.get("usage", {})
                    prompt_toks = int(usage.get("prompt_tokens", 0))
                    comp_toks = int(usage.get("completion_tokens", 0))
                    cost = usage.get("cost")
                    cost_usd = (
                        float(cost)
                        if cost is not None
                        else _compute_cost_usd(model, prompt_toks, comp_toks)
                    )
                    return {
                        "content": content,
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "cost_usd": cost_usd,
                        "elapsed_seconds": round(elapsed, 3),
                    }
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    await asyncio.sleep(min(2**attempt, 8))
            raise CurationError(f"Falló tras {max_retries} reintentos: {last_exc}")

        if http_client is not None:
            return await _send(http_client)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            return await _send(client)

    def submit_batch(self, *, model: str, requests_payload: list[dict[str, Any]]) -> dict[str, Any]:
        import httpx

        url = f"{self.base_url}/batches"
        body = {
            "endpoint": "/v1/chat/completions",
            "model": model,
            "requests": requests_payload,
        }
        resp = httpx.post(url, headers=self._headers(), json=body, timeout=self.timeout)
        if resp.status_code not in (200, 201, 202):
            raise CurationError(f"Error al enviar batch ({resp.status_code}): {resp.text[:300]}")
        return resp.json()

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        import httpx

        url = f"{self.base_url}/batches/{batch_id}"
        resp = httpx.get(url, headers=self._headers(), timeout=self.timeout)
        if resp.status_code >= 400:
            raise CurationError(
                f"Error al consultar batch {batch_id} ({resp.status_code}): {resp.text[:300]}"
            )
        return resp.json()


def _load_chunks(
    artifacts_dir: Path, target: str, limit: int | None = None
) -> list[dict[str, Any]]:
    chunks_dir = artifacts_dir / "02_chunks"
    filename = {
        "all": "chunks_all.jsonl",
        "movil+servidor": "chunks_movil_servidor.jsonl",
        "solo_servidor": "chunks_solo_servidor.jsonl",
    }.get(target)
    if filename is None:
        raise ValueError(f"Target inválido: {target}")
    path = chunks_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero la Fase 2 (chunk).")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _load_checkpoints(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    done: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done[row["chunk_id"]] = row
    return done


def _merge_curated_record(chunk: dict[str, Any], curated: dict[str, Any]) -> dict[str, Any]:
    merged = dict(chunk)
    if curated["quality"] == "fix" and curated.get("clean_text"):
        merged["text"] = curated["clean_text"]
        merged["text_fixed"] = True
    else:
        merged["text_fixed"] = False
    merged["quality"] = curated["quality"]
    merged["drop_reason"] = curated["drop_reason"]
    merged["metadata"] = {
        "specialty": curated["specialty"],
        "pathology": curated["pathology"],
        "content_type": curated["content_type"],
        "entities": curated["entities"],
        "summary": curated["summary"],
    }
    return merged


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _finalize_outputs(
    out_dir: Path,
    artifacts_dir: Path,
    chunks: list[dict[str, Any]],
    checkpoints: dict[str, dict[str, Any]],
    failed: list[dict[str, Any]],
    *,
    model: str,
    mode: str,
    target: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_cost_usd: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    curated_all: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for chunk in chunks:
        cid = chunk["chunk_id"]
        if cid not in checkpoints:
            continue
        rec = _merge_curated_record(chunk, checkpoints[cid])
        if rec["quality"] == "drop":
            dropped.append(rec)
        else:
            curated_all.append(rec)

    movil = [r for r in curated_all if r["target"] == "movil+servidor"]
    solo = [r for r in curated_all if r["target"] == "solo_servidor"]

    all_p = out_dir / "curated_all.jsonl"
    movil_p = out_dir / "curated_movil_servidor.jsonl"
    solo_p = out_dir / "curated_solo_servidor.jsonl"
    drop_p = out_dir / "dropped.jsonl"
    fail_p = out_dir / "failed_chunks.jsonl"

    _write_jsonl(all_p, curated_all)
    _write_jsonl(movil_p, movil)
    _write_jsonl(solo_p, solo)
    _write_jsonl(drop_p, dropped)
    _write_jsonl(fail_p, failed)

    report = {
        "schema": 1,
        "phase": "03_curated",
        "model": model,
        "mode": mode,
        "target": target,
        "totals": {
            "input_chunks": len(chunks),
            "curated_kept": sum(1 for r in curated_all if not r.get("text_fixed")),
            "curated_fixed": sum(1 for r in curated_all if r.get("text_fixed")),
            "dropped": len(dropped),
            "failed": len(failed),
            "movil_servidor": len(movil),
            "solo_servidor": len(solo),
        },
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_cost_usd": round(total_cost_usd, 6),
            "elapsed_seconds": round(elapsed_seconds, 2),
        },
    }
    report_p = out_dir / "curation_report.json"
    report_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    checksum_targets = [all_p, movil_p, solo_p, drop_p, report_p]
    lines = [
        f"{sha256_file(p)}  {p.relative_to(artifacts_dir).as_posix()}"
        for p in sorted(checksum_targets, key=lambda x: x.relative_to(artifacts_dir).as_posix())
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


async def _run_async_groups(
    groups: list[list[dict[str, Any]]],
    *,
    model: str,
    client: OpenRouterClient,
    schema: dict[str, Any],
    checkpoint_path: Path,
    concurrency: int,
    temperature: float,
    max_retries: int,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    try:
        import httpx
    except ImportError:
        httpx = None  # type: ignore[assignment]

    sem = asyncio.Semaphore(max(1, concurrency))
    new_curated: dict[str, dict[str, Any]] = {}
    failed: list[dict[str, Any]] = []
    stats = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "requests_ok": 0,
        "requests_failed": 0,
        "latencies": [],
    }
    lock = asyncio.Lock()

    async def process_group(http_client: Any, group: list[dict[str, Any]]) -> None:
        messages = build_curation_messages(group)
        expected_ids = {c["chunk_id"] for c in group}
        async with sem:
            last_error = ""
            for attempt in range(max(1, max_retries)):
                try:
                    res = await client.complete_async(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_retries=max_retries,
                        http_client=http_client,
                    )
                    payload = extract_json_payload(res["content"])
                    items = payload.get("items")
                    if not isinstance(items, list):
                        raise ValueError("Falta la lista 'items' en el JSON.")

                    valid_items: list[dict[str, Any]] = []
                    item_errors: dict[str, str] = {}
                    seen_ids: set[str] = set()
                    for raw_item in items:
                        if not isinstance(raw_item, dict):
                            continue
                        item = sanitize_curated_item(raw_item)
                        cid = item.get("chunk_id")
                        if cid not in expected_ids or cid in seen_ids:
                            continue
                        try:
                            validate_curated_item(item, schema)
                            valid_items.append(item)
                            seen_ids.add(cid)
                        except Exception as exc:
                            item_errors[str(cid)] = str(exc)

                    missing_ids = expected_ids - seen_ids
                    async with lock:
                        stats["prompt_tokens"] += res["prompt_tokens"]
                        stats["completion_tokens"] += res["completion_tokens"]
                        stats["cost_usd"] += res["cost_usd"]
                        stats["requests_ok"] += 1
                        stats["latencies"].append(res["elapsed_seconds"])
                        with checkpoint_path.open("a", encoding="utf-8") as fh:
                            for item in valid_items:
                                new_curated[item["chunk_id"]] = item
                                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                        for mid in sorted(missing_ids):
                            failed.append(
                                {
                                    "chunk_id": mid,
                                    "error": item_errors.get(
                                        mid, "omitido o inválido en respuesta"
                                    ),
                                }
                            )
                    return
                except (json.JSONDecodeError, ValueError) as exc:
                    last_error = str(exc)
                    if attempt + 1 < max(1, max_retries):
                        await asyncio.sleep(min(2**attempt, 4))
                        continue
                except Exception as exc:
                    last_error = str(exc)
                    break

            async with lock:
                stats["requests_failed"] += 1
                for c in group:
                    failed.append({"chunk_id": c["chunk_id"], "error": last_error})

    if httpx is not None:
        async with httpx.AsyncClient(timeout=client.timeout) as http_client:
            await asyncio.gather(*(process_group(http_client, g) for g in groups))
    else:
        await asyncio.gather(*(process_group(None, g) for g in groups))

    return new_curated, failed, stats


def curate_corpus(
    artifacts_dir: Path,
    *,
    model: str = "deepseek/deepseek-v4.1-flash-1017",
    mode: str = "async",
    action: str = "run",
    target: str = "all",
    chunks_per_request: int = 5,
    batch_size_requests: int = 500,
    concurrency: int = 12,
    temperature: float = 0.0,
    max_retries: int = 3,
    max_cost_usd: float = 3.0,
    limit: int | None = None,
    resume: bool = True,
    dry_run: bool = False,
    out_subdir: str = "03_curated",
    client: OpenRouterClient | None = None,
) -> dict[str, Any]:
    """Ejecuta Fase 3 en modo `async` o `batch` (`submit`/`status`/`collect`)."""
    chunks = _load_chunks(artifacts_dir, target=target, limit=limit)
    out_dir = artifacts_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "checkpoints.jsonl"

    checkpoints = _load_checkpoints(checkpoint_path) if resume else {}
    if not resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    pending_chunks = [c for c in chunks if c["chunk_id"] not in checkpoints]
    estimate = estimate_curation_cost(
        pending_chunks, model=model, chunks_per_request=chunks_per_request
    )

    if dry_run:
        return {
            "dry_run": True,
            "mode": mode,
            "target": target,
            "already_curated": len(chunks) - len(pending_chunks),
            "pending_chunks": len(pending_chunks),
            "estimate": estimate,
        }

    if estimate["estimated_cost_usd"] > max_cost_usd:
        raise CurationError(
            f"Coste estimado (${estimate['estimated_cost_usd']:.2f}) supera "
            f"max_cost_usd (${max_cost_usd:.2f}). Ajusta --max-cost-usd si deseas continuar."
        )

    api = client or OpenRouterClient()
    schema = load_curate_schema()
    started = time.monotonic()

    groups = [
        pending_chunks[i : i + chunks_per_request]
        for i in range(0, len(pending_chunks), chunks_per_request)
    ]

    if mode == "batch":
        jobs_path = out_dir / "batch_jobs.json"
        if action in ("run", "submit"):
            jobs: list[dict[str, Any]] = []
            for start in range(0, len(groups), batch_size_requests):
                sub_groups = groups[start : start + batch_size_requests]
                reqs = []
                for idx, group in enumerate(sub_groups):
                    reqs.append(
                        {
                            "custom_id": f"grp-{start + idx:05d}",
                            "body": {
                                "messages": build_curation_messages(group),
                                "temperature": temperature,
                                "max_tokens": 3072,
                                "response_format": {"type": "json_object"},
                                "reasoning": {"effort": "none"},
                            },
                        }
                    )
                resp = api.submit_batch(model=model, requests_payload=reqs)
                jobs.append(
                    {
                        "batch_id": resp.get("id"),
                        "status": resp.get("status"),
                        "model": model,
                        "requests_count": len(reqs),
                        "chunk_ids": [c["chunk_id"] for g in sub_groups for c in g],
                    }
                )
            jobs_path.write_text(json.dumps({"jobs": jobs}, indent=2) + "\n", encoding="utf-8")
            return {
                "mode": "batch",
                "action": "submit",
                "jobs_submitted": len(jobs),
                "jobs_file": str(jobs_path),
                "jobs": jobs,
            }

        if not jobs_path.is_file():
            raise FileNotFoundError(f"No existe {jobs_path}. Ejecuta primero --action submit.")
        saved = json.loads(jobs_path.read_text(encoding="utf-8"))
        jobs = saved.get("jobs", [])

        if action == "status":
            statuses = []
            for job in jobs:
                info = api.get_batch(job["batch_id"])
                statuses.append({"batch_id": job["batch_id"], "status": info.get("status")})
            return {"mode": "batch", "action": "status", "jobs": statuses}

        if action == "collect":
            failed: list[dict[str, Any]] = []
            prompt_tokens = 0
            completion_tokens = 0
            total_cost = 0.0
            pending_jobs = []
            for job in jobs:
                info = api.get_batch(job["batch_id"])
                if info.get("status") != "completed":
                    pending_jobs.append({"batch_id": job["batch_id"], "status": info.get("status")})
                    continue
                expected_set = set(job.get("chunk_ids", []))
                seen: set[str] = set()
                for entry in info.get("results", []):
                    try:
                        body = entry.get("response", {}).get("body", {})
                        content = body["choices"][0]["message"]["content"]
                        usage = body.get("usage", {})
                        pt = int(usage.get("prompt_tokens", 0))
                        ct = int(usage.get("completion_tokens", 0))
                        prompt_tokens += pt
                        completion_tokens += ct
                        total_cost += float(
                            usage.get("cost")
                            if usage.get("cost") is not None
                            else _compute_cost_usd(model, pt, ct)
                        )
                        parsed = extract_json_payload(content)
                        with checkpoint_path.open("a", encoding="utf-8") as fh:
                            for raw_item in parsed.get("items", []):
                                if not isinstance(raw_item, dict):
                                    continue
                                item = sanitize_curated_item(raw_item)
                                try:
                                    validate_curated_item(item, schema)
                                except Exception as exc:
                                    failed.append(
                                        {"chunk_id": item.get("chunk_id"), "error": str(exc)}
                                    )
                                    continue
                                cid = item["chunk_id"]
                                if cid in expected_set and cid not in seen:
                                    checkpoints[cid] = item
                                    seen.add(cid)
                                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                    except Exception as exc:
                        failed.append({"custom_id": entry.get("custom_id"), "error": str(exc)})
                for mid in sorted(expected_set - seen):
                    failed.append({"chunk_id": mid, "error": "no devuelto en batch"})

            if pending_jobs:
                return {
                    "mode": "batch",
                    "action": "collect",
                    "completed": False,
                    "pending_jobs": pending_jobs,
                }
            return _finalize_outputs(
                out_dir,
                artifacts_dir,
                chunks,
                checkpoints,
                failed,
                model=model,
                mode="batch",
                target=target,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_cost_usd=total_cost,
                elapsed_seconds=time.monotonic() - started,
            )

        raise ValueError(f"Acción batch inválida: {action}")

    # Modo async concurrente
    new_curated, failed, stats = asyncio.run(
        _run_async_groups(
            groups,
            model=model,
            client=api,
            schema=schema,
            checkpoint_path=checkpoint_path,
            concurrency=concurrency,
            temperature=temperature,
            max_retries=max_retries,
        )
    )
    checkpoints.update(new_curated)
    return _finalize_outputs(
        out_dir,
        artifacts_dir,
        chunks,
        checkpoints,
        failed,
        model=model,
        mode="async",
        target=target,
        prompt_tokens=stats["prompt_tokens"],
        completion_tokens=stats["completion_tokens"],
        total_cost_usd=stats["cost_usd"],
        elapsed_seconds=time.monotonic() - started,
    )


def compare_models_pilot(
    artifacts_dir: Path,
    models: list[str],
    *,
    target: str = "movil+servidor",
    limit: int = 25,
    chunks_per_request: int = 5,
    concurrency: int = 5,
    temperature: float = 0.0,
    max_retries: int = 3,
    client: OpenRouterClient | None = None,
) -> dict[str, Any]:
    """Ejecuta una prueba A/B en los mismos N chunks para comparar calidad, velocidad y costo."""
    chunks = _load_chunks(artifacts_dir, target=target, limit=limit)
    pilot_root = artifacts_dir / "03_curated" / "pilot_ab"
    pilot_root.mkdir(parents=True, exist_ok=True)

    comparison: list[dict[str, Any]] = []
    for model in models:
        slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
        subdir = f"03_curated/pilot_ab/{slug}"
        report = curate_corpus(
            artifacts_dir,
            model=model,
            mode="async",
            target=target,
            chunks_per_request=chunks_per_request,
            concurrency=concurrency,
            temperature=temperature,
            max_retries=max_retries,
            limit=limit,
            resume=False,
            out_subdir=subdir,
            client=client,
        )
        n_in = max(1, report["totals"]["input_chunks"])
        n_ok = (
            report["totals"]["curated_kept"]
            + report["totals"]["curated_fixed"]
            + report["totals"]["dropped"]
        )
        cost = report["usage"]["total_cost_usd"]
        comparison.append(
            {
                "model": model,
                "valid_rate_pct": round(100.0 * n_ok / n_in, 1),
                "totals": report["totals"],
                "usage": report["usage"],
                "projected_movil_usd": round(cost * (6782 / n_in), 3),
                "projected_all_usd": round(cost * (23698 / n_in), 3),
                "output_dir": str(artifacts_dir / subdir),
            }
        )

    summary = {
        "target": target,
        "sample_chunks": len(chunks),
        "models": comparison,
    }
    (pilot_root / "comparison_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
