"""Asynchronous Batch API runner for E1 (Anthropic Message Batches + OpenAI /v1/responses Batch).

Writes results into the exact same ``DiskCache`` keys as :class:`sigma_val.pipeline.Runner`, so
that :func:`sigma_val.pipeline.run_e1` reads 100% from cache afterwards and emits identical
``results/e1/<scope>/`` JSONL artefacts at 50% batch pricing.
"""

from __future__ import annotations

import io
import json
import random
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sigma_val import prompts as P
from sigma_val.corpus import sha256_text
from sigma_val.llm_client import (
    RETRYABLE_CONTENT_STATUSES,
    AnthropicClient,
    LLMResult,
    OpenAIClient,
    Validator,
    cache_key,
    check_never_send,
    finalize,
    model_matches,
    request_sha256,
    sha256_hex,
)
from sigma_val.pipeline import ARMS_E1, Runner, load_config, log, run_e1, select_cases


@dataclass
class BatchJob:
    custom_id: str
    model_key: str
    case_id: str
    arm: str
    params: dict[str, Any]
    req_hash: str
    full_key: str
    parse_json: bool
    output_schema: dict[str, Any] | None
    validator: Validator | None
    max_validation_retries: int
    attempts: list[dict[str, Any]] = field(default_factory=list)


def prepare_job(
    runner: Runner,
    model_key: str,
    req: dict[str, Any],
    *,
    custom_id: str,
    case_id: str,
    arm: str,
    prompt_names: tuple[str, ...],
    output_schema: dict[str, Any] | None = None,
    schema_name: str = "response",
    parse_json: bool = True,
    validator: Validator | None = None,
    validation_retries: int | None = None,
) -> BatchJob | None:
    """Build a :class:`BatchJob` with the exact cache key used by :meth:`Runner.call`.

    Returns ``None`` if the result is already present in ``DiskCache``.
    """
    client = runner.client(model_key)
    source = req.get("source") or ""
    key = cache_key(
        case_id,
        sha256_text(source),
        arm,
        P.prompt_hash(*prompt_names),
        runner.models[model_key]["model"],
    )
    routing_key = sha256_text(f"{case_id}|{model_key}")[:32]
    params = client.build_params(
        system=req["system"],
        source=req.get("source"),
        instructions=req["instructions"],
        output_schema=output_schema,
        schema_name=schema_name,
        cache_routing_key=routing_key,
    )
    check_never_send(params)
    req_hash = request_sha256(params)
    full_key = sha256_hex(f"{key}|{req_hash}")
    if client._cached(full_key) is not None:
        return None
    retries = (
        runner.cfg["retries"]["schema_or_validation"]
        if validation_retries is None
        else validation_retries
    )
    return BatchJob(
        custom_id=custom_id,
        model_key=model_key,
        case_id=case_id,
        arm=arm,
        params=params,
        req_hash=req_hash,
        full_key=full_key,
        parse_json=parse_json,
        output_schema=output_schema,
        validator=validator,
        max_validation_retries=retries if (parse_json or validator) else 0,
    )


def _state_path(state_dir: Path, tag: str, jobs: list[BatchJob]) -> Path:
    fp = sha256_hex("|".join(sorted(j.full_key for j in jobs)))[:16]
    return state_dir / f"{tag}_{fp}.json"


def _submit_and_collect_anthropic(
    client: AnthropicClient,
    jobs: list[BatchJob],
    *,
    state_file: Path,
    poll_s: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, LLMResult]:
    """Submit one Anthropic Message Batch (or resume if saved in ``state_file``) and collect."""
    if state_file.exists():
        batch_id = json.loads(state_file.read_text(encoding="utf-8"))["batch_id"]
        log(f"[batch:anthropic] resuming {state_file.stem} batch_id={batch_id}")
    else:
        requests = [{"custom_id": j.custom_id, "params": j.params} for j in jobs]
        batch = client.client.messages.batches.create(requests=requests)
        batch_id = batch.id
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps({"provider": "anthropic", "batch_id": batch_id, "n": len(jobs)}, indent=2),
            encoding="utf-8",
        )
        log(f"[batch:anthropic] created {state_file.stem} batch_id={batch_id} n={len(jobs)}")

    while True:
        status = client.client.messages.batches.retrieve(batch_id)
        counts = getattr(status, "request_counts", None)
        if getattr(status, "processing_status", None) == "ended":
            log(f"[batch:anthropic] ended {batch_id} counts={counts}")
            break
        log(
            f"[batch:anthropic] polling {batch_id} "
            f"status={status.processing_status} counts={counts}"
        )
        sleep(poll_s)

    out: dict[str, LLMResult] = {}
    for entry in client.client.messages.batches.results(batch_id):
        cid = entry.custom_id
        res_obj = entry.result
        rtype = getattr(res_obj, "type", None)
        if rtype == "succeeded":
            out[cid] = client.parse_response(res_obj.message)
        elif rtype == "errored":
            err = getattr(res_obj, "error", "errored")
            out[cid] = LLMResult(
                status="api_error", provider="anthropic", model=client.model, error=str(err)[:500]
            )
        else:
            out[cid] = LLMResult(
                status="api_error",
                provider="anthropic",
                model=client.model,
                error=f"batch_result_type={rtype}",
            )
    state_file.unlink(missing_ok=True)
    return out


def _parse_openai_body(client: OpenAIClient, body: dict[str, Any]) -> LLMResult:
    """Parse a raw ``/v1/responses`` JSON response dict without brittle SDK schema validation."""
    text = body.get("output_text")
    refusal = None
    parts: list[str] = []
    for item in body.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for c in item.get("content") or []:
            if not isinstance(c, dict):
                continue
            ctype = c.get("type")
            if ctype == "output_text":
                parts.append(c.get("text") or "")
            elif ctype == "refusal":
                refusal = c.get("refusal") or "refusal"
    if text is None:
        text = "".join(parts)
    usage = body.get("usage") or {}
    resp_status = body.get("status", "completed")
    incomplete = body.get("incomplete_details")
    status = "ok"
    error = None
    if refusal is not None:
        status, error = "refusal", refusal
    elif resp_status == "incomplete":
        reason = incomplete.get("reason") if isinstance(incomplete, dict) else None
        status = "truncated" if reason == "max_output_tokens" else "incomplete"
        error = f"status=incomplete reason={reason}"
    elif resp_status not in (None, "completed"):
        status, error = "api_error", f"status={resp_status} {body.get('error', '')}"
    return LLMResult(
        status=status,
        provider="openai",
        model=client.model,
        text=text or "",
        usage=usage,
        stop_reason=resp_status,
        error=error,
        returned_model=body.get("model"),
        incomplete_details=incomplete,
        refusal=refusal,
    )


def _submit_and_collect_openai(
    client: OpenAIClient,
    jobs: list[BatchJob],
    *,
    state_file: Path,
    poll_s: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, LLMResult]:
    """Submit one OpenAI ``/v1/responses`` Batch (or resume from ``state_file``) and collect."""
    if state_file.exists():
        batch_id = json.loads(state_file.read_text(encoding="utf-8"))["batch_id"]
        log(f"[batch:openai] resuming {state_file.stem} batch_id={batch_id}")
    else:
        lines = [
            json.dumps(
                {
                    "custom_id": j.custom_id,
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": j.params,
                },
                ensure_ascii=False,
            )
            for j in jobs
        ]
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        uploaded = client.client.files.create(
            file=(f"{state_file.stem}.jsonl", io.BytesIO(payload), "application/jsonl"),
            purpose="batch",
        )
        batch = client.client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/responses",
            completion_window="24h",
        )
        batch_id = batch.id
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps(
                {
                    "provider": "openai",
                    "batch_id": batch_id,
                    "input_file_id": uploaded.id,
                    "n": len(jobs),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log(f"[batch:openai] created {state_file.stem} batch_id={batch_id} n={len(jobs)}")

    while True:
        batch = client.client.batches.retrieve(batch_id)
        counts = getattr(batch, "request_counts", None)
        if batch.status in ("completed", "failed", "expired", "cancelled"):
            log(f"[batch:openai] {batch.status} {batch_id} counts={counts}")
            break
        log(f"[batch:openai] polling {batch_id} status={batch.status} counts={counts}")
        sleep(poll_s)

    out: dict[str, LLMResult] = {}
    if getattr(batch, "output_file_id", None):
        raw_text = client.client.files.content(batch.output_file_id).text
        for line in raw_text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row["custom_id"]
            resp_wrap = row.get("response") or {}
            if resp_wrap.get("status_code") == 200 and resp_wrap.get("body"):
                out[cid] = _parse_openai_body(client, resp_wrap["body"])
            else:
                err = row.get("error") or resp_wrap
                out[cid] = LLMResult(
                    status="api_error",
                    provider="openai",
                    model=client.model,
                    error=str(err)[:500],
                )
    if getattr(batch, "error_file_id", None):
        err_text = client.client.files.content(batch.error_file_id).text
        for line in err_text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row["custom_id"]
            if cid not in out:
                err = row.get("error") or row.get("response") or "batch_error"
                out[cid] = LLMResult(
                    status="api_error",
                    provider="openai",
                    model=client.model,
                    error=str(err)[:500],
                )
    if batch.status in ("failed", "expired", "cancelled"):
        errors = getattr(batch, "errors", None)
        for j in jobs:
            if j.custom_id not in out:
                out[j.custom_id] = LLMResult(
                    status="api_error",
                    provider="openai",
                    model=client.model,
                    error=f"batch_{batch.status}: {errors}",
                )
    state_file.unlink(missing_ok=True)
    return out


def execute_model_jobs(
    runner: Runner,
    model_key: str,
    jobs: list[BatchJob],
    *,
    stage_tag: str,
    state_dir: Path,
    chunk_size: int = 180,
    poll_s: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Run all ``jobs`` for one model via Batch API (including validation-retry rounds)."""
    if not jobs:
        return {"submitted": 0, "ok": 0, "non_ok": 0, "api_error": 0}
    client = runner.client(model_key)
    pending = list(jobs)
    counts = {"submitted": 0, "ok": 0, "non_ok": 0, "api_error": 0}
    max_rounds = max(j.max_validation_retries for j in pending) + 1

    for round_idx in range(max_rounds):
        if not pending:
            break
        # Deduplicate custom_ids within the round and chunk cleanly
        next_pending: list[BatchJob] = []
        chunks = [pending[i : i + chunk_size] for i in range(0, len(pending), chunk_size)]
        for cidx, chunk in enumerate(chunks):
            counts["submitted"] += len(chunk)
            tag = f"{stage_tag}_{model_key}_r{round_idx}_c{cidx}"
            sfile = _state_path(state_dir, tag, chunk)
            if isinstance(client, AnthropicClient):
                raw_results = _submit_and_collect_anthropic(
                    client, chunk, state_file=sfile, poll_s=poll_s, sleep=sleep
                )
            elif isinstance(client, OpenAIClient):
                raw_results = _submit_and_collect_openai(
                    client, chunk, state_file=sfile, poll_s=poll_s, sleep=sleep
                )
            else:
                raise TypeError(f"unsupported client type {type(client).__name__}")

            for job in chunk:
                res = raw_results.get(job.custom_id)
                if res is None:
                    res = LLMResult(
                        status="api_error",
                        provider=client.provider,
                        model=client.model,
                        error="missing_from_batch_output",
                    )
                if res.status == "ok" and not model_matches(client.model, res.returned_model):
                    res.status = "model_mismatch"
                    res.error = f"requested {client.model!r}, returned {res.returned_model!r}"
                res = finalize(
                    res,
                    parse_json=job.parse_json,
                    output_schema=job.output_schema,
                    validator=job.validator,
                )
                attempt_no = len(job.attempts) + 1
                can_retry = (
                    res.status in RETRYABLE_CONTENT_STATUSES
                    and round_idx < job.max_validation_retries
                )
                job.attempts.append(
                    {
                        "attempt": attempt_no,
                        "status": res.status,
                        "error": res.error,
                        "retried": can_retry,
                        "parsed": res.parsed if res.status == "validation_error" else None,
                        "usage": res.usage,
                    }
                )
                if can_retry:
                    next_pending.append(job)
                    continue
                res.request_sha256 = job.req_hash
                res.cache_key = job.full_key
                res.attempt = attempt_no
                res.attempts = list(job.attempts)
                client._store(job.full_key, res)
                if res.status == "ok":
                    counts["ok"] += 1
                elif res.status == "api_error":
                    counts["api_error"] += 1
                else:
                    counts["non_ok"] += 1
        pending = next_pending
        if pending:
            log(
                f"[batch] {stage_tag}/{model_key} round {round_idx} "
                f"-> retrying {len(pending)} jobs"
            )
    return counts


def _run_stage_jobs(
    runner: Runner,
    jobs: list[BatchJob],
    *,
    stage_tag: str,
    state_dir: Path,
    chunk_size: int = 180,
    poll_s: float = 15.0,
) -> dict[str, Any]:
    by_model: dict[str, list[BatchJob]] = defaultdict(list)
    for j in jobs:
        by_model[j.model_key].append(j)
    if not by_model:
        log(f"[batch] {stage_tag}: 0 uncached jobs (100% cache hit)")
        return {}
    log(
        f"[batch] {stage_tag}: submitting "
        + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_model.items()))
    )
    # Run each model's batch pipeline concurrently (Anthropic + OpenAI run in parallel)
    out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(by_model)) as pool:
        futs = {
            k: pool.submit(
                execute_model_jobs,
                runner,
                k,
                v,
                stage_tag=stage_tag,
                state_dir=state_dir,
                chunk_size=chunk_size,
                poll_s=poll_s,
            )
            for k, v in by_model.items()
        }
        for k, fut in futs.items():
            out[k] = fut.result()
    log(f"[batch] {stage_tag} complete: {out}")
    return out


def run_e1_batch(
    scope: str = "full",
    *,
    cfg_path: str = "configs/e1_e2.yaml",
    chunk_size: int = 180,
    poll_s: float = 15.0,
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Execute all three E1 stages through provider Batch APIs, then materialize outputs."""
    cfg = load_config(cfg_path)
    cases = select_cases(cfg, scope)
    runner = runner or Runner(cfg)
    state_dir = Path(cfg["paths"]["llm_cache"]).parent / "batches"
    e1 = cfg["e1"]

    # Stage 1: Summaries
    sum_jobs: list[BatchJob] = []
    for idx, (case, gen) in enumerate((c, g) for c in cases for g in e1["generators"]):
        req = P.summary_request(case["opinion_text"])
        job = prepare_job(
            runner,
            gen,
            req,
            custom_id=f"sum_{idx:04d}",
            case_id=case["case_id"],
            arm="summary",
            prompt_names=("GEN_SYSTEM", "SUMMARY_INSTRUCTIONS"),
            parse_json=False,
        )
        if job is not None:
            sum_jobs.append(job)
    s1 = _run_stage_jobs(
        runner, sum_jobs, stage_tag=f"e1_{scope}_summaries", state_dir=state_dir,
        chunk_size=chunk_size, poll_s=poll_s,
    )

    # Read cached summaries to build Stage 2 (Extractions)
    ext_jobs: list[BatchJob] = []
    cached_summaries: dict[tuple[str, str], str] = {}
    for idx, (case, gen) in enumerate((c, g) for c in cases for g in e1["generators"]):
        req = P.summary_request(case["opinion_text"])
        res = runner.call(
            gen, req, case_id=case["case_id"], arm="summary",
            prompt_names=("GEN_SYSTEM", "SUMMARY_INSTRUCTIONS"), parse_json=False,
        )
        if not res.ok:
            continue
        cached_summaries[(case["case_id"], gen)] = res.text
        ereq = P.extraction_request(case["case_name"], res.text)
        canon = ereq.pop("canonical")
        job = prepare_job(
            runner,
            e1["extractor"],
            ereq,
            custom_id=f"ext_{idx:04d}",
            case_id=case["case_id"],
            arm=f"extract:{gen}",
            prompt_names=("EXTRACT_SYSTEM", "EXTRACT_TEMPLATE", "EXTRACT_SCHEMA"),
            output_schema=P.EXTRACT_SCHEMA,
            schema_name="claims",
            validator=P.extraction_validator(canon),
        )
        if job is not None:
            ext_jobs.append(job)
    s2 = _run_stage_jobs(
        runner, ext_jobs, stage_tag=f"e1_{scope}_extractions", state_dir=state_dir,
        chunk_size=chunk_size, poll_s=poll_s,
    )

    # Read cached extractions to build Stage 3 (Main Judgments + Test-Retest)
    usable: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []
    for case in cases:
        for gen in e1["generators"]:
            text = cached_summaries.get((case["case_id"], gen))
            if not text:
                continue
            ereq = P.extraction_request(case["case_name"], text)
            canon = ereq.pop("canonical")
            eres = runner.call(
                e1["extractor"], ereq, case_id=case["case_id"], arm=f"extract:{gen}",
                prompt_names=("EXTRACT_SYSTEM", "EXTRACT_TEMPLATE", "EXTRACT_SCHEMA"),
                output_schema=P.EXTRACT_SCHEMA, schema_name="claims",
                validator=P.extraction_validator(canon),
            )
            if not eres.ok:
                continue
            claims = P.postprocess_claims(eres.parsed, canon)
            if claims:
                usable.append((case, gen, claims))

    tr_chosen: set[tuple[str, str]] = set()
    if scope == "full":
        tr = e1["test_retest"]
        pool = sorted((c["case_id"], g) for c, g, _ in usable)
        rng = random.Random(tr["seed"])
        tr_chosen = set(rng.sample(pool, min(tr["n_summaries"], len(pool))))

    judge_jobs: list[BatchJob] = []
    jid = 0
    for case, gen, claims in usable:
        ids = [c["claim_id"] for c in claims]
        for arm in ARMS_E1:
            evidence = case["syllabus_text"] if arm == "SYL" else case["opinion_text"]
            jreq = P.judge_request(case["case_name"], evidence, claims)
            val = P.judge_validator(ids, evidence)
            for judge in e1["judges"]:
                job = prepare_job(
                    runner,
                    judge,
                    jreq,
                    custom_id=f"jdg_{jid:04d}",
                    case_id=case["case_id"],
                    arm=f"judge-v1.2:{arm}:{gen}",
                    prompt_names=(
                        "JUDGE_SYSTEM", "JUDGE_SOURCE_TEMPLATE",
                        "JUDGE_TASK_TEMPLATE", "JUDGE_SCHEMA",
                    ),
                    output_schema=P.JUDGE_SCHEMA,
                    schema_name="verification",
                    validator=val,
                )
                jid += 1
                if job is not None:
                    judge_jobs.append(job)
                if (case["case_id"], gen) in tr_chosen:
                    rjob = prepare_job(
                        runner,
                        judge,
                        jreq,
                        custom_id=f"ret_{jid:04d}",
                        case_id=case["case_id"],
                        arm=f"judge-v1.2:{arm}:{gen}#retest",
                        prompt_names=(
                            "JUDGE_SYSTEM", "JUDGE_SOURCE_TEMPLATE",
                            "JUDGE_TASK_TEMPLATE", "JUDGE_SCHEMA",
                        ),
                        output_schema=P.JUDGE_SCHEMA,
                        schema_name="verification",
                        validator=val,
                    )
                    jid += 1
                    if rjob is not None:
                        judge_jobs.append(rjob)

    s3 = _run_stage_jobs(
        runner, judge_jobs, stage_tag=f"e1_{scope}_judgments", state_dir=state_dir,
        chunk_size=chunk_size, poll_s=poll_s,
    )

    # Materialize standard JSONL files directly from DiskCache
    report = run_e1(scope, cfg_path=cfg_path, runner=runner)
    report["batch_stages"] = {"summaries": s1, "extractions": s2, "judgments": s3}
    return report
