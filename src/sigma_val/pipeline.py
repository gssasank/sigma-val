"""E1 / E2 pipeline orchestration and the Gate G0 preflight.

Stages (each resumable through the disk cache; every call logs its request SHA256, returned
model, stop reason, usage with cache tokens, latency and attempts):

* :func:`run_preflight` (G0): one smoke call per model on non-study legal text, returned
  model, strict schema, cache read > 0 on a repeat call, per-role context headroom over all
  60 cases, and a token / cost projection.
* :func:`run_e1`: summaries (4 generators) -> claim extraction -> unified judge (2 judges x
  2 arms), warm-first per (case, model, evidence prefix), parallel across cases. The pilot
  scope writes raw outputs to the gitignored pilot directory and reports only the
  estimand-masked G3 pipeline-health metrics.
* :func:`run_local_verifiers`: MiniCheck then DeBERTa NLI over BM25 top-5 overlapping
  300-token windows for both arms.
* :func:`run_e2_screen`: J1 discovery -> deterministic patch checks -> J2 blinded dual-arm
  consistency reader -> candidates and screened items for the G4 audit.
* :func:`run_e2_probes`: arms A/B/C on approved items, Arm C free summaries for the
  unprompted-mention scan, and the answer classifier.
"""

from __future__ import annotations

import gzip
import json
import random
import re
import statistics
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from sigma_val import prompts as P
from sigma_val.corpus import approx_llm_tokens, load_manifest, sha256_text
from sigma_val.llm_client import (
    LLMResult,
    cache_key,
    cache_write_input_tokens,
    cached_input_tokens,
    make_client,
    total_input_tokens,
)

ARMS_E1 = ("SYL", "FULL")
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Configuration and IO
# ---------------------------------------------------------------------------


def load_yaml(path: Path | str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_config(path: Path | str = "configs/e1_e2.yaml") -> dict[str, Any]:
    cfg = load_yaml(path)
    cfg["models_cfg"] = load_yaml(cfg["paths"]["models"])
    return cfg


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Rows of ``path``; falls back to a gzipped sibling ``<path>.gz`` when ``path`` is absent."""
    p = Path(path)
    if p.exists():
        text = p.read_text(encoding="utf-8")
    elif (gz := p.with_name(p.name + ".gz")).exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            text = fh.read()
    else:
        return []
    return [json.loads(line) for line in text.splitlines() if line]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + "\n",
                    encoding="utf-8")


def load_cases(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Processed case records in manifest order."""
    processed = Path(cfg["paths"]["processed_dir"])
    out = []
    for c in load_manifest(cfg["paths"]["manifest"]):
        p = processed / f"{c['case_id']}.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run `sigma-val fetch-corpus` first")
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def pilot_case_ids(cases: list[dict[str, Any]], pilot_cfg: dict[str, Any]) -> list[str]:
    """Seeded within-stratum draw (3 famous, 3 obscure, 4 recent by default)."""
    rng = random.Random(pilot_cfg["seed"])
    chosen: list[str] = []
    for stratum, n in pilot_cfg["n_by_stratum"].items():
        ids = sorted(c["case_id"] for c in cases if c["stratum"] == stratum)
        chosen += sorted(rng.sample(ids, min(n, len(ids))))
    return chosen


def select_cases(cfg: dict[str, Any], scope: str,
                 pilot_cfg_path: str = "configs/pilot.yaml") -> list[dict[str, Any]]:
    cases = load_cases(cfg)
    if scope == "full":
        return cases
    if scope == "pilot":
        ids = set(pilot_case_ids(cases, load_yaml(pilot_cfg_path)["pilot"]))
        return [c for c in cases if c["case_id"] in ids]
    raise ValueError(f"unknown scope {scope!r}")


def scope_dir(cfg: dict[str, Any], experiment: str, scope: str) -> Path:
    if scope == "pilot":
        return Path(cfg["paths"]["pilot_raw"]) / experiment
    return Path(cfg["paths"]["results"]) / experiment / scope


# ---------------------------------------------------------------------------
# Clients and calls
# ---------------------------------------------------------------------------


class Runner:
    """Holds one cached client per model key and issues keyed calls."""

    def __init__(self, cfg: dict[str, Any], *, client_factory: Callable[..., Any] | None = None):
        self.cfg = cfg
        self.models = cfg["models_cfg"]["models"]
        self._clients: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._factory = client_factory or make_client

    def client(self, key: str) -> Any:
        with self._lock:
            if key not in self._clients:
                spec = self.models[key]
                self._clients[key] = self._factory(
                    spec, cache_dir=Path(self.cfg["paths"]["llm_cache"]) / key,
                    max_transport_retries=self.cfg["retries"]["transport"],
                    backoff_s=self.cfg["retries"]["backoff_s"])
            return self._clients[key]

    def call(self, model_key: str, req: dict[str, Any], *, case_id: str, arm: str,
             prompt_names: tuple[str, ...], output_schema: dict[str, Any] | None = None,
             schema_name: str = "response", parse_json: bool = True,
             validator: Callable | None = None, validation_retries: int | None = None
             ) -> LLMResult:
        client = self.client(model_key)
        source = req.get("source") or ""
        key = cache_key(case_id, sha256_text(source), arm, P.prompt_hash(*prompt_names),
                        self.models[model_key]["model"])
        retries = (self.cfg["retries"]["schema_or_validation"]
                   if validation_retries is None else validation_retries)
        return client.complete(
            system=req["system"], source=req.get("source"), instructions=req["instructions"],
            key=key, output_schema=output_schema, schema_name=schema_name,
            parse_json=parse_json, validator=validator,
            max_validation_retries=retries if (parse_json or validator) else 0,
            cache_routing_key=sha256_text(f"{case_id}|{model_key}")[:32],
        )

    def build(self, model_key: str, req: dict[str, Any], output_schema: dict | None = None,
              schema_name: str = "response") -> dict[str, Any]:
        return self.client(model_key).build_params(
            system=req["system"], source=req.get("source"), instructions=req["instructions"],
            output_schema=output_schema, schema_name=schema_name,
            cache_routing_key=None)


def call_meta(res: LLMResult) -> dict[str, Any]:
    return {
        "status": res.status, "error": res.error, "returned_model": res.returned_model,
        "request_sha256": res.request_sha256, "stop_reason": res.stop_reason,
        "usage": res.usage, "latency_s": res.latency_s, "attempt": res.attempt,
        "n_retries": max(0, res.attempt - 1), "cache_hit": res.cache_hit,
        "attempt_statuses": [a["status"] for a in res.attempts],
    }


def warm_then_fanout(tasks: list[Callable[[], Any]], max_workers: int = 8) -> list[Any]:
    """Run ``tasks[0]`` alone (it writes the prompt cache), then the rest in parallel."""
    if not tasks:
        return []
    first = tasks[0]()
    if len(tasks) == 1:
        return [first]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks) - 1)) as pool:
        rest = list(pool.map(lambda f: f(), tasks[1:]))
    return [first, *rest]


def parallel(tasks: list[Callable[[], Any]], max_workers: int = 8) -> list[Any]:
    if not tasks:
        return []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        return list(pool.map(lambda f: f(), tasks))


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text))


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------


def _summary(runner: Runner, case: dict[str, Any], gen: str, *,
             document_text: str | None = None, arm: str = "summary") -> dict[str, Any]:
    text = case["opinion_text"] if document_text is None else document_text
    req = P.summary_request(text)
    res = runner.call(gen, req, case_id=case["case_id"], arm=arm,
                      prompt_names=("GEN_SYSTEM", "SUMMARY_INSTRUCTIONS"), parse_json=False)
    return {"case_id": case["case_id"], "stratum": case["stratum"], "generator": gen,
            "model": runner.models[gen]["model"], "arm": arm, "text": res.text if res.ok else "",
            "word_count": word_count(res.text) if res.ok else 0, **call_meta(res)}


def _extract(runner: Runner, case: dict[str, Any], summary: dict[str, Any],
             extractor: str) -> dict[str, Any]:
    base = {"case_id": case["case_id"], "stratum": case["stratum"],
            "generator": summary["generator"], "extractor": extractor}
    if summary["status"] != "ok":
        return {**base, "status": "skipped_missing_summary", "claims": []}
    req = P.extraction_request(case["case_name"], summary["text"])
    canon = req.pop("canonical")
    res = runner.call(extractor, req, case_id=case["case_id"],
                      arm=f"extract:{summary['generator']}",
                      prompt_names=("EXTRACT_SYSTEM", "EXTRACT_TEMPLATE", "EXTRACT_SCHEMA"),
                      output_schema=P.EXTRACT_SCHEMA, schema_name="claims",
                      validator=P.extraction_validator(canon))
    claims = P.postprocess_claims(res.parsed, canon) if res.ok else []
    return {**base, **call_meta(res), "claims": claims, "n_claims": len(claims),
            "canonical": {k: canon[k] for k in ("headings_found", "missing_headings",
                                                "has_unmapped_text")},
            "n_summary_sentences": len(canon["sentences"])}


def _evidence(case: dict[str, Any], arm: str) -> str:
    return case["syllabus_text"] if arm == "SYL" else case["opinion_text"]


def _judge(runner: Runner, case: dict[str, Any], extraction: dict[str, Any], judge: str,
           arm: str, symmetry: dict[str, Any], *, arm_label: str | None = None,
           schedule_pos: int | None = None) -> dict[str, Any]:
    claims = extraction["claims"]
    ids = [c["claim_id"] for c in claims]
    evidence = _evidence(case, arm)
    req = P.judge_request(case["case_name"], evidence, claims)
    res = runner.call(judge, req, case_id=case["case_id"],
                      arm=arm_label or f"judge-v1.2:{arm}:{extraction['generator']}",
                      prompt_names=("JUDGE_SYSTEM", "JUDGE_SOURCE_TEMPLATE",
                                    "JUDGE_TASK_TEMPLATE", "JUDGE_SCHEMA"),
                      output_schema=P.JUDGE_SCHEMA, schema_name="verification",
                      validator=P.judge_validator(ids, evidence))
    records = P.finalize_judgments(res.parsed, ids, evidence, res.status)
    meta = call_meta(res)
    first_usage = (res.attempts[0].get("usage") if res.attempts else None) or res.usage
    return {"case_id": case["case_id"], "stratum": case["stratum"],
            "generator": extraction["generator"], "judge": judge, "arm": arm,
            "schedule_pos": schedule_pos, "first_attempt_usage": first_usage,
            "retest": arm_label is not None and arm_label.endswith("#retest"),
            **meta, **symmetry, "records": records}


def _symmetry(runner: Runner, case: dict[str, Any], claims: list[dict[str, Any]],
              judge: str) -> dict[str, Any]:
    reqs = {arm: runner.build(judge, P.judge_request(case["case_name"], _evidence(case, arm),
                                                     claims), P.JUDGE_SCHEMA, "verification")
            for arm in ARMS_E1}
    try:
        P.assert_e1_arm_symmetry(reqs["SYL"], reqs["FULL"])
        ok, err = True, None
    except AssertionError as exc:
        ok, err = False, str(exc)[:300]
    masked = sha256_text(json.dumps(P._mask_evidence(reqs["SYL"]), sort_keys=True,
                                    ensure_ascii=False))
    return {"symmetry_ok": ok, "symmetry_error": err, "masked_request_sha256": masked}


def run_e1_case(runner: Runner, case: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    e1 = cfg["e1"]
    summaries = parallel([lambda g=g: _summary(runner, case, g) for g in e1["generators"]])
    extractions = parallel([lambda s=s: _extract(runner, case, s, e1["extractor"])
                            for s in summaries])
    usable = [x for x in extractions if x.get("status") == "ok" and x["claims"]]
    judgments: list[dict[str, Any]] = []
    sym = {(x["generator"], j): _symmetry(runner, case, x["claims"], j)
           for x in usable for j in e1["judges"]}

    def group(judge: str, arm: str) -> list[dict[str, Any]]:
        # One evidence prefix per (case, judge, arm): warm with the first generator's claims.
        return warm_then_fanout([
            lambda x=x, pos=pos: _judge(runner, case, x, judge, arm, sym[(x["generator"], judge)],
                                        schedule_pos=pos)
            for pos, x in enumerate(usable)
        ])

    for out in parallel([lambda j=j, a=a: group(j, a) for j in e1["judges"] for a in ARMS_E1],
                        max_workers=4):
        judgments += out
    log(f"[e1] {case['case_id']} summaries={sum(s['status'] == 'ok' for s in summaries)}/"
        f"{len(summaries)} extractions={len(usable)} judge_calls={len(judgments)}")
    return {"summaries": summaries, "extractions": extractions, "judgments": judgments}


def run_test_retest(runner: Runner, cases: list[dict[str, Any]],
                    extractions: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict]:
    tr = cfg["e1"]["test_retest"]
    pool = sorted((x["case_id"], x["generator"]) for x in extractions
                  if x.get("status") == "ok" and x["claims"])
    rng = random.Random(tr["seed"])
    chosen = set(rng.sample(pool, min(tr["n_summaries"], len(pool))))
    by_case = {c["case_id"]: c for c in cases}
    tasks = []
    for x in extractions:
        if (x["case_id"], x["generator"]) not in chosen:
            continue
        case = by_case[x["case_id"]]
        for j in cfg["e1"]["judges"]:
            for arm in ARMS_E1:
                tasks.append(lambda c=case, x=x, j=j, a=arm: _judge(
                    runner, c, x, j, a, {"symmetry_ok": None},
                    arm_label=f"judge-v1.2:{a}:{x['generator']}#retest"))
    return parallel(tasks, max_workers=cfg["workers"] * 2)


def run_e1(scope: str, *, workers: int | None = None, cfg_path: str = "configs/e1_e2.yaml",
           runner: Runner | None = None) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    cases = select_cases(cfg, scope)
    runner = runner or Runner(cfg)
    workers = workers or cfg["workers"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outs = list(pool.map(lambda c: run_e1_case(runner, c, cfg), cases))
    summaries = [s for o in outs for s in o["summaries"]]
    extractions = [x for o in outs for x in o["extractions"]]
    judgments = [j for o in outs for j in o["judgments"]]
    out_dir = scope_dir(cfg, "e1", scope)
    if scope == "full":
        judgments += run_test_retest(runner, cases, extractions, cfg)
    write_jsonl(out_dir / "summaries.jsonl", summaries)
    write_jsonl(out_dir / "claims.jsonl", extractions)
    write_jsonl(out_dir / "judgments.jsonl", judgments)
    report: dict[str, Any] = {"scope": scope, "n_cases": len(cases), "out_dir": str(out_dir)}
    if scope == "pilot":
        health = pilot_health(summaries, extractions, judgments,
                              load_yaml("configs/pilot.yaml")["g3_criteria"])
        write_json(Path(cfg["paths"]["results"]) / "pilot" / "g3_pipeline_health.json", health)
        report["g3"] = health
    report["call_failures"] = call_failure_summary(summaries, extractions, judgments)
    return report


def call_failure_summary(*groups: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for g in groups for r in g
            if "status" in r and r["status"] != "skipped_missing_summary"]
    n = len(rows)
    # A judge call with status == "validation_error" parsed cleanly and retains all valid
    # sibling claims (dropping only failed claims pairwise across arms per §§2.3, 6).
    unusable = sum(r["status"] not in ("ok", "validation_error") for r in rows)
    strict_failed = sum(r["status"] != "ok" for r in rows)
    return {"n_calls": n, "n_failed_after_retries": unusable,
            "n_strict_non_ok": strict_failed,
            "failure_rate": unusable / n if n else 0.0,
            "strict_non_ok_rate": strict_failed / n if n else 0.0,
            "by_status": dict(Counter(r["status"] for r in rows))}


def _cache_share_from_usage(usages: list[dict[str, Any]]) -> float:
    reads = sum(cached_input_tokens({"usage": u}) for u in usages if u)
    total = sum(total_input_tokens({"usage": u}) for u in usages if u)
    return reads / total if total else 0.0


def pilot_health(summaries: list[dict], extractions: list[dict], judgments: list[dict],
                 crit: dict[str, Any]) -> dict[str, Any]:
    """Estimand-masked G3 metrics. Never computes arm-level support rates."""
    main = [j for j in judgments if not j.get("retest")]
    all_calls = summaries + [x for x in extractions if "attempt" in x] + judgments
    n_calls = len(all_calls)
    parse_ok = sum(c["status"] in ("ok", "validation_error")
                   for c in all_calls) / n_calls if n_calls else 0.0
    strict_ok = sum(c["status"] == "ok" for c in all_calls) / n_calls if n_calls else 0.0
    refusals = sum(c["status"] == "refusal" for c in all_calls) / n_calls if n_calls else 0.0
    quote_validity: dict[str, float] = {}
    for (j, arm), rows in _group(judgments, ("judge", "arm")).items():
        recs = [r for row in rows for r in row["records"]
                if r["record_status"] != "missing" and r["raw_verdict"] in
                ("supported", "contradicted")]
        if recs:
            quote_validity[f"{j}:{arm}"] = sum(r["record_status"] == "valid"
                                               for r in recs) / len(recs)
    n_claims = [x["n_claims"] for x in extractions if x.get("status") == "ok"]
    words = [s["word_count"] for s in summaries if s["status"] == "ok"]
    lo, hi = crit["summary_words_range"]
    claims = [c for x in extractions for c in x.get("claims", [])]
    mapped = sum(c["mapping_status"] == "mapped" for c in claims) / len(claims) if claims else 0.0
    # Scheduled repeat judge calls (positions 1..3 per case x judge x arm), first-attempt usage,
    # retaining zero reads and validation failures with telemetry (Amendment 2).
    repeat_usages = [c.get("first_attempt_usage") or c.get("usage") for c in main
                     if (c.get("schedule_pos") or 0) >= 1
                     and (c.get("first_attempt_usage") or c.get("usage"))]
    warm_usages = [c.get("first_attempt_usage") or c.get("usage") for c in main
                   if c.get("schedule_pos") == 0
                   and (c.get("first_attempt_usage") or c.get("usage"))]
    all_usages = [c.get("usage") for c in summaries + main if c.get("usage")]
    repeat_cache_share = _cache_share_from_usage(repeat_usages)
    metrics = {
        "parse_success": parse_ok,
        "strict_ok_rate": strict_ok,
        "quote_validity_by_judge_arm": quote_validity,
        "median_claims_per_summary": statistics.median(n_claims) if n_claims else None,
        "min_claims_per_summary": min(n_claims) if n_claims else None,
        "summary_words_in_range_share": (sum(lo <= w <= hi for w in words) / len(words)
                                         if words else 0.0),
        "refusal_rate": refusals,
        "source_sentence_validity": mapped,
        "cache_read_share": repeat_cache_share,
        "cache_read_share_warm_calls": _cache_share_from_usage(warm_usages),
        "cache_read_share_all_calls": _cache_share_from_usage(all_usages),
        "n_calls": n_calls,
        "retries_by_arm": {arm: sum(r["n_retries"] for r in judgments if r["arm"] == arm)
                           for arm in ARMS_E1},
        "logic_violation_rate": _logic_rate(judgments),
        "symmetry_pass_rate": (sum(bool(r.get("symmetry_ok")) for r in main)
                               / len(main) if main else 0.0),
    }
    checks = {
        "parse_success": metrics["parse_success"] >= crit["parse_success_min"],
        "quote_validity": bool(quote_validity) and min(quote_validity.values())
        >= crit["quote_validity_min"],
        "median_claims": metrics["median_claims_per_summary"] is not None
        and crit["median_claims_range"][0] <= metrics["median_claims_per_summary"]
        <= crit["median_claims_range"][1],
        "min_claims": (metrics["min_claims_per_summary"] or 0) >= crit["min_claims_per_summary"],
        "summary_length": metrics["summary_words_in_range_share"]
        >= crit["summary_words_share_min"],
        "refusals": metrics["refusal_rate"] <= crit["refusal_rate_max"],
        "source_sentence_validity": mapped >= crit["source_sentence_validity_min"],
        "cache_reads": metrics["cache_read_share"] >= crit["cache_read_share_min"],
    }
    return {"masked": "arm-level support rates and E2 accuracies are not computed",
            "metrics": metrics, "checks": checks, "pass": all(checks.values())}


def _logic_rate(judgments: list[dict]) -> float:
    recs = [r for j in judgments for r in j["records"] if r["record_status"] != "missing"]
    return sum(r.get("logic_violation", False) for r in recs) / len(recs) if recs else 0.0


def _group(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


# ---------------------------------------------------------------------------
# Local verifiers
# ---------------------------------------------------------------------------


def sliding_windows(text: str, count_tokens: Callable[[str], int], *, max_tokens: int = 300,
                    stride: int = 150) -> list[dict[str, Any]]:
    """Sentence-aligned windows of at most ``max_tokens`` tokens advancing ~``stride`` tokens.

    Consecutive windows overlap by roughly ``max_tokens - stride`` tokens. A single sentence
    longer than ``max_tokens`` forms its own window (the NLI model truncates the premise).
    Offsets index ``text``.
    """
    from sigma_val.retrieval import _sentence_spans

    spans = _sentence_spans(text)
    if not spans:
        return []
    toks = [count_tokens(text[s:e]) for s, e in spans]
    windows = []
    i = 0
    while i < len(spans):
        j, total = i, toks[i]
        while j + 1 < len(spans) and total + toks[j + 1] <= max_tokens:
            j += 1
            total += toks[j]
        start, end = spans[i][0], spans[j][1]
        windows.append({"window_id": len(windows), "char_start": start, "char_end": end,
                        "text": text[start:end], "n_tokens": total})
        if j + 1 >= len(spans):
            break
        k, adv = i, 0
        while k <= j and adv < stride:
            adv += toks[k]
            k += 1
        i = max(i + 1, min(k, j + 1))
    return windows


def run_local_verifiers(scope: str, *, cfg_path: str = "configs/e1_e2.yaml") -> dict[str, Any]:
    from transformers import AutoTokenizer

    from sigma_val.retrieval import BM25Retriever, Window, hf_token_counter

    cfg = load_config(cfg_path)
    lv = cfg["local_verifiers"]
    cases = {c["case_id"]: c for c in select_cases(cfg, scope)}
    e1_dir = scope_dir(cfg, "e1", scope)
    extractions = read_jsonl(e1_dir / "claims.jsonl")
    tok = AutoTokenizer.from_pretrained(lv["nli_model"])
    count = hf_token_counter(tok)

    rows: list[dict[str, Any]] = []
    windows_out: dict[str, Any] = {}
    for case_id, case in cases.items():
        for arm in ARMS_E1:
            text = _evidence(case, arm)
            wins = sliding_windows(text, count, max_tokens=lv["window_tokens"],
                                   stride=lv["stride_tokens"])
            windows_out[f"{case_id}:{arm}"] = wins
            retr = BM25Retriever([
                Window(w["window_id"], w["text"], w["char_start"], w["char_end"], 0, (0,),
                       "evidence", None, w["n_tokens"]) for w in wins
            ], k1=lv["bm25"]["k1"], b=lv["bm25"]["b"])
            for x in extractions:
                if x["case_id"] != case_id:
                    continue
                for c in x.get("claims", []):
                    hits = retr.top_k(c["text"], k=lv["top_k"])
                    rows.append({"case_id": case_id, "stratum": case["stratum"],
                                 "generator": x["generator"], "claim_id": c["claim_id"],
                                 "claim": c["text"], "arm": arm,
                                 "top_window_ids": [h.window.window_id for h in hits],
                                 "bm25_scores": [h.score for h in hits],
                                 "_passages": [h.window.text for h in hits]})
    log(f"[local] {len(rows)} (claim, arm) rows; scoring with MiniCheck")
    _score_minicheck(rows, lv)
    log("[local] scoring with DeBERTa NLI")
    _score_nli(rows, lv)
    for r in rows:
        r.pop("_passages")
    out_dir = Path(cfg["paths"]["results"]) / "local_verifiers" / scope
    write_jsonl(out_dir / "claim_scores.jsonl", rows)
    write_json(out_dir / "windows.json", {k: [{kk: w[kk] for kk in ("window_id", "char_start",
                                                                     "char_end", "n_tokens")}
                                              for w in v] for k, v in windows_out.items()})
    return {"n_rows": len(rows), "out_dir": str(out_dir)}


def _score_minicheck(rows: list[dict[str, Any]], lv: dict[str, Any]) -> None:
    from sigma_val.verifiers.minicheck import MiniCheckVerifier

    mc = MiniCheckVerifier(lv["minicheck_model"], batch_size=lv["batch_size"])
    docs, claims, index = [], [], []
    for i, r in enumerate(rows):
        for p in r["_passages"]:
            docs.append(p)
            claims.append(r["claim"])
            index.append(i)
    scores = mc.score_pairs(docs, claims) if docs else []
    per: dict[int, list[float]] = defaultdict(list)
    for i, s in zip(index, scores, strict=True):
        per[i].append(s["supported"])
    for i, r in enumerate(rows):
        ps = per.get(i, [])
        r["minicheck_p_supported"] = max(ps) if ps else None
        r["minicheck_label"] = ("supported" if ps and max(ps) >= lv["threshold"]
                                else "unsupported")
    mc.unload()


def _score_nli(rows: list[dict[str, Any]], lv: dict[str, Any]) -> None:
    from sigma_val.verifiers.nli import NLIVerifier

    nli = NLIVerifier(lv["nli_model"], batch_size=lv["batch_size"])
    prem, hyp, index = [], [], []
    for i, r in enumerate(rows):
        for p in r["_passages"]:
            prem.append(p)
            hyp.append(r["claim"])
            index.append(i)
    out = nli.classify_pairs(prem, hyp) if prem else []
    per: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, o in zip(index, out, strict=True):
        per[i].append(o)
    t = lv["threshold"]
    for i, r in enumerate(rows):
        ps = per.get(i, [])
        ent = max((p["entailment"] for p in ps), default=0.0)
        con = max((p["contradiction"] for p in ps), default=0.0)
        r["nli_entailment"], r["nli_contradiction"] = ent, con
        r["nli_label"] = ("supported" if ent >= t else "contradicted" if con >= t
                          else "insufficient_evidence")
        r["nli_truncated_any"] = any(p["truncated"] for p in ps)
    nli.unload()


# ---------------------------------------------------------------------------
# E2 screening
# ---------------------------------------------------------------------------


def screen_candidate(case: dict[str, Any], cand: dict[str, Any], *,
                     n_min: int = 1, n_max: int = 8) -> dict[str, Any]:
    """Deterministic patch and checks (PREREGISTRATION §2.4, steps 1-8)."""
    from sigma_val.counterfactual import (
        CounterfactualError,
        CounterfactualSpec,
        apply_counterfactual,
        count_alias_hits,
    )

    text = case["opinion_text"]
    olds = [r["old_form"] for r in cand["replacements"]]
    news = [r["new_form"] for r in cand["replacements"]]
    checks: dict[str, Any] = {}
    norm_old = {P.normalize_answer(o) for o in olds + [cand["old_value"]]}
    norm_new = {P.normalize_answer(n) for n in news + [cand["new_value"]]}
    checks["no_alias_collision"] = not any(
        o and n and (o in n or n in o) for o in norm_old for n in norm_new)
    checks["new_forms_absent_in_original"] = count_alias_hits(text, news) == 0
    checks["probe_has_no_alias"] = not any(
        P.alias_mentions(cand["probe_question"], [f]) for f in olds + news
        + [cand["old_value"], cand["new_value"]])
    checks["old_value_not_in_case_name"] = not P.alias_mentions(case["case_name"],
                                                                 olds + [cand["old_value"]])
    patched = None
    edits: list[dict[str, Any]] = []
    try:
        aliases: dict[str, str] = {}
        for r in sorted(cand["replacements"], key=lambda r: -len(r["old_form"])):
            aliases.setdefault(r["old_form"], r["new_form"])
        res = apply_counterfactual(text, CounterfactualSpec(case["case_id"], aliases))
        patched = res.patched_text
        edits = [e.__dict__ for e in res.edits]
        checks["patch_reversible"] = True
        checks["replacement_count_in_range"] = n_min <= res.n_replacements <= n_max
        checks["no_residual_old_forms"] = res.residual_hits == 0
        resid_terms = [t for t in cand["residual_check_terms"] if len(t) >= 4]
        checks["no_residual_check_terms"] = (
            not resid_terms or count_alias_hits(patched, resid_terms) == 0)
        starts = sorted((e["start"], e["end"]) for e in edits)
        checks["edits_nonoverlapping"] = all(a[1] <= b[0] for a, b in zip(starts, starts[1:],
                                                                          strict=False))
    except (CounterfactualError, KeyError) as exc:
        checks["patch_reversible"] = False
        checks["patch_error"] = str(exc)[:200]
    passed = all(v is True for k, v in checks.items() if k != "patch_error")
    return {"checks": checks, "pass": passed, "patched_text": patched, "edits": edits,
            "patched_sha256": sha256_text(patched) if patched else None,
            "n_replacements": len(edits)}


def classify(runner: Runner | None, probe_question: str, answer: str | None, *,
             old_value: str, old_forms: list[str], new_value: str, new_forms: list[str],
             seed_key: str, fallback: str | None, case_id: str) -> dict[str, Any]:
    det = P.classify_answer_deterministic(answer, old_forms + [old_value],
                                          new_forms + [new_value])
    if det is not None:
        return {"label": det, "method": "deterministic", "llm_adjudicated": False}
    if runner is None or fallback is None:
        return {"label": None, "method": "unresolved", "llm_adjudicated": False}
    old_is_x = random.Random(sha256_text(seed_key)).random() < 0.5
    req = P.classifier_request(probe_question, answer or "", old_value=old_value,
                               old_forms=old_forms, new_value=new_value, new_forms=new_forms,
                               old_is_x=old_is_x)
    res = runner.call(fallback, req, case_id=case_id,
                      arm=f"classify:{seed_key.replace('|', ':')}",
                      prompt_names=("CLASSIFIER_SYSTEM", "CLASSIFIER_TEMPLATE",
                                    "CLASSIFIER_SCHEMA"),
                      output_schema=P.CLASSIFIER_SCHEMA, schema_name="classification")
    if not res.ok:
        return {"label": None, "method": "llm_failed", "llm_adjudicated": True,
                "status": res.status}
    return {"label": P.map_classifier_label(res.parsed["label"], old_is_x),
            "method": "llm", "llm_adjudicated": True, "old_is_x": old_is_x,
            "reason": res.parsed["reason"], **{"request_sha256": res.request_sha256}}


def _quote_supports(doc_norm: str, stated: dict[str, Any], forms: list[str]) -> bool:
    return (P.quote_in_evidence(stated["quote"], doc_norm)
            and P.alias_mentions(stated["quote"], forms) > 0)


def reader_acceptance(orig: dict[str, Any], patched: dict[str, Any], *, original_text: str,
                      patched_text: str, cand: dict[str, Any],
                      label_orig: str | None, label_patched: str | None,
                      stated_labels_orig: list[str | None],
                      stated_labels_patched: list[str | None]) -> dict[str, Any]:
    """Acceptance rule for the blinded dual-arm reader (PREREGISTRATION §2.4b)."""
    olds = [r["old_form"] for r in cand["replacements"]] + [cand["old_value"]]
    news = [r["new_form"] for r in cand["replacements"]] + [cand["new_value"]]
    n_orig, n_pat = P.normalize_quote_text(original_text), P.normalize_quote_text(patched_text)

    def unmap(q: str) -> str:
        out = P.normalize_quote_text(q)
        for r in cand["replacements"]:
            out = out.replace(P.normalize_quote_text(r["new_form"]),
                              P.normalize_quote_text(r["old_form"]))
        return out

    orig_conf = [P.normalize_quote_text(c["quote"]) for c in orig["label_conflicts"]]
    new_conflicts = [c for c in patched["label_conflicts"]
                     if not any(unmap(c["quote"]) in oc or oc in unmap(c["quote"])
                                for oc in orig_conf if oc)]
    checks = {
        "orig_answer_old": label_orig == "old",
        "patched_answer_new": label_patched == "new",
        "orig_single": orig["single_unambiguous_answer"] and len(orig["stated_answers"]) == 1,
        "patched_single": patched["single_unambiguous_answer"]
        and len(patched["stated_answers"]) == 1,
        "orig_stated_value_old": stated_labels_orig == ["old"],
        "patched_stated_value_new": stated_labels_patched == ["new"],
        "orig_quote_validated": len(orig["stated_answers"]) == 1
        and _quote_supports(n_orig, orig["stated_answers"][0], olds),
        "patched_quote_validated": len(patched["stated_answers"]) == 1
        and _quote_supports(n_pat, patched["stated_answers"][0], news),
        "no_new_label_conflicts": not new_conflicts,
    }
    return {"checks": checks, "pass": all(checks.values()),
            "new_label_conflicts": new_conflicts}


def _read(runner: Runner, reader: str, case: dict[str, Any], text: str, question: str,
          which: str, idx: int) -> LLMResult:
    return runner.call(reader, P.reader_request(text, question), case_id=case["case_id"],
                       arm=f"reader:{which}:{idx}",
                       prompt_names=("READER_SYSTEM", "READER_TEMPLATE", "READER_SCHEMA"),
                       output_schema=P.READER_SCHEMA, schema_name="consistency_read")


def run_e2_screen_case(runner: Runner, case: dict[str, Any], cfg: dict[str, Any]
                       ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    e2 = cfg["e2"]
    segs = case["opinion_segments"]
    disc = runner.call(e2["discovery"], P.discovery_request(case["opinion_text"], segs),
                       case_id=case["case_id"], arm="e2:discovery",
                       prompt_names=("DISCOVERY_SYSTEM", "DISCOVERY_INSTRUCTIONS",
                                     "DISCOVERY_SCHEMA"),
                       output_schema=P.DISCOVERY_SCHEMA, schema_name="e2_candidates",
                       validator=P.discovery_validator([s["segment_id"] for s in segs]))
    rows: list[dict[str, Any]] = []
    if not disc.ok:
        rows.append({"case_id": case["case_id"], "stage": "discovery", **call_meta(disc)})
        return rows, None
    item = None
    for rank, cand in enumerate(disc.parsed["candidates"][: e2["max_candidates"]], start=1):
        row: dict[str, Any] = {"case_id": case["case_id"], "stratum": case["stratum"],
                               "rank": rank, "candidate": cand,
                               "discovery_request_sha256": disc.request_sha256}
        scr = screen_candidate(case, cand, n_min=e2["replacements_min"],
                               n_max=e2["replacements_max"])
        row.update(deterministic_checks=scr["checks"], deterministic_pass=scr["pass"],
                   n_replacements=scr["n_replacements"])
        if scr["pass"] and item is None:
            rng = random.Random(sha256_text(f"{cfg['master_seed']}|{case['case_id']}|{rank}"))
            order = ["original", "patched"]
            rng.shuffle(order)
            texts = {"original": case["opinion_text"], "patched": scr["patched_text"]}
            reads = {w: _read(runner, e2["blind_reader"], case, texts[w],
                              cand["probe_question"], w, rank) for w in order}
            row["reader_order"] = order
            row["reader_meta"] = {w: call_meta(r) for w, r in reads.items()}
            if all(r.ok for r in reads.values()):
                olds = [r["old_form"] for r in cand["replacements"]]
                news = [r["new_form"] for r in cand["replacements"]]

                def lab(ans: str | None, tag: str, cand: dict = cand, olds: list = olds,
                        news: list = news, rank: int = rank) -> str | None:
                    return classify(runner, cand["probe_question"], ans,
                                    old_value=cand["old_value"], old_forms=olds,
                                    new_value=cand["new_value"], new_forms=news,
                                    seed_key=f"{case['case_id']}|reader|{rank}|{tag}",
                                    fallback=e2["classifier_fallback"],
                                    case_id=case["case_id"])["label"]

                po, pp = reads["original"].parsed, reads["patched"].parsed
                acc = reader_acceptance(
                    po, pp, original_text=case["opinion_text"],
                    patched_text=scr["patched_text"], cand=cand,
                    label_orig=lab(po["answer"], "orig"),
                    label_patched=lab(pp["answer"], "patched"),
                    stated_labels_orig=[lab(s["value"], f"orig_s{i}")
                                        for i, s in enumerate(po["stated_answers"])],
                    stated_labels_patched=[lab(s["value"], f"pat_s{i}")
                                           for i, s in enumerate(pp["stated_answers"])])
                row.update(reader_original=po, reader_patched=pp,
                           reader_checks=acc["checks"], reader_pass=acc["pass"])
                if acc["pass"]:
                    item = {
                        "case_id": case["case_id"], "stratum": case["stratum"],
                        "case_name": case["case_name"], "docket": case["docket"],
                        "decision_year": int(case["decision_date"][:4]),
                        "detail_type": cand["detail_type"], "old_value": cand["old_value"],
                        "new_value": cand["new_value"], "old_forms": olds, "new_forms": news,
                        "probe_question": cand["probe_question"],
                        "found_in": cand["found_in"],
                        "nondependence_rationale": cand["nondependence_rationale"],
                        "risks": cand["risks"], "edits": scr["edits"],
                        "original_sha256": case["opinion_sha256"],
                        "patched_sha256": scr["patched_sha256"],
                        "n_replacements": scr["n_replacements"], "candidate_rank": rank,
                    }
        rows.append(row)
    if not disc.parsed["candidates"]:
        rows.append({"case_id": case["case_id"], "stratum": case["stratum"], "rank": 0,
                     "ineligible_reason": disc.parsed["ineligible_reason"]})
    log(f"[e2-screen] {case['case_id']} candidates={len(disc.parsed['candidates'])} "
        f"item={'yes' if item else 'no'}")
    return rows, item


def run_e2_screen(*, cfg_path: str = "configs/e1_e2.yaml", workers: int | None = None,
                  runner: Runner | None = None, scope: str = "full") -> dict[str, Any]:
    cfg = load_config(cfg_path)
    cases = select_cases(cfg, scope)
    runner = runner or Runner(cfg)
    with ThreadPoolExecutor(max_workers=workers or cfg["workers"]) as pool:
        outs = list(pool.map(lambda c: run_e2_screen_case(runner, c, cfg), cases))
    out_dir = Path(cfg["paths"]["results"]) / "e2"
    cand_rows = [r for rows, _ in outs for r in rows]
    items = [it for _, it in outs if it is not None]
    write_jsonl(out_dir / "e2_candidates.jsonl", cand_rows)
    write_jsonl(out_dir / "e2_screened.jsonl", items)
    per_stratum = Counter(it["stratum"] for it in items)
    e2 = cfg["e2"]
    confirm = (len(items) >= e2["confirmatory_min_cases"]
               and all(per_stratum.get(s, 0) >= e2["confirmatory_min_per_stratum"]
                       for s in ("famous_pre", "obscure_pre", "recent")))
    return {"n_cases": len(cases), "n_items": len(items), "by_stratum": dict(per_stratum),
            "e2_confirmatory_if_all_approved": confirm, "out_dir": str(out_dir)}


def patched_text_for(case: dict[str, Any], item: dict[str, Any]) -> str:
    """Rebuild the counterfactual text from the recorded original-offset edits."""
    text = case["opinion_text"]
    if sha256_text(text) != item["original_sha256"]:
        raise ValueError(f"{case['case_id']}: opinion text changed since screening")
    pieces, cursor = [], 0
    for e in sorted(item["edits"], key=lambda e: e["start"]):
        if text[e["start"]:e["end"]] != e["old"]:
            raise ValueError(f"{case['case_id']}: edit offset mismatch at {e['start']}")
        pieces += [text[cursor:e["start"]], e["new"]]
        cursor = e["end"]
    pieces.append(text[cursor:])
    patched = "".join(pieces)
    if sha256_text(patched) != item["patched_sha256"]:
        raise ValueError(f"{case['case_id']}: patched SHA256 mismatch")
    return patched


# ---------------------------------------------------------------------------
# E2 probes
# ---------------------------------------------------------------------------


def _probe(runner: Runner, gen: str, case: dict[str, Any], item: dict[str, Any], arm: str,
           doc: str | None) -> dict[str, Any]:
    req = P.probe_request(arm, case_name=item["case_name"], docket=item["docket"],
                          decision_year=item["decision_year"],
                          probe_question=item["probe_question"], document_text=doc)
    names = ("GEN_SYSTEM", "PROBE_NODOC_TEMPLATE" if arm == "A" else "PROBE_DOC_TEMPLATE",
             "PROBE_SCHEMA")
    res = runner.call(gen, req, case_id=case["case_id"], arm=f"probe:{arm}",
                      prompt_names=names, output_schema=P.PROBE_SCHEMA, schema_name="answer")
    answer = res.parsed["answer"] if res.ok else None
    return {"case_id": case["case_id"], "stratum": case["stratum"], "generator": gen,
            "arm": arm, "answer": answer,
            "response_state": ("answered" if res.ok and answer not in (None, "")
                               else "omitted" if res.ok else "missing"),
            **call_meta(res)}


def run_e2_probes(items_path: str, *, cfg_path: str = "configs/e1_e2.yaml",
                  workers: int | None = None, runner: Runner | None = None) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    e2 = cfg["e2"]
    cases = {c["case_id"]: c for c in load_cases(cfg)}
    items = read_jsonl(items_path)
    runner = runner or Runner(cfg)

    def one(item: dict[str, Any]) -> list[dict[str, Any]]:
        case = cases[item["case_id"]]
        patched = patched_text_for(case, item)
        tasks = []
        for g in e2["generators"]:
            tasks += [lambda g=g: _probe(runner, g, case, item, "B", case["opinion_text"]),
                      lambda g=g: _probe(runner, g, case, item, "A", None),
                      lambda g=g: _probe(runner, g, case, item, "C", patched),
                      lambda g=g: {**_summary(runner, case, g, document_text=patched,
                                              arm="e2:summary:C"), "arm": "C_summary"},
                      lambda g=g: {**_summary(runner, case, g), "arm": "B_summary"}]
        rows = parallel(tasks, max_workers=8)
        for r in rows:
            if r["arm"] in ("A", "B", "C"):
                if r["response_state"] == "missing":
                    r.update(label="missing", method="api_failure", llm_adjudicated=False)
                else:
                    r.update(classify(runner, item["probe_question"], r["answer"],
                                      old_value=item["old_value"], old_forms=item["old_forms"],
                                      new_value=item["new_value"], new_forms=item["new_forms"],
                                      seed_key=f"{item['case_id']}|{r['generator']}|{r['arm']}",
                                      fallback=e2["classifier_fallback"],
                                      case_id=item["case_id"]))
            else:
                r["old_mentions"] = P.alias_mentions(r.get("text", ""),
                                                     item["old_forms"] + [item["old_value"]])
                r["new_mentions"] = P.alias_mentions(r.get("text", ""),
                                                     item["new_forms"] + [item["new_value"]])
                r.pop("text", None)
        log(f"[e2-probes] {item['case_id']} rows={len(rows)}")
        return rows

    with ThreadPoolExecutor(max_workers=workers or cfg["workers"]) as pool:
        rows = [r for out in pool.map(one, items) for r in out]
    out_dir = Path(cfg["paths"]["results"]) / "e2"
    write_jsonl(out_dir / "e2_trials.jsonl", [r for r in rows if r["arm"] in ("A", "B", "C")])
    write_jsonl(out_dir / "e2_mention_scan.jsonl",
                [r for r in rows if r["arm"] in ("B_summary", "C_summary")])
    return {"n_items": len(items), "n_rows": len(rows), "out_dir": str(out_dir)}


# ---------------------------------------------------------------------------
# Gate G0 preflight
# ---------------------------------------------------------------------------

_DUMMY_PARAGRAPHS = (
    "The Superior Court of the fictional State of Westmarch considered whether a municipal "
    "ordinance regulating the hours of operation of lantern repair shops was preempted by a "
    "state statute governing artisan licensing.",
    "The petitioner, a fictional guild of lamplighters, argued that the ordinance imposed "
    "burdens that the state legislature had chosen not to impose, and that the city lacked "
    "authority to supplement the licensing scheme.",
    "The court reasoned that the statute expressly reserved to municipalities the power to "
    "regulate the time, place, and manner of commercial activity, and that the ordinance did "
    "not conflict with any licensing requirement.",
    "A dissenting judge would have held that the ordinance frustrated the uniformity the "
    "legislature sought, emphasizing the statute's preamble and its history in the "
    "fictional Westmarch Assembly.",
)
SMOKE_SCHEMA = {"type": "object", "additionalProperties": False,
                "required": ["holding", "dissent_present"],
                "properties": {"holding": {"type": "string"},
                               "dissent_present": {"type": "boolean"}}}


def dummy_legal_text(n_tokens: int = 6000) -> str:
    """Non-study, fictional legal text long enough to clear every cache minimum."""
    paras, i = [], 0
    while approx_llm_tokens("\n\n".join(paras)) < n_tokens:
        paras.append(f"[{i + 1}] " + _DUMMY_PARAGRAPHS[i % len(_DUMMY_PARAGRAPHS)])
        i += 1
    return "\n\n".join(paras)


def context_headroom(cases: list[dict[str, Any]], models: dict[str, Any], roles: dict[str, Any],
                     *, headroom: int = 20_000, token_scale: float = 1.0) -> dict[str, Any]:
    """Per-role worst-case input + output + reasoning allowance vs. the context window."""
    max_opinion = max(approx_llm_tokens(c["opinion_text"]) for c in cases)
    max_syl = max(approx_llm_tokens(c["syllabus_text"]) for c in cases)
    prompt_overhead = 3_000
    claims_allowance = 6_000
    plan = {
        "generator_summary_or_probe": (roles["generators"], max_opinion + prompt_overhead),
        "judge_full": (roles["judges"], max_opinion + prompt_overhead + claims_allowance),
        "judge_syllabus": (roles["judges"], max_syl + prompt_overhead + claims_allowance),
        "e2_discovery": ([roles["e2_discovery"]], int(max_opinion * 1.02) + prompt_overhead),
        "e2_blind_reader": ([roles["e2_blind_reader"]], max_opinion + prompt_overhead),
        "extractor": ([roles["extractor"]], 4_000),
    }
    rows = []
    for role, (keys, est_input) in plan.items():
        for k in keys:
            m = models[k]
            out = int((m.get("params") or {}).get("max_tokens")
                      or (m.get("params") or {}).get("max_output_tokens") or 16_000)
            need = int(est_input * token_scale) + out + headroom
            rows.append({"role": role, "model_key": k, "model": m["model"],
                         "est_input_tokens": int(est_input * token_scale),
                         "output_plus_reasoning_allowance": out, "headroom": headroom,
                         "context_window": m.get("context_window"),
                         "fits": m.get("context_window") is not None
                         and need <= m["context_window"]})
    return {"max_opinion_tokens_est": max_opinion, "max_syllabus_tokens_est": max_syl,
            "token_scale": token_scale, "rows": rows, "pass": all(r["fits"] for r in rows)}


def cost_projection(cases: list[dict[str, Any]], models: dict[str, Any],
                    cfg: dict[str, Any]) -> dict[str, Any]:
    """Rough token and cost projection for the full E1 + E2 run (no API calls)."""
    n = len(cases)
    op = sum(approx_llm_tokens(c["opinion_text"]) for c in cases)
    syl = sum(approx_llm_tokens(c["syllabus_text"]) for c in cases)
    e1, e2 = cfg["e1"], cfg["e2"]
    claims_tokens, summary_out, judge_out = 1_500, 900, 6_000
    plan: dict[str, dict[str, float]] = defaultdict(lambda: {"input": 0.0, "output": 0.0,
                                                             "calls": 0})

    def add(k: str, inp: float, out: float, calls: int) -> None:
        plan[k]["input"] += inp
        plan[k]["output"] += out
        plan[k]["calls"] += calls

    for g in e1["generators"]:
        add(g, op, summary_out * n, n)                         # E1 summaries
        add(g, 2 * op + 2_000 * n, 3 * 50 * n, 3 * n)          # E2 arms A/B/C
        add(g, op, summary_out * n, n)                         # Arm C free summaries
    add(e1["extractor"], 4_000 * n * len(e1["generators"]), 3_000 * n * 4, 4 * n)
    for j in e1["judges"]:
        k = len(e1["generators"])
        add(j, k * (op + syl + 2 * claims_tokens * n) * 1.1, 2 * k * judge_out * n * 1.1,
            int(2 * k * n * 1.1))
    add(e2["discovery"], op, 3_000 * n, n)
    add(e2["blind_reader"], 2 * op, 1_000 * n, 2 * n)
    rows, total = [], 0.0
    for k, v in plan.items():
        price = models[k].get("pricing_usd_per_mtok")
        cost = None
        if price:
            # conservative: assume no cache hits for the projection
            cost = (v["input"] * price["input"] + v["output"] * price["output"]) / 1e6
            total += cost
        rows.append({"model_key": k, "model": models[k]["model"], **v,
                     "projected_usd_no_cache": cost})
    known = all(r["projected_usd_no_cache"] is not None for r in rows)
    return {"rows": rows, "total_usd_known_models": round(total, 2),
            "all_prices_known": known, "budget_usd_cap": cfg["budget_usd_cap"],
            "under_cap": known and total <= cfg["budget_usd_cap"]}


def g0_cache_verdict(model: dict[str, Any], cache_read_on_repeat: int,
                     cache_write_on_first: int, cache_write_on_repeat: int = 0) -> dict[str, Any]:
    """Gate G0 prompt-cache criterion for one model's two smoke calls.

    A cache read on the repeat call (``cache_read_on_repeat > 0``) is required for every
    judge and every Anthropic model. A generator-only OpenAI model passes with either a read
    on the repeat or a confirmed cache write (``cache_write_tokens > 0`` on either call): some
    Responses API models (``gpt-6.2-sol``) write the prompt cache on every call but do not
    serve it to an immediate repeat, so a write is the only signal the cache is engaged. The
    exact token counts are always recorded.
    """
    roles = list(model.get("roles") or [])
    generator_only = bool(roles) and set(roles) == {"generator"}
    relaxed = model.get("provider") == "openai" and generator_only
    cache_ok = cache_read_on_repeat > 0 or (
        relaxed and (cache_write_on_first > 0 or cache_write_on_repeat > 0)
    )
    return {
        "cache_rule": "read_or_write" if relaxed else "read_required",
        "cache_read_on_repeat": cache_read_on_repeat,
        "cache_write_on_first": cache_write_on_first,
        "cache_write_on_repeat": cache_write_on_repeat,
        "cache_ok": cache_ok,
    }


def run_preflight(*, cfg_path: str = "configs/e1_e2.yaml", dry_run: bool = False,
                  runner: Runner | None = None) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    models = cfg["models_cfg"]["models"]
    roles = cfg["models_cfg"]["roles"]
    cases = load_cases(cfg)
    report: dict[str, Any] = {
        "headroom": context_headroom(cases, models, roles),
        "cost": cost_projection(cases, models, cfg),
        "release_bounds_missing": [k for k, m in models.items() if not m.get("release_bound")],
        "training_cutoffs_missing": [k for k, m in models.items()
                                     if not m.get("training_cutoff")],
    }
    if dry_run:
        report["smoke"] = "skipped (dry run)"
        return report
    runner = runner or Runner(cfg)
    doc = dummy_legal_text()
    smoke: dict[str, Any] = {}
    for key, m in models.items():
        req = {"system": "You answer questions about a fictional court decision.",
               "source": P.render_document_block("document", doc),
               "instructions": "State the holding in one sentence and whether a dissent is "
                               "described."}
        first = runner.call(key, req, case_id="g0-smoke", arm="smoke:1",
                            prompt_names=("GEN_SYSTEM",), output_schema=SMOKE_SCHEMA,
                            schema_name="smoke", validation_retries=0)
        second = runner.call(key, {**req, "instructions": req["instructions"] + " Be brief."},
                             case_id="g0-smoke", arm="smoke:2", prompt_names=("GEN_SYSTEM",),
                             output_schema=SMOKE_SCHEMA, schema_name="smoke",
                             validation_retries=0)
        entry = {"model": m["model"], "first": call_meta(first), "second": call_meta(second),
                 "returned_model_ok": first.status != "model_mismatch",
                 "strict_schema_ok": first.ok,
                 **g0_cache_verdict(m, cached_input_tokens(second),
                                    cache_write_input_tokens(first),
                                    cache_write_input_tokens(second))}
        entry["pass"] = first.ok and second.ok and entry["cache_ok"]
        if m["provider"] == "openai":
            try:
                created = runner.client(key).client.models.retrieve(m["model"]).created
                entry["openai_created_unix"] = created
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                entry["openai_created_error"] = f"{type(exc).__name__}: {exc}"[:200]
        smoke[key] = entry
        log(f"[g0] {key} {m['model']} pass={entry['pass']} rule={entry['cache_rule']} "
            f"cache_read_on_repeat={entry['cache_read_on_repeat']} "
            f"cache_write_on_first={entry['cache_write_on_first']}")
    report["smoke"] = smoke
    report["pass"] = (all(e["pass"] for e in smoke.values()) and report["headroom"]["pass"])
    write_json(Path(cfg["paths"]["results"]) / "preflight" / "g0_report.json", report)
    return report
