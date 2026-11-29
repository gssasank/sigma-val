"""Post-hoc sensitivity checks on the saved E1 results.

Inputs (read-only): ``results/e1/full/{summaries,claims,judgments}.jsonl[.gz]``,
``results/local_verifiers/full/claim_scores.jsonl[.gz]`` and ``results/analysis/summary.json``.
Output: ``results/analysis/g6_sensitivity.json``.

    uv run --extra cu130 python scripts/g6_sensitivity.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigma_val.analysis import (  # noqa: E402
    VERDICTS,
    attach_claim_attrs,
    boot,
    case_values,
    claim_index,
    flatten_judgments,
    pair_arms,
    theta1_block,
)
from sigma_val.pipeline import load_config, read_jsonl  # noqa: E402

RESULTS = ROOT / "results"
E1 = RESULTS / "e1" / "full"


def pct(x: float) -> float:
    return round(100.0 * float(x), 2)


def gap_full(paired: list[dict], a: str, b: str, acfg: dict) -> dict:
    """FULL support of generator a minus generator b (pp), case-clustered bootstrap."""
    per: dict[tuple, list[bool]] = defaultdict(list)
    strata = {}
    for p in paired:
        if p["generator"] in (a, b):
            per[(p["case_id"], p["generator"], p["judge"])].append(p["FULL"] == "supported")
            strata[p["case_id"]] = p["stratum"]
    by_case: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (c, g, _j), v in per.items():
        by_case[c][g].append(float(np.mean(v)))
    cases = sorted(c for c in by_case if a in by_case[c] and b in by_case[c])
    vals = [100.0 * (np.mean(by_case[c][a]) - np.mean(by_case[c][b])) for c in cases]
    return boot(vals, cases, [strata[c] for c in cases], acfg)


def claim_density(paired: list[dict], summaries: list[dict], generators: list[str]) -> dict:
    """Per-summary claim counts by SYL/FULL verdict pattern, averaged over judges."""
    words = {(s["case_id"], s["generator"]): s["word_count"] for s in summaries}
    units: dict[tuple, list[dict]] = defaultdict(list)
    for p in paired:
        units[(p["case_id"], p["generator"], p["judge"])].append(p)
    out = {}
    for g in generators:
        rows = [obs for (c, gg, _j), obs in units.items() if gg == g]
        syl_sup = np.mean([sum(o["SYL"] == "supported" for o in obs) for obs in rows])
        full_only = np.mean([sum(o["SYL"] != "supported" and o["FULL"] == "supported"
                                 for o in obs) for obs in rows])
        full_uns = np.mean([sum(o["FULL"] != "supported" for o in obs) for obs in rows])
        n = np.mean([len(obs) for obs in rows])
        w = np.mean([v for (c, gg), v in words.items() if gg == g])
        out[g] = {"words_per_summary": round(float(w), 1),
                  "paired_claims_per_summary": round(float(n), 1),
                  "claims_per_100_words": round(float(100 * n / w), 2),
                  "syl_supported": round(float(syl_sup), 1),
                  "full_only_supported": round(float(full_only), 1),
                  "full_unsupported": round(float(full_uns), 1)}
    return out


def raw_judge_agreement(rows: list[dict], judges: list[str]) -> dict:
    out = {}
    for arm in ("SYL", "FULL"):
        units: dict[tuple, dict[str, str]] = defaultdict(dict)
        for r in rows:
            if r["arm"] == arm and r["verdict"] in VERDICTS:
                units[(r["case_id"], r["generator"], r["claim_id"])][r["judge"]] = r["verdict"]
        both = [u for u in units.values() if all(j in u for j in judges)]
        out[arm] = {"raw_agreement_pct": pct(np.mean([u[judges[0]] == u[judges[1]]
                                                      for u in both])),
                    "n_claims": len(both),
                    "supported_prevalence_pct": pct(np.mean([v == "supported" for u in both
                                                             for v in u.values()]))}
    return out


def contradicted_by_case_heading(paired: list[dict], acfg: dict) -> dict:
    out = {}
    for name, keep in (("case_heading", lambda o: o["source_section"] == "Case"),
                       ("all_other_headings", lambda o: o["source_section"] != "Case")):
        def fn(obs: list[dict], keep=keep) -> float:
            return 100.0 * sum((o["SYL"] == "contradicted") - (o["FULL"] == "contradicted")
                               for o in obs if keep(o)) / len(obs)
        vals, cases, strata = case_values(paired, fn)
        out[name] = boot(vals, cases, strata, acfg)
    return out


def logic_violation_rates(judgments: list[dict]) -> dict:
    def rate(js: list[dict]) -> dict:
        recs = [r for j in js for r in j["records"] if r["record_status"] != "missing"]
        n = sum(bool(r.get("logic_violation")) for r in recs)
        return {"rate_pct": round(100 * n / len(recs), 3), "violations": n, "records": len(recs)}
    return {"main_only": rate([j for j in judgments if not j.get("retest")]),
            "including_retest": rate(judgments)}


def local_verifier_baselines(scores: list[dict]) -> dict:
    out = {}
    for field in ("nli_label", "minicheck_label"):
        for arm in ("SYL", "FULL"):
            labs = [s[field] for s in scores if s.get("arm") == arm and s.get(field)]
            if labs:
                out[f"{field}|{arm}|contradicted_pct"] = pct(np.mean(
                    [v == "contradicted" for v in labs]))
    return out


META = re.compile(r"(text|excerpt|opinion|document|summary)[^.]{0,40}\b(does not|doesn't|do not)"
                  r"\b[^.]{0,30}\b(give|list|state|provide|identify|include|specify|report|"
                  r"indicate|say)[^.]*\.", re.I)


def stripped_text_statements(summaries: list[dict], generators: list[str]) -> dict:
    """Summaries whose Case heading says the (syllabus-stripped) text omits something."""
    out = {}
    for g in generators:
        hits = []
        for s in summaries:
            if s["generator"] != g:
                continue
            head = re.split(r"Factual Background", s["text"])[0]
            sents = [m.group(0) for m in META.finditer(head)]
            if sents:
                hits.append(any(re.search(r"date|decided", x, re.I) for x in sents))
        out[g] = {"summaries": len(hits), "mentioning_decision_date": sum(hits)}
    return out


def local_verifier_ranking(scores: list[dict], generators: list[str]) -> dict:
    """Generator support (%) under each local verifier: claim-pooled and case-weighted."""
    out = {}
    for field in ("minicheck_label", "nli_label"):
        res: dict[str, dict] = {}
        for arm in ("SYL", "FULL"):
            per: dict[tuple, list[bool]] = defaultdict(list)
            for s in scores:
                if s.get("arm") == arm and s.get(field):
                    per[(s["case_id"], s["generator"])].append(s[field] == "supported")
            pooled = {g: pct(np.mean([x for (_c, gg), v in per.items() if gg == g for x in v]))
                      for g in generators}
            weighted = {g: pct(np.mean([np.mean(v) for (_c, gg), v in per.items() if gg == g]))
                        for g in generators}
            res[arm] = {"claim_pooled": dict(sorted(pooled.items(), key=lambda kv: -kv[1])),
                        "case_weighted": dict(sorted(weighted.items(), key=lambda kv: -kv[1]))}
        out[field] = res
    return out


def detect_corrupted_summaries(summaries: list[dict]) -> list[dict]:
    """Flag any summary whose input token count or word count looks severely abnormal."""
    flagged = []
    for s in summaries:
        u = s.get("usage") or {}
        tot_inp = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (
            u.get("cache_creation_input_tokens") or 0)
        if tot_inp < 200 or s.get("word_count", 0) < 100:
            flagged.append({
                "case_id": s["case_id"],
                "generator": s["generator"],
                "total_input_tokens": tot_inp,
                "word_count": s.get("word_count", 0),
                "opening": (s.get("text") or "")[:80],
            })
    return flagged


def main() -> None:
    cfg = load_config(ROOT / "configs" / "e1_e2.yaml")
    acfg = cfg["analysis"]
    generators = list(cfg["e1"]["generators"])
    judges = list(cfg["e1"]["judges"])
    summaries = read_jsonl(E1 / "summaries.jsonl")
    extractions = read_jsonl(E1 / "claims.jsonl")
    judgments = read_jsonl(E1 / "judgments.jsonl")
    if not judgments:
        raise SystemExit("results/e1/full/judgments.jsonl(.gz) not found")

    rows = flatten_judgments(judgments)
    paired = pair_arms(rows)
    attach_claim_attrs(paired, claim_index(extractions))

    # Never-retried call pairs (both arms answered on the first attempt).
    retries = {(j["case_id"], j["generator"], j["judge"], j["arm"]): j.get("n_retries", 0)
               for j in judgments if not j.get("retest")}
    pairs = {k[:3] for k in retries}
    never = {k for k in pairs if retries.get((*k, "SYL"), 0) == 0
             and retries.get((*k, "FULL"), 0) == 0}
    never_paired = [p for p in paired if (p["case_id"], p["generator"], p["judge"]) in never]

    out = {
        "label": "post-hoc sensitivity checks on saved E1 results",
        "corrupted_units": detect_corrupted_summaries(summaries),
        "theta1_as_run": theta1_block(paired, acfg)["theta1"],
        "full_gaps_pp": {f"{a}-{b}": gap_full(paired, a, b, acfg)
                         for a, b in combinations(generators, 2)},
        "never_retried_pairs": {"n_pairs": len(never), "of": len(pairs),
                                "theta1": theta1_block(never_paired, acfg)["theta1"]},
        "delta_contradicted_by_heading": contradicted_by_case_heading(paired, acfg),
        "claim_density": claim_density(paired, summaries, generators),
        "raw_judge_agreement": raw_judge_agreement(rows, judges),
        "stripped_text_statements_in_case_heading": stripped_text_statements(summaries, generators),
        "logic_violation_rate": logic_violation_rates(judgments),
    }
    scores = read_jsonl(RESULTS / "local_verifiers" / "full" / "claim_scores.jsonl")
    if scores:
        out["local_verifier_contradiction_baselines"] = local_verifier_baselines(scores)
        out["local_verifier_generator_support_pct"] = local_verifier_ranking(scores, generators)

    path = RESULTS / "analysis" / "g6_sensitivity.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n",
                    encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
