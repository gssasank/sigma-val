"""Post-hoc Gate G6 sensitivity checks on the saved E1 results.

Everything here is computed after unblinding and is reported as sensitivity analysis, never
as a replacement for the preregistered primary estimate. Inputs (read-only):
``results/e1/full/{summaries,claims,judgments}.jsonl`` (or their ``.jsonl.gz`` archives),
``results/local_verifiers/full/claim_scores.jsonl[.gz]`` and ``results/analysis/summary.json``.
Output: ``results/analysis/g6_sensitivity.json``.

    uv run --extra cu130 python scripts/g6_sensitivity.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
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
    ranking_survival,
    rate_diff,
    theta1_block,
)
from sigma_val.pipeline import load_config, read_jsonl  # noqa: E402

RESULTS = ROOT / "results"
E1 = RESULTS / "e1" / "full"
GENERATORS = ["opus55", "haiku45", "sol62", "mini54"]
JUDGES = ["sonnet55", "gpt55"]
CORRUPTED = ("scotus-2009-08-205", "mini54")  # Citizens United; the call carried no document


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


def generator_support(paired: list[dict], g: str) -> dict:
    sub = [p for p in paired if p["generator"] == g]
    out = {}
    for arm in ("SYL", "FULL"):
        vals, _, _ = case_values(sub, lambda obs, arm=arm: float(
            np.mean([o[arm] == "supported" for o in obs])))
        out[arm] = pct(np.mean(vals))
    return out


def claim_density(paired: list[dict], summaries: list[dict]) -> dict:
    """Per-summary claim counts by SYL/FULL verdict pattern, averaged over judges."""
    words = {(s["case_id"], s["generator"]): s["word_count"] for s in summaries}
    units: dict[tuple, list[dict]] = defaultdict(list)
    for p in paired:
        units[(p["case_id"], p["generator"], p["judge"])].append(p)
    out = {}
    for g in GENERATORS:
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


def raw_judge_agreement(rows: list[dict]) -> dict:
    out = {}
    for arm in ("SYL", "FULL"):
        units: dict[tuple, dict[str, str]] = defaultdict(dict)
        for r in rows:
            if r["arm"] == arm and r["verdict"] in VERDICTS:
                units[(r["case_id"], r["generator"], r["claim_id"])][r["judge"]] = r["verdict"]
        both = [u for u in units.values() if all(j in u for j in JUDGES)]
        out[arm] = {"raw_agreement_pct": pct(np.mean([u[JUDGES[0]] == u[JUDGES[1]]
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


def exposure_interaction(paired: list[dict]) -> dict:
    """Stratum x generator-group difference-in-differences of theta_1 (pp).

    ``provably_unseen`` is exactly recent x {haiku45, mini54}, so the exposure contrast is
    stratum plus generator plus this interaction.
    """
    low = {"haiku45", "mini54"}

    def th(recent: bool, in_low: bool) -> float:
        sub = [p for p in paired if (p["stratum"] == "recent") == recent
               and (p["generator"] in low) == in_low]
        vals, _, _ = case_values(sub, rate_diff("supported", +1))
        return float(np.mean(vals))

    cells = {f"{'recent' if r else 'pre'}|{'haiku45+mini54' if g else 'opus55+sol62'}":
             round(th(r, g), 2) for r in (True, False) for g in (True, False)}
    did = (th(True, True) - th(False, True)) - (th(True, False) - th(False, False))
    return {"theta1_cells_pp": cells, "interaction_pp": round(did, 2)}


META = re.compile(r"(text|excerpt|opinion|document|summary)[^.]{0,40}\b(does not|doesn't|do not)"
                  r"\b[^.]{0,30}\b(give|list|state|provide|identify|include|specify|report|"
                  r"indicate|say)[^.]*\.", re.I)


def stripped_text_statements(summaries: list[dict]) -> dict:
    """Summaries whose Case heading says the (syllabus-stripped) text omits something."""
    out = {}
    for g in GENERATORS:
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


def local_verifier_ranking(scores: list[dict]) -> dict:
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
                      for g in GENERATORS}
            weighted = {g: pct(np.mean([np.mean(v) for (_c, gg), v in per.items() if gg == g]))
                        for g in GENERATORS}
            res[arm] = {"claim_pooled": dict(sorted(pooled.items(), key=lambda kv: -kv[1])),
                        "case_weighted": dict(sorted(weighted.items(), key=lambda kv: -kv[1]))}
        out[field] = res
    return out


def main() -> None:
    cfg = load_config(ROOT / "configs" / "e1_e2.yaml")
    acfg = cfg["analysis"]
    summaries = read_jsonl(E1 / "summaries.jsonl")
    extractions = read_jsonl(E1 / "claims.jsonl")
    judgments = read_jsonl(E1 / "judgments.jsonl")
    if not judgments:
        raise SystemExit("results/e1/full/judgments.jsonl(.gz) not found")

    rows = flatten_judgments(judgments)
    paired = pair_arms(rows)
    attach_claim_attrs(paired, claim_index(extractions))
    clean = [p for p in paired if (p["case_id"], p["generator"]) != CORRUPTED]

    # Corrupted unit: summary call logged with almost no input tokens.
    bad = next(s for s in summaries if (s["case_id"], s["generator"]) == CORRUPTED)
    bad_obs = [p for p in paired if (p["case_id"], p["generator"]) == CORRUPTED]

    # Never-retried call pairs (both arms answered on the first attempt).
    retries = {(j["case_id"], j["generator"], j["judge"], j["arm"]): j.get("n_retries", 0)
               for j in judgments if not j.get("retest")}
    pairs = {k[:3] for k in retries}
    never = {k for k in pairs if retries.get((*k, "SYL"), 0) == 0
             and retries.get((*k, "FULL"), 0) == 0}
    never_paired = [p for p in paired if (p["case_id"], p["generator"], p["judge"]) in never]

    rs_clean = ranking_survival(clean, GENERATORS, acfg)
    out = {
        "label": "post-hoc G6 sensitivity; the preregistered primary estimate is unchanged",
        "corrupted_unit": {
            "case_id": CORRUPTED[0], "generator": CORRUPTED[1],
            "summary_input_tokens": bad["usage"]["input_tokens"],
            "summary_word_count": bad["word_count"],
            "summary_opening": bad["text"][:80],
            "n_claims": len(bad_obs) // len(JUDGES),
            "n_paired_observations": len(bad_obs),
            "sections": sorted({p["source_section"] for p in bad_obs}),
            "supported_pct": {arm: pct(np.mean([p[arm] == "supported" for p in bad_obs]))
                              for arm in ("SYL", "FULL")},
        },
        "theta1_as_run": theta1_block(paired, acfg)["theta1"],
        "theta1_excluding_corrupted_unit": theta1_block(clean, acfg)["theta1"],
        "mini54_excluding_corrupted_unit": {
            "support_pct": generator_support(clean, "mini54"),
            "theta1": theta1_block([p for p in clean if p["generator"] == "mini54"],
                                   acfg)["theta1"],
        },
        "full_gaps_pp": {
            "as_run": {f"{a}-{b}": gap_full(paired, a, b, acfg)
                       for a, b in (("opus55", "mini54"), ("sol62", "mini54"),
                                    ("opus55", "sol62"))},
            "excluding_corrupted_unit": {f"{a}-{b}": gap_full(clean, a, b, acfg)
                                         for a, b in (("opus55", "mini54"),
                                                      ("sol62", "mini54"))},
        },
        "ranking_survival_excluding_corrupted_unit": {
            "tau_b": rs_clean.get("tau_b"),
            "inversions": rs_clean.get("inversions"),
        },
        "never_retried_pairs": {"n_pairs": len(never), "of": len(pairs),
                                "theta1": theta1_block(never_paired, acfg)["theta1"]},
        "delta_contradicted_by_heading": contradicted_by_case_heading(paired, acfg),
        "claim_density": claim_density(paired, summaries),
        "raw_judge_agreement": raw_judge_agreement(rows),
        "exposure_stratum_generator_interaction": exposure_interaction(paired),
        "stripped_text_statements_in_case_heading": stripped_text_statements(summaries),
        "logic_violation_rate": logic_violation_rates(judgments),
    }
    scores = read_jsonl(RESULTS / "local_verifiers" / "full" / "claim_scores.jsonl")
    if scores:
        out["local_verifier_contradiction_baselines"] = local_verifier_baselines(scores)
        out["local_verifier_generator_support_pct"] = local_verifier_ranking(scores)

    path = RESULTS / "analysis" / "g6_sensitivity.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n",
                    encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
