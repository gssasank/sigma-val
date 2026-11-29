"""Preregistered E1 / E2 analysis (Gate G5 integrity checks first, then one analysis run).

Order of operations in :func:`run_analysis`:

1. G5 integrity. Hard blockers: judgments present; expected-vs-obtained call matrix against
   the 60-case manifest (summaries, extractions, judge calls, E1 test-retest calls, local
   verifier rows, E2 probe trials and mention scans); no duplicate calls; 100% arm-symmetry
   on judge request pairs; claim-ID integrity; failure rate after retries <= 2%; committed
   analysis code. Diagnostic warning (reported, never silently dropped): retry asymmetry by
   arm, tested with an exact discordant-pair McNemar test and an exact paired sign-flip test
   on per-pair retry-count differences.
2. Synthetic planted-effect recovery self-test of the exact estimator code.
3. All preregistered metrics: theta_1 (syllabus-induced support-rate drop) with the mandatory
   Delta_insufficient / Delta_contradicted decomposition and 3x3 transition table on identical
   paired observations and weights; judge transition rate; section and attribution
   contributions; heterogeneity; Krippendorff alpha; Kendall tau-b with survival; family
   preference; sensitivity analyses; local-verifier analogues; retrieval Recall@5; theta_2
   and the E2 secondaries.
4. Exports ``results/analysis/summary.json`` / ``tables.md`` and the stratified 120-claim
   blind human-audit workbooks.

All intervals are case-clustered, within-stratum percentile bootstrap 97.5% intervals
(1.25th-98.75th percentiles, 10,000 resamples, seed 20261128).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import random
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from sigma_val import prompts as P
from sigma_val.stats import (
    exact_mcnemar_test,
    exact_sign_flip_test,
    kendall_tau_b_with_survival,
    krippendorff_alpha_nominal,
    paired_bootstrap_ci,
)

VERDICTS = ("supported", "insufficient_evidence", "contradicted")
STRATA = ("famous_pre", "obscure_pre", "recent")
PROVISIONAL = "PROVISIONAL — human audit pending"


# ---------------------------------------------------------------------------
# E1 data shaping
# ---------------------------------------------------------------------------


def claim_index(extractions: Iterable[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    out = {}
    for x in extractions:
        for c in x.get("claims", []):
            out[(x["case_id"], x["generator"], c["claim_id"])] = c
    return out


def flatten_judgments(judgments: Iterable[dict[str, Any]], *, retest: bool = False,
                      verdict_field: str = "final_verdict") -> list[dict[str, Any]]:
    rows = []
    for j in judgments:
        if bool(j.get("retest")) != retest:
            continue
        for r in j["records"]:
            rows.append({"case_id": j["case_id"], "stratum": j["stratum"],
                         "generator": j["generator"], "judge": j["judge"], "arm": j["arm"],
                         "claim_id": r["claim_id"], "verdict": r.get(verdict_field),
                         "record_status": r["record_status"]})
    return rows


def pair_arms(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join SYL and FULL verdicts per (case, generator, judge, claim); drop pairwise-missing."""
    by: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        k = (r["case_id"], r["generator"], r["judge"], r["claim_id"])
        d = by.setdefault(k, {"case_id": r["case_id"], "stratum": r["stratum"],
                              "generator": r["generator"], "judge": r["judge"],
                              "claim_id": r["claim_id"]})
        d[r["arm"]] = r["verdict"]
    return [d for d in by.values() if d.get("SYL") in VERDICTS and d.get("FULL") in VERDICTS]


def attach_claim_attrs(paired: list[dict[str, Any]], cidx: dict[tuple, dict]) -> None:
    for p in paired:
        c = cidx.get((p["case_id"], p["generator"], p["claim_id"]), {})
        p["source_section"] = c.get("source_section", "unmapped")
        p["attribution_type"] = c.get("attribution_type", "other")


def case_values(paired: list[dict[str, Any]],
                summary_value: Callable[[list[dict[str, Any]]], float],
                unit_keys: tuple[str, ...] = ("generator", "judge")
                ) -> tuple[list[float], list[str], list[str]]:
    """Per-case means over (generator, judge) units of a per-summary statistic."""
    units: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for p in paired:
        units[(p["case_id"], *(p[k] for k in unit_keys))].append(p)
    per_case: dict[str, list[float]] = defaultdict(list)
    strata: dict[str, str] = {}
    for key, obs in units.items():
        per_case[key[0]].append(summary_value(obs))
        strata[key[0]] = obs[0]["stratum"]
    cases = sorted(per_case)
    return [float(np.mean(per_case[c])) for c in cases], cases, [strata[c] for c in cases]


def rate_diff(verdict: str, sign: int) -> Callable[[list[dict[str, Any]]], float]:
    """Per-summary ``sign * (rate_FULL - rate_SYL)`` of one verdict, in percentage points."""

    def f(obs: list[dict[str, Any]]) -> float:
        full = np.mean([o["FULL"] == verdict for o in obs])
        syl = np.mean([o["SYL"] == verdict for o in obs])
        return 100.0 * sign * (full - syl)

    return f


def boot(values: list[float], cases: list[str], strata: list[str], acfg: dict[str, Any]
         ) -> dict[str, Any]:
    if not values:
        return {"estimate": None, "ci975": [None, None], "n_cases": 0}
    r = paired_bootstrap_ci(values, clusters=cases, strata=strata,
                            n_resamples=acfg["n_resamples"], seed=acfg["bootstrap_seed"])
    lo, hi = r.ci975
    return {"estimate": r.estimate, "ci975": [lo, hi], "se": r.se, "n_cases": r.n_clusters,
            "degenerate_interval": bool(np.isclose(lo, hi))}


def theta1_block(paired: list[dict[str, Any]], acfg: dict[str, Any],
                 unit_keys: tuple[str, ...] = ("generator", "judge")) -> dict[str, Any]:
    """theta_1 = S_FULL - S_SYL with its exact decomposition, all on identical observations.

    theta_1 = Delta_insufficient + Delta_contradicted, where each Delta is the SYL rate minus
    the FULL rate of that verdict (pp).
    """
    out = {}
    for name, fn in (("theta1", rate_diff("supported", +1)),
                     ("delta_insufficient", rate_diff("insufficient_evidence", -1)),
                     ("delta_contradicted", rate_diff("contradicted", -1))):
        vals, cases, strata = case_values(paired, fn, unit_keys)
        out[name] = boot(vals, cases, strata, acfg)
    if out["theta1"]["estimate"] is not None:
        out["decomposition_residual_pp"] = (out["theta1"]["estimate"]
                                            - out["delta_insufficient"]["estimate"]
                                            - out["delta_contradicted"]["estimate"])
    out["n_paired_observations"] = len(paired)
    return out


def theta1_weights(paired: list[dict[str, Any]],
                   unit_keys: tuple[str, ...] = ("generator", "judge")) -> list[float]:
    """theta_1 weight of each paired-valid observation, aligned with ``paired``.

    Claims within a unit (summary x judge) are equally weighted, units within a case are
    equally weighted, and cases are equally weighted; the weights sum to 1.
    """
    units: dict[tuple, list[int]] = defaultdict(list)
    for i, p in enumerate(paired):
        units[(p["case_id"], *(p[k] for k in unit_keys))].append(i)
    per_case_units = Counter(k[0] for k in units)
    n_cases = len(per_case_units)
    w = [0.0] * len(paired)
    for key, idx in units.items():
        for i in idx:
            w[i] = 1.0 / (len(idx) * per_case_units[key[0]] * n_cases)
    return w


def transition_table(paired: list[dict[str, Any]],
                     unit_keys: tuple[str, ...] = ("generator", "judge")) -> dict[str, Any]:
    """3x3 SYL x FULL table with theta_1 weights (claim within summary, unit within case)."""
    weighted: dict[tuple, float] = defaultdict(float)
    counts: Counter[tuple] = Counter()
    for o, w in zip(paired, theta1_weights(paired, unit_keys), strict=True):
        weighted[(o["SYL"], o["FULL"])] += w
        counts[(o["SYL"], o["FULL"])] += 1
    return {
        "rows_syl_cols_full": list(VERDICTS),
        "weighted_share": {f"{a}->{b}": weighted.get((a, b), 0.0) for a in VERDICTS
                           for b in VERDICTS},
        "counts": {f"{a}->{b}": counts.get((a, b), 0) for a in VERDICTS for b in VERDICTS},
        "judge_transition_rate_syl_contradicted_full_supported":
            weighted.get(("contradicted", "supported"), 0.0),
    }


def contribution_by(paired: list[dict[str, Any]], field: str, acfg: dict[str, Any]
                    ) -> dict[str, Any]:
    """Additive contribution of each level of ``field`` to theta_1 (sums to theta_1)."""
    levels = sorted({p[field] for p in paired})
    out = {}
    for lev in levels:
        def fn(obs: list[dict[str, Any]], lev: str = lev) -> float:
            return 100.0 * sum((o["FULL"] == "supported") - (o["SYL"] == "supported")
                               for o in obs if o[field] == lev) / len(obs)
        vals, cases, strata = case_values(paired, fn)
        out[lev] = boot(vals, cases, strata, acfg)
        out[lev]["n_observations"] = sum(p[field] == lev for p in paired)
    return out


def subgroup_theta1(paired: list[dict[str, Any]], field: str, acfg: dict[str, Any],
                    label_fn: Callable[[dict[str, Any]], str] | None = None) -> dict[str, Any]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for p in paired:
        groups[label_fn(p) if label_fn else p[field]].append(p)
    return {g: theta1_block(obs, acfg)["theta1"] for g, obs in sorted(groups.items())}


def e1_decision(ci: list[float | None], threshold: float) -> dict[str, str]:
    lo, hi = ci
    if lo is None:
        return {"direction": "not estimable", "magnitude": "not estimable"}
    direction = ("supports the predicted direction (theta_1 > 0)" if lo > 0 else
                 "supports the reverse direction (theta_1 < 0)" if hi < 0 else
                 "inconclusive about direction (interval spans 0)")
    magnitude = (f"entirely above +{threshold:g} pp" if lo > threshold else
                 f"entirely below +{threshold:g} pp" if hi < threshold else
                 f"includes +{threshold:g} pp (magnitude inconclusive)")
    return {"direction": direction, "magnitude": magnitude}


def direction_decision(ci: list[float | None]) -> str:
    lo, hi = ci
    if lo is None:
        return "not estimable"
    if np.isclose(lo, hi):
        return "degenerate interval (flagged); direction not assessed"
    return ("supports the predicted direction" if lo > 0 else
            "supports the reverse direction" if hi < 0 else
            "inconclusive about direction (interval spans 0)")


# ---------------------------------------------------------------------------
# Agreement, ranking, family preference
# ---------------------------------------------------------------------------


def judge_agreement(rows: list[dict[str, Any]], judges: list[str]) -> dict[str, float]:
    out = {}
    for arm in ("SYL", "FULL"):
        units: dict[tuple, dict[str, Any]] = defaultdict(dict)
        for r in rows:
            if r["arm"] == arm and r["verdict"] in VERDICTS:
                units[(r["case_id"], r["generator"], r["claim_id"])][r["judge"]] = r["verdict"]
        keys = sorted(units)
        matrix = [[units[k].get(j) for k in keys] for j in judges]
        out[arm] = krippendorff_alpha_nominal(matrix) if keys else float("nan")
    return out


def test_retest_alpha(main_rows: list[dict], retest_rows: list[dict]) -> dict[str, Any]:
    main = {(r["case_id"], r["generator"], r["judge"], r["arm"], r["claim_id"]): r["verdict"]
            for r in main_rows if r["verdict"] in VERDICTS}
    rt = {(r["case_id"], r["generator"], r["judge"], r["arm"], r["claim_id"]): r["verdict"]
          for r in retest_rows if r["verdict"] in VERDICTS}
    keys = sorted(set(main) & set(rt))
    if not keys:
        return {"alpha": None, "n_units": 0}
    return {"alpha": krippendorff_alpha_nominal([[main[k] for k in keys], [rt[k] for k in keys]]),
            "n_units": len(keys),
            "raw_agreement": float(np.mean([main[k] == rt[k] for k in keys]))}


def ranking_survival(paired: list[dict[str, Any]], generators: list[str],
                     acfg: dict[str, Any]) -> dict[str, Any]:
    per: dict[tuple, dict[str, list]] = defaultdict(lambda: {"SYL": [], "FULL": []})
    strata = {}
    for p in paired:
        per[(p["case_id"], p["generator"])]["SYL"].append(p["SYL"] == "supported")
        per[(p["case_id"], p["generator"])]["FULL"].append(p["FULL"] == "supported")
        strata[p["case_id"]] = p["stratum"]
    cases = sorted(c for c in strata if all((c, g) in per for g in generators))
    if len(cases) < 2:
        return {"tau_b": None, "n_cases": len(cases)}
    x = [[float(np.mean(per[(c, g)]["SYL"])) for g in generators] for c in cases]
    y = [[float(np.mean(per[(c, g)]["FULL"])) for g in generators] for c in cases]
    ts = kendall_tau_b_with_survival(x, y, system_names=generators,
                                     strata=[strata[c] for c in cases],
                                     n_resamples=acfg["n_resamples"], seed=acfg["bootstrap_seed"])
    mx, my = np.mean(x, axis=0), np.mean(y, axis=0)
    pairs = [(i, j) for i in range(len(generators)) for j in range(i + 1, len(generators))]
    preserved = sum(np.sign(mx[i] - mx[j]) == np.sign(my[i] - my[j]) for i, j in pairs)
    return {**ts.to_dict(), "n_cases": len(cases), "pairs_preserved": int(preserved),
            "n_pairs": len(pairs), "fraction_pairs_preserved": preserved / len(pairs),
            "label": "exploratory"}


def family_preference(paired: list[dict[str, Any]], models: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for arm in ("SYL", "FULL"):
        cell: dict[tuple, list[bool]] = defaultdict(list)
        for p in paired:
            cell[(models[p["judge"]]["family"], models[p["generator"]]["family"])].append(
                p[arm] == "supported")
        rates = {f"{jf}_judge|{gf}_gen": float(np.mean(v)) for (jf, gf), v in cell.items()}
        try:
            did = ((rates["anthropic_judge|anthropic_gen"] - rates["anthropic_judge|openai_gen"])
                   - (rates["openai_judge|anthropic_gen"] - rates["openai_judge|openai_gen"]))
        except KeyError:
            did = None
        out[arm] = {"support_rates": rates, "difference_in_differences": did}
    out["label"] = "exploratory"
    return out


# ---------------------------------------------------------------------------
# Local verifiers and retrieval recall
# ---------------------------------------------------------------------------


def local_verifier_theta(scores: list[dict[str, Any]], label_field: str,
                         acfg: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for s in scores:
        lab = s[label_field]
        verdict = {"supported": "supported", "unsupported": "insufficient_evidence"}.get(lab, lab)
        rows.append({"case_id": s["case_id"], "stratum": s["stratum"],
                     "generator": s["generator"], "judge": label_field, "arm": s["arm"],
                     "claim_id": s["claim_id"], "verdict": verdict})
    paired = pair_arms(rows)
    return theta1_block(paired, acfg, unit_keys=("generator",))


def quote_coverage(quote: str, window_text: str) -> float:
    q = P.normalize_quote_text(quote)
    w = P.normalize_quote_text(window_text)
    if not q:
        return 0.0
    if q in w:
        return 1.0
    m = SequenceMatcher(None, q, w, autojunk=False).find_longest_match(0, len(q), 0, len(w))
    return m.size / len(q)


def retrieval_recall_at5(judgments: list[dict], scores: list[dict], windows: dict[str, list],
                         cases: dict[str, dict], overlap: float) -> dict[str, Any]:
    tops = {(s["case_id"], s["generator"], s["claim_id"]): s["top_window_ids"]
            for s in scores if s["arm"] == "FULL"}
    hits, n = 0, 0
    for j in judgments:
        if j["arm"] != "FULL" or j.get("retest"):
            continue
        text = cases[j["case_id"]]["opinion_text"]
        wins = {w["window_id"]: w for w in windows.get(f"{j['case_id']}:FULL", [])}
        for r in j["records"]:
            if r["record_status"] != "valid" or r["final_verdict"] != "supported":
                continue
            ids = tops.get((j["case_id"], j["generator"], r["claim_id"]))
            if ids is None:
                continue
            quote = max(r["evidence_quotes"], key=len)
            cov = max((quote_coverage(quote, text[wins[i]["char_start"]:wins[i]["char_end"]])
                       for i in ids if i in wins), default=0.0)
            n += 1
            hits += cov >= overlap
    return {"recall_at_5": hits / n if n else None, "n_supported_claims": n,
            "overlap_threshold": overlap}


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------


def e2_metrics(trials: list[dict[str, Any]], mentions: list[dict[str, Any]],
               cfg: dict[str, Any]) -> dict[str, Any]:
    acfg, e2 = cfg["analysis"], cfg["e2"]
    by = {(t["case_id"], t["generator"], t["arm"]): t for t in trials}
    strata = {t["case_id"]: t["stratum"] for t in trials}
    cases = sorted(strata)
    gens = sorted({t["generator"] for t in trials})

    def usable(t: dict | None) -> bool:
        return t is not None and t.get("label") not in (None, "missing")

    theta_vals, acc_b, acc_c = defaultdict(list), defaultdict(list), defaultdict(list)
    disc = Counter()
    disc_cases: dict[str, set[str]] = defaultdict(set)
    rev_c: list[tuple[str, bool]] = []          # (case, C == old) over usable C trials
    rev_c_given_a: list[tuple[str, bool]] = []  # restricted to trials with A == old
    for c in cases:
        for g in gens:
            b, cc, a = by.get((c, g, "B")), by.get((c, g, "C")), by.get((c, g, "A"))
            if usable(b) and usable(cc):  # pairwise drop of API non-response
                bo, cn = b["label"] == "old", cc["label"] == "new"
                theta_vals[c].append(100.0 * (bo - cn))
                acc_b[c].append(100.0 * bo)
                acc_c[c].append(100.0 * cn)
                cell = ("B_correct_C_wrong" if bo and not cn else
                        "B_wrong_C_correct" if cn and not bo else
                        "both_correct" if bo else "both_wrong")
                disc[cell] += 1
                disc_cases[cell].add(c)
            if usable(cc):
                rev_c.append((c, cc["label"] == "old"))
                if usable(a) and a["label"] == "old":
                    rev_c_given_a.append((c, cc["label"] == "old"))

    def summarize(per: dict[str, list[float]]) -> dict[str, Any]:
        cs = sorted(per)
        return {**boot([float(np.mean(per[c])) for c in cs], cs, [strata[c] for c in cs], acfg),
                "distinct_cases": len(cs), "n_distinct_cases": len(cs)}

    min_n = e2["conditional_reversion_min_trials"]

    def reversion(obs: list[tuple[str, bool]]) -> dict[str, Any]:
        """Pooled rate P(C = old) with a case-clustered within-stratum 97.5% bootstrap
        interval, computed only with at least min_n qualifying trials (else counts)."""
        eligible = len(obs) >= min_n
        out: dict[str, Any] = {
            "n_trials": len(obs), "n_old": int(sum(v for _, v in obs)),
            "n_distinct_cases": len({c for c, _ in obs}),
            "rate": float(np.mean([v for _, v in obs])) if obs else None,
            "ci_eligible": eligible, "min_trials_for_ci": min_n,
            "ci975": [None, None], "degenerate_interval": None,
            "label": "observed reversion (does not by itself prove memorization)"}
        if eligible:
            ci = weighted_cluster_ci([float(v) for _, v in obs], [1.0] * len(obs),
                                     [c for c, _ in obs], [strata[c] for c, _ in obs], acfg)
            out.update(ci975=ci["ci975"], degenerate_interval=ci["degenerate_interval"])
        return out

    theta2 = summarize(theta_vals)
    n_items = len(cases)
    per_stratum = Counter(strata.values())
    confirm = (n_items >= e2["confirmatory_min_cases"]
               and all(per_stratum.get(s, 0) >= e2["confirmatory_min_per_stratum"]
                       for s in STRATA))
    cond = reversion(rev_c_given_a)
    cond["conditional_reversion_ci_eligible"] = cond["ci_eligible"]
    cond["ci_reported"] = cond["ci_eligible"]
    a_old_cases = {t["case_id"] for t in trials if t["arm"] == "A" and usable(t)
                   and t["label"] == "old"}
    labels_by_arm = {arm: dict(Counter(t["label"] for t in trials if t["arm"] == arm))
                     for arm in ("A", "B", "C")}
    scan = defaultdict(lambda: {"n": 0, "mentions_old": 0, "mentions_new": 0})
    for m in mentions:
        s = scan[m["arm"]]
        if m.get("status") == "ok":
            s["n"] += 1
            s["mentions_old"] += m["old_mentions"] > 0
            s["mentions_new"] += m["new_mentions"] > 0
    res = {
        "theta2": theta2,
        "theta2_decision": direction_decision(theta2["ci975"]),
        "accuracy_B": summarize(acc_b), "accuracy_C": summarize(acc_c),
        "discordance_counts": dict(disc),
        "discordance_n_distinct_cases": {k: len(v) for k, v in disc_cases.items()},
        "bc_pairs": {"n_pairs": sum(disc.values()),
                     "n_distinct_cases": len(theta_vals)},
        "reversion_R_C_old": reversion(rev_c),
        "reversion_given_A_old": cond,
        "a_old": {"n_trials": sum(t["arm"] == "A" and usable(t) and t["label"] == "old"
                                for t in trials),
                  "n_distinct_cases": len(a_old_cases)},
        "labels_by_arm": labels_by_arm,
        "llm_adjudicated_share": (float(np.mean([bool(t.get("llm_adjudicated"))
                                                 for t in trials])) if trials else None),
        "eligible_cases": n_items, "eligible_by_stratum": dict(per_stratum),
        "status": "confirmatory" if confirm else "exploratory (fewer than 36 eligible cases "
                                                 "or fewer than 10 in a stratum)",
        "unprompted_mention_scan": dict(scan),
    }
    res["degenerate_intervals_flagged"] = [
        k for k in ("theta2", "accuracy_B", "accuracy_C", "reversion_R_C_old",
                    "reversion_given_A_old") if res[k].get("degenerate_interval")]
    return res


# ---------------------------------------------------------------------------
# G5 integrity
# ---------------------------------------------------------------------------


def _keystr(k: tuple) -> str:
    return "/".join(str(x) for x in k)


def key_completeness(expected: set[tuple], observed: list[tuple]) -> dict[str, Any]:
    """Expected-vs-obtained comparison of call (or row) keys, with duplicates."""
    counts = Counter(observed)
    missing = sorted(expected - set(counts))
    unexpected = sorted(set(counts) - expected)
    dups = sorted(k for k, v in counts.items() if v > 1)
    return {"expected": len(expected), "obtained": len(observed),
            "n_missing": len(missing), "n_unexpected": len(unexpected),
            "n_duplicates": len(dups),
            "missing": [_keystr(k) for k in missing[:20]],
            "unexpected": [_keystr(k) for k in unexpected[:20]],
            "duplicates": [_keystr(k) for k in dups[:20]],
            "complete": not missing and not unexpected and not dups}


def retry_balance(main: list[dict[str, Any]], alpha: float = 0.01) -> dict[str, Any]:
    """Retry-asymmetry diagnostic on paired (case, generator, judge) judge calls.

    * Exact McNemar test on discordant pairs: pairs where exactly one arm retried
      (``n_retries > 0``). Total retry counts are not discordant pairs and are not tested.
    * Exact paired sign-flip test on per-pair retry-count differences
      ``retries_FULL - retries_SYL``.

    ``retry_imbalance_flagged`` is a diagnostic warning (either p < ``alpha``), reported with
    the G5 report; it is not a structural integrity blocker.
    """
    by: dict[tuple, dict[str, int]] = defaultdict(dict)
    for j in main:
        by[(j["case_id"], j["generator"], j["judge"])][j["arm"]] = int(j.get("n_retries") or 0)
    pairs = {k: v for k, v in by.items() if "SYL" in v and "FULL" in v}
    syl_only = sum(v["SYL"] > 0 and v["FULL"] == 0 for v in pairs.values())
    full_only = sum(v["FULL"] > 0 and v["SYL"] == 0 for v in pairs.values())
    both = sum(v["SYL"] > 0 and v["FULL"] > 0 for v in pairs.values())
    diffs = [v["FULL"] - v["SYL"] for v in pairs.values()]
    mcnemar_p = exact_mcnemar_test(syl_only, full_only)
    sign_flip_p = exact_sign_flip_test(diffs)
    return {
        "n_pairs": len(pairs), "n_unpaired_call_keys": len(by) - len(pairs),
        "retries_total_by_arm": {arm: sum(v[arm] for v in pairs.values())
                                 for arm in ("SYL", "FULL")},
        "n_syl_only_retried": syl_only, "n_full_only_retried": full_only,
        "n_both_retried": both, "n_neither_retried": len(pairs) - syl_only - full_only - both,
        "mcnemar_discordant_p": mcnemar_p,
        "n_nonzero_retry_differences": sum(d != 0 for d in diffs),
        "sum_retry_difference_full_minus_syl": int(sum(diffs)),
        "sign_flip_p": sign_flip_p,
        "alpha": alpha,
        "retry_imbalance_flagged": bool(mcnemar_p < alpha or sign_flip_p < alpha),
        "note": "diagnostic warning, not a structural blocker: inspect and report",
    }


def expected_retest_keys(extractions: list[dict[str, Any]], cfg: dict[str, Any]) -> set[tuple]:
    """Recompute the seeded test-retest selection exactly as the pipeline drew it."""
    tr = cfg["e1"]["test_retest"]
    pool = sorted((x["case_id"], x["generator"]) for x in extractions
                  if x.get("status") == "ok" and x.get("claims"))
    chosen = random.Random(tr["seed"]).sample(pool, min(tr["n_summaries"], len(pool)))
    return {(c, g, j, a) for c, g in chosen for j in cfg["e1"]["judges"]
            for a in cfg["e1"].get("arms", ("SYL", "FULL"))}


def g5_integrity(summaries: list[dict], extractions: list[dict], judgments: list[dict],
                 cfg: dict[str, Any], case_ids: list[str], *,
                 local_scores: list[dict] | None = None,
                 e2_items: list[dict] | None = None,
                 e2_trials: list[dict] | None = None,
                 e2_mentions: list[dict] | None = None) -> dict[str, Any]:
    """Gate G5. ``case_ids`` comes from the corpus manifest, never from observed outputs.

    ``checks`` holds only hard structural blockers (``pass`` is their conjunction);
    ``diagnostic_warnings`` holds the retry-asymmetry diagnostic, reported alongside.
    """
    e1 = cfg["e1"]
    arms = tuple(e1.get("arms", ("SYL", "FULL")))
    main = [j for j in judgments if not j.get("retest")]
    retest = [j for j in judgments if j.get("retest")]
    usable = [x for x in extractions if x.get("status") == "ok" and x.get("claims")]
    gen_keys = {(c, g) for c in case_ids for g in e1["generators"]}
    summary_cov = key_completeness(gen_keys, [(s["case_id"], s["generator"]) for s in summaries])
    extraction_cov = key_completeness(gen_keys, [(x["case_id"], x["generator"])
                                                 for x in extractions])
    judge_keys = {(x["case_id"], x["generator"], j, a) for x in usable
                  for j in e1["judges"] for a in arms}
    judge_cov = key_completeness(judge_keys, [(j["case_id"], j["generator"], j["judge"],
                                               j["arm"]) for j in main])
    retest_cov = key_completeness(expected_retest_keys(extractions, cfg),
                                  [(j["case_id"], j["generator"], j["judge"], j["arm"])
                                   for j in retest])
    expected = {"cases_in_manifest": len(case_ids), "summaries": len(gen_keys),
                "extractions": len(gen_keys), "judge_calls": len(judge_keys),
                "retest_judge_calls": retest_cov["expected"]}
    obtained = {"summaries": len(summaries), "extractions": len(extractions),
                "judge_calls": len(main), "retest_judge_calls": len(retest)}

    claim_problems = []
    for x in usable:
        ids = [c["claim_id"] for c in x["claims"]]
        if len(ids) != len(set(ids)):
            claim_problems.append(f"duplicate claim ids {x['case_id']}/{x['generator']}")
    cl = {(x["case_id"], x["generator"]): sorted(c["claim_id"] for c in x["claims"])
          for x in usable}
    for j in main + retest:
        if sorted(r["claim_id"] for r in j["records"]) != cl.get((j["case_id"], j["generator"])):
            tag = "#retest" if j.get("retest") else ""
            claim_problems.append(f"record set mismatch {j['case_id']}/{j['generator']}/"
                                  f"{j['judge']}/{j['arm']}{tag}")

    # Local verifiers: one row per (claim, arm) over every extracted claim, both verifiers.
    lv_expected = {(x["case_id"], x["generator"], c["claim_id"], a) for x in extractions
                   for c in x.get("claims", []) for a in arms}
    scores = local_scores or []
    lv_cov = key_completeness(lv_expected, [(s["case_id"], s["generator"], s["claim_id"],
                                             s["arm"]) for s in scores])
    lv_cov["minicheck_labelled"] = sum(s.get("minicheck_label") in ("supported", "unsupported")
                                       for s in scores)
    lv_cov["deberta_nli_labelled"] = sum(s.get("nli_label") in VERDICTS for s in scores)
    lv_cov["complete"] = bool(lv_cov["complete"] and lv_expected
                              and lv_cov["minicheck_labelled"] == len(lv_expected)
                              and lv_cov["deberta_nli_labelled"] == len(lv_expected))
    expected["local_verifier_rows"] = len(lv_expected)
    obtained["local_verifier_rows"] = len(scores)

    # E2: every approved item x generator x probe arm, and both summary mention scans.
    e2_gens = cfg.get("e2", {}).get("generators", [])
    item_ids = [it["case_id"] for it in (e2_items or [])]
    trial_cov = key_completeness({(c, g, a) for c in item_ids for g in e2_gens
                                  for a in ("A", "B", "C")},
                                 [(t["case_id"], t["generator"], t["arm"])
                                  for t in (e2_trials or [])])
    trial_cov["n_api_missing"] = sum(t.get("label") in (None, "missing")
                                     for t in (e2_trials or []))
    scan_cov = key_completeness({(c, g, a) for c in item_ids for g in e2_gens
                                 for a in ("B_summary", "C_summary")},
                                [(m["case_id"], m["generator"], m["arm"])
                                 for m in (e2_mentions or [])])
    scan_cov["n_status_not_ok"] = sum(m.get("status") != "ok" for m in (e2_mentions or []))
    expected.update(e2_items=len(item_ids), e2_trials=trial_cov["expected"],
                    e2_mention_scans=scan_cov["expected"])
    obtained.update(e2_trials=trial_cov["obtained"], e2_mention_scans=scan_cov["obtained"])

    sym = [j.get("symmetry_ok") for j in main]
    retry = retry_balance(main)
    failure_rows = summaries + [x for x in extractions if "attempt" in x] + main
    # Consistent with pipeline.call_failure_summary: a judge call with status == "validation_error"
    # parsed cleanly and retains all valid sibling claims; only failed claims are dropped pairwise.
    unusable_calls = sum(r["status"] not in ("ok", "validation_error") for r in failure_rows)
    strict_non_ok = sum(r["status"] != "ok" for r in failure_rows)
    fail_rate = unusable_calls / len(failure_rows) if failure_rows else 0.0
    strict_non_ok_rate = strict_non_ok / len(failure_rows) if failure_rows else 0.0
    failures_by_arm = {arm: {
        "validation_failed": sum(r["record_status"] == "validation_failed"
                                 for j in main if j["arm"] == arm for r in j["records"]),
        "missing": sum(r["record_status"] == "missing"
                       for j in main if j["arm"] == arm for r in j["records"]),
        "records": sum(len(j["records"]) for j in main if j["arm"] == arm)}
        for arm in ("SYL", "FULL")}
    total_records = sum(v["records"] for v in failures_by_arm.values())
    lost_records = sum(v["validation_failed"] + v["missing"] for v in failures_by_arm.values())
    record_loss_rate = lost_records / total_records if total_records else 0.0
    code = code_state()
    covs = (summary_cov, extraction_cov, judge_cov)
    checks = {
        "manifest_nonempty": bool(case_ids),
        "judgments_present": bool(main),
        "call_matrix_complete": all(c["n_missing"] == 0 and c["n_unexpected"] == 0
                                    for c in covs),
        "no_duplicate_calls": all(c["n_duplicates"] == 0 for c in covs),
        "e1_retest_complete": retest_cov["complete"],
        "local_verifiers_complete": lv_cov["complete"],
        "e2_probes_complete": trial_cov["complete"],
        "e2_mention_scan_complete": scan_cov["complete"],
        "arm_symmetry_100pct": bool(sym) and all(s is True for s in sym),
        "claim_ids_intact": not claim_problems,
        "failure_rate_within_2pct": bool(failure_rows)
        and fail_rate <= cfg["max_failure_rate_after_retries"]
        and record_loss_rate <= cfg["max_failure_rate_after_retries"],
        "analysis_code_committed": code["analysis_code_clean"],
    }
    warnings = {"retry_imbalance_flagged": retry["retry_imbalance_flagged"]}
    return {"checks": checks, "hard_blockers_failed": [k for k, v in checks.items() if not v],
            "pass": all(checks.values()),
            "diagnostic_warnings": warnings,
            "diagnostic_warnings_raised": [k for k, v in warnings.items() if v],
            "expected": expected, "obtained": obtained,
            "coverage": {"summaries": summary_cov, "extractions": extraction_cov,
                         "judge_calls": judge_cov, "retest_judge_calls": retest_cov,
                         "local_verifiers": lv_cov, "e2_trials": trial_cov,
                         "e2_mention_scan": scan_cov},
            "duplicate_calls": judge_cov["duplicates"],
            "claim_problems": claim_problems[:20], "retry_balance": retry,
            "failure_rate_after_retries": fail_rate,
            "strict_non_ok_call_rate": strict_non_ok_rate,
            "claim_record_loss_rate": record_loss_rate,
            "validation_failures_by_arm": failures_by_arm, "code": code}


def code_state() -> dict[str, Any]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/sigma_val"],
                               capture_output=True, text=True, check=False).stdout.strip()
        return {"commit": head or None, "analysis_code_clean": head != "" and dirty == ""}
    except OSError:
        return {"commit": None, "analysis_code_clean": False}


# ---------------------------------------------------------------------------
# Synthetic planted-effect self-test
# ---------------------------------------------------------------------------


def synthetic_paired(planted_pp: float, *, seed: int = 7, n_per_stratum: int = 20,
                     n_claims: int = 20, base_support: float = 0.80) -> list[dict[str, Any]]:
    """Synthetic paired verdicts with a planted support-rate drop under SYL.

    Claims supported under FULL become insufficient (2/3) or contradicted (1/3) under SYL with
    probability ``planted_pp / (100 * base_support)``, so the true theta_1 is ``planted_pp``.
    """
    rng = np.random.default_rng(seed)
    flip = planted_pp / (100.0 * base_support)
    rows = []
    for s in STRATA:
        for i in range(n_per_stratum):
            case_effect = rng.normal(0, 0.03)
            for g in ("g1", "g2", "g3", "g4"):
                for j in ("j1", "j2"):
                    for k in range(n_claims):
                        u = rng.random()
                        full = ("supported" if u < base_support + case_effect else
                                "insufficient_evidence" if u < 0.95 else "contradicted")
                        syl = full
                        if full == "supported" and rng.random() < flip:
                            syl = ("insufficient_evidence" if rng.random() < 2 / 3
                                   else "contradicted")
                        rows.append({"case_id": f"{s}-{i}", "stratum": s, "generator": g,
                                     "judge": j, "claim_id": f"c{k:02d}", "SYL": syl,
                                     "FULL": full})
    return rows


def synthetic_selftest(acfg: dict[str, Any]) -> dict[str, Any]:
    planted = acfg["synthetic_planted_theta_pp"]
    small = {**acfg, "n_resamples": min(acfg["n_resamples"], 2000)}
    eff = theta1_block(synthetic_paired(planted), small)
    null = theta1_block(synthetic_paired(0.0, seed=11), small)
    lo, hi = eff["theta1"]["ci975"]
    nlo, nhi = null["theta1"]["ci975"]
    checks = {
        "planted_effect_recovered": abs(eff["theta1"]["estimate"] - planted) < 3.0,
        "planted_effect_in_ci": lo <= planted <= hi,
        "planted_effect_ci_excludes_0": lo > 0,
        "decomposition_exact": abs(eff["decomposition_residual_pp"]) < 1e-9,
        "null_ci_includes_0": nlo <= 0 <= nhi,
    }
    return {"planted_pp": planted, "estimate": eff["theta1"]["estimate"],
            "ci975": [lo, hi], "null_estimate": null["theta1"]["estimate"],
            "null_ci975": [nlo, nhi], "checks": checks, "pass": all(checks.values())}


# ---------------------------------------------------------------------------
# Human audit
# ---------------------------------------------------------------------------


def pattern_class(v: dict[str, dict[str, str | None]]) -> int:
    """Priority-ordered pattern class from both judges' final verdicts in both arms.

    Judges disagree (class 2) only when both have a non-missing verdict in the same arm and
    the verdicts differ; a missing verdict against an observed one is not a disagreement.
    Claims with missing verdicts that meet no other class fall in class 5 (the rest).
    """
    allv = [v[j].get(a) for j in v for a in ("SYL", "FULL")]
    if any(x == "contradicted" for x in allv):
        return 1
    judges = list(v)
    if len(judges) == 2 and any(
            v[judges[0]].get(a) in VERDICTS and v[judges[1]].get(a) in VERDICTS
            and v[judges[0]][a] != v[judges[1]][a] for a in ("SYL", "FULL")):
        return 2
    if len(judges) == 2 and all(v[j]["SYL"] == "insufficient_evidence"
                                and v[j]["FULL"] == "supported" for j in judges):
        return 3
    if len(judges) == 2 and all(v[j]["SYL"] == "supported" and v[j]["FULL"] == "supported"
                                for j in judges):
        return 4
    return 5


def allocate(sizes: dict[tuple, int], per_cell: int, total: int) -> dict[tuple, int]:
    """Take ``per_cell`` from every cell; small cells whole; reallocate the remainder
    proportionally (largest remainder) to cells with spare claims."""
    alloc = {c: min(per_cell, n) for c, n in sizes.items()}
    left = total - sum(alloc.values())
    while left > 0:
        spare = {c: sizes[c] - alloc[c] for c in sizes if sizes[c] > alloc[c]}
        if not spare:
            break
        tot = sum(spare.values())
        shares = {c: left * s / tot for c, s in spare.items()}
        add = {c: min(int(shares[c]), spare[c]) for c in spare}
        given = sum(add.values())
        for c in sorted(spare, key=lambda c: -(shares[c] - int(shares[c]))):
            if given >= left:
                break
            if add[c] < spare[c]:
                add[c] += 1
                given += 1
        if given == 0:
            break
        for c, a in add.items():
            alloc[c] += a
        left -= given
    return alloc


def build_human_audit(judgments: list[dict], extractions: list[dict], cases: dict[str, dict],
                      cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    hcfg = cfg["human_audit"]
    cidx = claim_index(extractions)
    verdicts: dict[tuple, dict[str, dict[str, str | None]]] = defaultdict(
        lambda: defaultdict(lambda: {"SYL": None, "FULL": None}))
    for j in judgments:
        if j.get("retest"):
            continue
        for r in j["records"]:
            verdicts[(j["case_id"], j["generator"], r["claim_id"])][j["judge"]][j["arm"]] = \
                r["final_verdict"]
    frame = []
    for key, c in cidx.items():
        v = verdicts.get(key, {})
        frame.append({"key": key, "stratum": cases[key[0]]["stratum"],
                      "pattern_class": pattern_class(v) if v else 5, "claim": c["text"]})
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for f in frame:
        cells[(f["stratum"], f["pattern_class"])].append(f)
    alloc = allocate({c: len(v) for c, v in cells.items()}, hcfg["per_cell"], hcfg["total"])
    rng = random.Random(hcfg["seed"])
    sample = []
    for cell in sorted(cells):
        members = sorted(cells[cell], key=lambda f: f["key"])
        chosen = rng.sample(members, alloc[cell]) if alloc[cell] else []
        for f in chosen:
            sample.append({**f, "cell": f"{cell[0]}|class{cell[1]}",
                           "inclusion_probability": alloc[cell] / len(members)})
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = out_dir / "evidence"
    ev_dir.mkdir(exist_ok=True)
    for cid in sorted({s["key"][0] for s in sample}):
        (ev_dir / f"{cid}__syllabus.txt").write_text(cases[cid]["syllabus_text"],
                                                     encoding="utf-8")
        (ev_dir / f"{cid}__full_opinion.txt").write_text(cases[cid]["opinion_text"],
                                                         encoding="utf-8")
    # Visible audit IDs must not reveal the sampling cell: shuffle the sample (seeded) before
    # numbering, so ID order is independent of stratum and pattern class.
    rng.shuffle(sample)
    for i, s in enumerate(sample, start=1):
        s["audit_id"] = f"H{i:03d}"

    def workbook(name: str, rows: list[dict], evidence_suffix: str) -> None:
        with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["audit_id", "case_id", "case_name", "claim", "evidence_file",
                        "label (supported / contradicted / insufficient_evidence)", "notes"])
            for s in rows:
                cid = s["key"][0]
                w.writerow([s["audit_id"], cid, cases[cid]["case_name"], s["claim"],
                            f"evidence/{cid}__{evidence_suffix}.txt", "", ""])

    order_a = sample[:]
    random.Random(hcfg["seed"] + 1).shuffle(order_a)
    order_b = sample[:]
    random.Random(hcfg["seed"] + 2).shuffle(order_b)
    workbook("pass1_syllabus.csv", order_a, "syllabus")
    workbook("pass2_full_opinion.csv", order_b, "full_opinion")
    repeat = random.Random(hcfg["seed"] + 3).sample(sample, min(hcfg["intra_rater_repeat_n"],
                                                                len(sample)))
    workbook("pass3_intra_rater_repeat_syllabus.csv", repeat, "syllabus")
    workbook("pass3_intra_rater_repeat_full_opinion.csv",
             random.Random(hcfg["seed"] + 4).sample(repeat, len(repeat)), "full_opinion")
    with (out_dir / "key_DO_NOT_OPEN_BEFORE_LABELLING.csv").open("w", newline="",
                                                                  encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["audit_id", "case_id", "generator", "claim_id", "stratum", "pattern_class",
                    "cell", "inclusion_probability"])
        for s in sample:
            w.writerow([s["audit_id"], *s["key"], s["stratum"], s["pattern_class"], s["cell"],
                        s["inclusion_probability"]])
    # The qualitative set is disjoint from the probability sample, so it never overlaps a
    # claim that enters an estimate.
    sampled_keys = {s["key"] for s in sample}
    disagreements = [f for f in frame if f["pattern_class"] == 2 and f["key"] not in sampled_keys]
    qual = random.Random(hcfg["seed"] + 5).sample(disagreements,
                                                  min(hcfg["qualitative_max"],
                                                      len(disagreements)))
    with (out_dir / "qualitative_candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "generator", "claim_id", "claim", "note"])
        for f in qual:
            w.writerow([*f["key"], f["claim"], "excluded from all estimates"])
    (out_dir / "INSTRUCTIONS.md").write_text(HUMAN_AUDIT_README.format(
        n=len(sample), repeat=len(repeat), hours=hcfg["intra_rater_min_hours"]),
        encoding="utf-8")
    return {"n_sampled": len(sample), "allocation": {f"{k[0]}|class{k[1]}": v
                                                     for k, v in sorted(alloc.items())},
            "frame_size": len(frame), "cell_sizes": {f"{k[0]}|class{k[1]}": len(v)
                                                     for k, v in sorted(cells.items())},
            "intra_rater_repeat_n": len(repeat), "out_dir": str(out_dir)}


HUMAN_AUDIT_README = """# Human audit (Gate G7)

{n} claims, sampled by case stratum x pattern class (8 per cell, small cells whole,
remainder reallocated proportionally). Estimates use Hajek weights from the inclusion
probabilities in the key file, which must stay closed until every pass is locked.

1. **Pass 1 (syllabus).** Label every row of `pass1_syllabus.csv` against
   `evidence/<case>__syllabus.txt` only. Do not open the full opinion. When done, lock the
   file (make it read-only, record its SHA256).
2. **Pass 2 (full opinion).** Label `pass2_full_opinion.csv` (reshuffled order) against
   `evidence/<case>__full_opinion.txt`. Complete it on the next day, separately from pass 1.
3. **Pass 3 (intra-rater repeat).** At least {hours} hours after pass 1, relabel the
   {repeat} claims in `pass3_intra_rater_repeat_*.csv`, without looking at earlier labels.

Labels: `supported`, `contradicted` or `insufficient_evidence`, with the same definitions as
the judges. You are blind to all judge verdicts; audit IDs are assigned in random order and
carry no information about how a claim was sampled. `qualitative_candidates.csv` lists
judge-judge disagreements (none of them in the audit sample) for a separate qualitative read;
they are excluded from every estimate.
"""


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _fmt(b: dict[str, Any]) -> str:
    if not b or b.get("estimate") is None:
        return "n/a"
    lo, hi = b["ci975"]
    flag = " (degenerate)" if b.get("degenerate_interval") else ""
    return f"{b['estimate']:+.2f} [{lo:+.2f}, {hi:+.2f}]{flag}"


def render_tables(summary: dict[str, Any]) -> str:
    e1 = summary.get("e1", {})
    lines = [f"# ∑val results — {PROVISIONAL}", "",
             f"Generated {summary['generated_at']} from commit `{summary['code']['commit']}`.",
             "", "All intervals: case-clustered within-stratum bootstrap, 97.5% percentile.", ""]
    g5 = summary.get("g5_integrity")
    if g5:
        rb = g5["retry_balance"]
        lines += ["## G5 integrity", "",
                  f"Hard blockers failed: {', '.join(g5['hard_blockers_failed']) or 'none'}.",
                  f"Diagnostic warnings: {', '.join(g5['diagnostic_warnings_raised']) or 'none'} "
                  f"(retry asymmetry: SYL-only {rb['n_syl_only_retried']}, FULL-only "
                  f"{rb['n_full_only_retried']}, McNemar p = {rb['mcnemar_discordant_p']:.4g}, "
                  f"sign-flip p = {rb['sign_flip_p']:.4g}).", ""]
    if e1:
        t = e1["primary"]
        lines += ["## E1 primary: syllabus-induced support-rate drop (pp)", "",
                  "| Quantity | Estimate [97.5% CI] |", "|---|---|",
                  f"| θ₁ = S_FULL − S_SYL | {_fmt(t['theta1'])} |",
                  f"| Δ_insufficient | {_fmt(t['delta_insufficient'])} |",
                  f"| Δ_contradicted | {_fmt(t['delta_contradicted'])} |", "",
                  f"Direction: {e1['decision']['direction']}. "
                  f"Magnitude vs +10 pp: {e1['decision']['magnitude']}.", "",
                  "### 3×3 transition table (rows SYL, columns FULL; θ₁ weights)", "",
                  "| SYL \\ FULL | " + " | ".join(VERDICTS) + " |",
                  "|---|" + "---|" * len(VERDICTS)]
        tt = e1["transition_table"]["weighted_share"]
        for a in VERDICTS:
            lines.append(f"| {a} | " + " | ".join(f"{tt[f'{a}->{b}']:.4f}" for b in VERDICTS)
                         + " |")
        lines += ["", "### Contribution to θ₁ by summary section", "",
                  "| Section | Contribution (pp) |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in e1["by_section"].items()]
        lines += ["", "### Contribution to θ₁ by attribution type", "",
                  "| Attribution | Contribution (pp) |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in e1["by_attribution"].items()]
        for name in ("by_stratum", "by_generator", "by_judge", "by_exposure_tier"):
            lines += ["", f"### θ₁ {name.replace('_', ' ')} (exploratory)", "",
                      "| Group | θ₁ |", "|---|---|"]
            lines += [f"| {k} | {_fmt(v)} |" for k, v in e1[name].items()]
    e2 = summary.get("e2")
    if e2:
        lines += ["", f"## E2 document adherence ({e2['status']})", "",
                  "| Quantity | Estimate [97.5% CI] |", "|---|---|",
                  f"| θ₂ = acc(B) − acc(C) | {_fmt(e2['theta2'])} |",
                  f"| acc(B) | {_fmt(e2['accuracy_B'])} |",
                  f"| acc(C) | {_fmt(e2['accuracy_C'])} |", ""]
        for name, label in (("reversion_R_C_old", "R = P(C = old)"),
                            ("reversion_given_A_old", "R | A = old")):
            r = e2[name]
            if r["ci_eligible"] and r["rate"] is not None:
                lo, hi = r["ci975"]
                flag = " (degenerate)" if r["degenerate_interval"] else ""
                val = f"{r['rate']:.3f} [{lo:.3f}, {hi:.3f}]{flag}"
            else:
                val = f"{r['n_old']}/{r['n_trials']} (counts only)"
            lines.append(f"- {label}: {val}; {r['n_trials']} trials, "
                         f"{r['n_distinct_cases']} distinct cases")
        lines += ["", f"Decision: {e2['theta2_decision']}. Eligible cases: "
                      f"{e2['eligible_cases']}."]
    return "\n".join(lines) + "\n"


def run_analysis(*, cfg_path: str = "configs/e1_e2.yaml", scope: str = "full",
                 force: bool = False) -> dict[str, Any]:
    from sigma_val.corpus import exposure_tier, load_manifest
    from sigma_val.pipeline import load_cases, load_config, read_jsonl, scope_dir, write_json

    if scope != "full":
        raise ValueError("the pilot is estimand-masked; only the full scope is analysed")
    cfg = load_config(cfg_path)
    acfg = cfg["analysis"]
    models = cfg["models_cfg"]["models"]
    cases = {c["case_id"]: c for c in load_cases(cfg)}
    e1_dir = scope_dir(cfg, "e1", scope)
    summaries = read_jsonl(e1_dir / "summaries.jsonl")
    extractions = read_jsonl(e1_dir / "claims.jsonl")
    judgments = read_jsonl(e1_dir / "judgments.jsonl")
    res_dir = Path(cfg["paths"]["results"])
    out: dict[str, Any] = {"banner": PROVISIONAL,
                           "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                           "code": code_state(), "scope": scope}

    selftest = synthetic_selftest(acfg)
    out["synthetic_selftest"] = selftest
    # Expected case count comes from the frozen manifest (60), never from observed outputs.
    manifest_ids = [c["case_id"] for c in load_manifest(cfg["paths"]["manifest"])]
    lv_dir = res_dir / "local_verifiers" / scope
    scores = read_jsonl(lv_dir / "claim_scores.jsonl")
    e2_dir = res_dir / "e2"
    trials = read_jsonl(e2_dir / "e2_trials.jsonl")
    mentions = read_jsonl(e2_dir / "e2_mention_scan.jsonl")
    out["g5_integrity"] = g5_integrity(
        summaries, extractions, judgments, cfg, manifest_ids, local_scores=scores,
        e2_items=read_jsonl(e2_dir / "e2_items_approved.jsonl"), e2_trials=trials,
        e2_mentions=mentions)
    if not selftest["pass"] or (not out["g5_integrity"]["pass"] and not force):
        out["halted"] = "G5 integrity or synthetic self-test failed; analysis not run"
        write_json(res_dir / "analysis" / "summary.json", out)
        return out

    if judgments:
        cidx = claim_index(extractions)
        rows = flatten_judgments(judgments)
        paired = pair_arms(rows)
        attach_claim_attrs(paired, cidx)
        primary = theta1_block(paired, acfg)
        raw_paired = pair_arms(flatten_judgments(judgments, verdict_field="raw_verdict"))
        consensus = _consensus_paired(paired)
        pilot_ids = set()
        try:
            from sigma_val.pipeline import load_yaml, pilot_case_ids
            pilot_ids = set(pilot_case_ids(list(cases.values()),
                                           load_yaml("configs/pilot.yaml")["pilot"]))
        except FileNotFoundError:
            pass
        e1: dict[str, Any] = {
            "primary": primary,
            "decision": e1_decision(primary["theta1"]["ci975"],
                                    acfg["e1_magnitude_threshold_pp"]),
            "transition_table": transition_table(paired),
            "by_section": contribution_by(paired, "source_section", acfg),
            "by_attribution": contribution_by(paired, "attribution_type", acfg),
            "by_stratum": subgroup_theta1(paired, "stratum", acfg),
            "by_generator": subgroup_theta1(paired, "generator", acfg),
            "by_judge": subgroup_theta1(paired, "judge", acfg),
            "by_exposure_tier": subgroup_theta1(
                paired, "exposure", acfg, label_fn=lambda p: exposure_tier(
                    cases[p["case_id"]]["decision_date"],
                    models[p["generator"]].get("release_bound"),
                    models[p["generator"]].get("training_cutoff"))),
            "judge_agreement_alpha": judge_agreement(rows, cfg["e1"]["judges"]),
            "test_retest": test_retest_alpha(rows, flatten_judgments(judgments, retest=True)),
            "ranking_survival": ranking_survival(paired, cfg["e1"]["generators"], acfg),
            "family_preference": family_preference(paired, models),
            "sensitivity": {
                "raw_verdicts_no_validation": theta1_block(raw_paired, acfg)["theta1"],
                "consensus_of_judges": theta1_block(consensus, acfg,
                                                    unit_keys=("generator",))["theta1"],
                "excluding_pilot_cases": theta1_block(
                    [p for p in paired if p["case_id"] not in pilot_ids], acfg)["theta1"],
            },
            "validation_failure_rates_by_arm": out["g5_integrity"]["validation_failures_by_arm"],
            "logic_violation_rate": float(np.mean([
                bool(r.get("logic_violation")) for j in judgments for r in j["records"]
                if r["record_status"] != "missing"])) if judgments else None,
            "theta1_scope_note": "theta_1 applies to the seven-heading summary assignment; see "
                                 "by_section for each heading's contribution.",
        }
        if scores:
            windows = json.loads((lv_dir / "windows.json").read_text(encoding="utf-8"))
            e1["local_verifiers"] = {
                "minicheck": local_verifier_theta(scores, "minicheck_label", acfg),
                "deberta_nli": local_verifier_theta(scores, "nli_label", acfg),
                "retrieval": retrieval_recall_at5(judgments, scores, windows, cases,
                                                  acfg["recall_quote_overlap"]),
            }
        out["e1"] = e1
        out["human_audit"] = build_human_audit(judgments, extractions, cases, cfg,
                                               res_dir / "human_audit")
    if trials:
        out["e2"] = e2_metrics(trials, mentions, cfg)
    write_json(res_dir / "analysis" / "summary.json", out)
    (res_dir / "analysis" / "tables.md").write_text(render_tables(out), encoding="utf-8")
    return out


def _consensus_paired(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consensus-of-judges support: supported only if both judges say supported."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for p in paired:
        by[(p["case_id"], p["generator"], p["claim_id"])].append(p)
    out = []
    for (case_id, gen, cid), ps in by.items():
        if len(ps) < 2:
            continue
        row = {"case_id": case_id, "stratum": ps[0]["stratum"], "generator": gen,
               "judge": "consensus", "claim_id": cid}
        for arm in ("SYL", "FULL"):
            row[arm] = ("supported" if all(p[arm] == "supported" for p in ps) else
                        "contradicted" if any(p[arm] == "contradicted" for p in ps) else
                        "insufficient_evidence")
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# G7: scoring the completed human audit
# ---------------------------------------------------------------------------


def _read_labels(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    head, body = rows[0], rows[1:]
    li = next(i for i, h in enumerate(head) if h.startswith("label"))
    return {r[0]: r[li].strip() for r in body if r and r[li].strip()}


def weighted_cluster_ci(values: list[float], weights: list[float], clusters: list[str],
                        strata: list[str], acfg: dict[str, Any]) -> dict[str, Any]:
    """Weighted mean with a case-clustered, within-stratum percentile bootstrap (97.5%)."""
    from sigma_val.stats import _cluster_bootstrap_weights

    if not values:
        return {"estimate": None, "ci975": [None, None], "n": 0}
    v, w = np.asarray(values, float), np.asarray(weights, float)
    rng = np.random.default_rng(acfg["bootstrap_seed"])
    ids, mult = _cluster_bootstrap_weights(np.asarray(clusters, dtype=object),
                                           np.asarray(strata, dtype=object),
                                           acfg["n_resamples"], rng)
    index = {c: i for i, c in enumerate(ids.tolist())}
    col = np.fromiter((index[c] for c in clusters), dtype=np.int64, count=len(v))
    num = np.bincount(col, weights=v * w, minlength=len(ids))
    den = np.bincount(col, weights=w, minlength=len(ids))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (mult @ num) / (mult @ den)
    boot = boot[np.isfinite(boot)]
    lo, hi = float(np.quantile(boot, 0.0125)), float(np.quantile(boot, 0.9875))
    return {"estimate": float((v * w).sum() / w.sum()), "ci975": [lo, hi],
            "n": len(v), "n_cases": len(set(clusters)),
            "degenerate_interval": bool(np.isclose(lo, hi))}


def score_human_audit(audit_dir: Path, judgments: list[dict], extractions: list[dict],
                      acfg: dict[str, Any]) -> dict[str, Any]:
    """G7 estimates from the labelled workbooks (Hajek weights times theta_1 weights).

    The theta_1 weights are the exact paired-valid target weights of theta_1: only claims
    with a valid verdict in both arms for a judge carry weight for that judge. The pooled
    human theta_1 uses each claim's theta_1 weight summed over judges (as theta_1 pools
    (generator, judge) units within case); judge-specific estimates use the weights of
    theta_1 restricted to that judge (the ``by_judge`` estimand).
    """
    syl = _read_labels(audit_dir / "pass1_syllabus.csv")
    full = _read_labels(audit_dir / "pass2_full_opinion.csv")
    with (audit_dir / "key_DO_NOT_OPEN_BEFORE_LABELLING.csv").open(encoding="utf-8") as fh:
        key = {r["audit_id"]: r for r in csv.DictReader(fh)}
    paired = pair_arms(flatten_judgments(judgments))
    pooled_w: dict[tuple, float] = defaultdict(float)
    for p, w in zip(paired, theta1_weights(paired), strict=True):
        pooled_w[(p["case_id"], p["generator"], p["claim_id"])] += w
    judges = sorted({p["judge"] for p in paired})
    judge_w: dict[str, dict[tuple, float]] = {}
    jv: dict[tuple, dict[str, dict[str, str]]] = defaultdict(dict)
    for j in judges:
        pj = [p for p in paired if p["judge"] == j]
        judge_w[j] = {(p["case_id"], p["generator"], p["claim_id"]): w
                      for p, w in zip(pj, theta1_weights(pj, ("generator",)), strict=True)}
        for p in pj:
            jv[(p["case_id"], p["generator"], p["claim_id"])][j] = {"SYL": p["SYL"],
                                                                    "FULL": p["FULL"]}
    items = []
    for aid, k in key.items():
        if aid not in syl or aid not in full:
            continue
        ck = (k["case_id"], k["generator"], k["claim_id"])
        inv_pi = 1.0 / float(k["inclusion_probability"])
        items.append({"aid": aid, "key": ck, "stratum": k["stratum"],
                      "w": pooled_w.get(ck, 0.0) * inv_pi,
                      "w_judge": {j: judge_w[j].get(ck, 0.0) * inv_pi for j in judges},
                      "h_syl": syl[aid], "h_full": full[aid], "judges": jv.get(ck, {})})
    out: dict[str, Any] = {"n_labelled": len(items),
                           "n_labelled_paired_valid": sum(r["w"] > 0 for r in items)}
    if not items:
        return out

    def est(rows: list[dict], fn: Callable[[dict], float | None],
            judge: str | None = None) -> dict[str, Any]:
        keep = []
        for r in rows:
            w = r["w"] if judge is None else r["w_judge"][judge]
            v = fn(r)
            if v is not None and w > 0:
                keep.append((v, w, r))
        return weighted_cluster_ci([v for v, _, _ in keep], [w for _, w, _ in keep],
                                   [r["key"][0] for _, _, r in keep],
                                   [r["stratum"] for _, _, r in keep], acfg)

    out["human_theta1_pp"] = est(items, lambda r: 100.0 * ((r["h_full"] == "supported")
                                                           - (r["h_syl"] == "supported")))

    def acc(r: dict, j: str, arm: str) -> float | None:
        v = r["judges"].get(j, {}).get(arm)
        human = r["h_syl"] if arm == "SYL" else r["h_full"]
        return None if v is None else float(v == human)

    out["judge_accuracy"] = {f"{j}:{arm}": est(items, lambda r, j=j, arm=arm: acc(r, j, arm),
                                               judge=j)
                             for j in judges for arm in ("SYL", "FULL")}
    fs = [r for r in items if r["h_full"] == "supported"]

    def con(r: dict, j: str, arm: str) -> float | None:
        v = r["judges"].get(j, {}).get(arm)
        return None if v is None else float(v == "contradicted")

    def diff(r: dict, j: str) -> float | None:
        a, b = con(r, j, "SYL"), con(r, j, "FULL")
        return None if a is None or b is None else a - b

    out["among_human_full_supported"] = {
        j: {"contradiction_rate_SYL": est(fs, lambda r, j=j: con(r, j, "SYL"), judge=j),
            "contradiction_rate_FULL": est(fs, lambda r, j=j: con(r, j, "FULL"), judge=j),
            "paired_difference_SYL_minus_FULL": est(fs, lambda r, j=j: diff(r, j), judge=j)}
        for j in judges}
    rep_s = audit_dir / "pass3_intra_rater_repeat_syllabus.csv"
    rep_f = audit_dir / "pass3_intra_rater_repeat_full_opinion.csv"
    if rep_s.exists() and rep_f.exists():
        r_s, r_f = _read_labels(rep_s), _read_labels(rep_f)
        units = [(syl[a], r_s[a]) for a in r_s if a in syl]
        units += [(full[a], r_f[a]) for a in r_f if a in full]
        if units:
            out["intra_rater_alpha"] = krippendorff_alpha_nominal(
                [[u[0] for u in units], [u[1] for u in units]])
    return out
