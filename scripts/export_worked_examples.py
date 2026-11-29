"""Export verified worked examples and per-generator claim statistics.

Writes ``results/analysis/worked_examples.json`` from saved artifacts:

- ``results/v01_audit/v01_diagnostics.json``: v0.1 NLI label inversion (Ontario v. Quon) and
  the Arch Wireless reference-anchoring penalty.
- ``results/e1/full/{summaries,claims,judgments}.jsonl``: E1 claims whose verdict moves from
  ``insufficient_evidence`` or ``contradicted`` under the syllabus (SYL) to ``supported`` under
  the full opinion (FULL), with each judge's reason and validated evidence quotes; and
  per-generator claim-density statistics.
- ``results/e2/``: Gate G4 rejections and approved counterfactual items with every probe
  answer.

Each selected example is pinned by ID below and re-checked against its expected verdict
pattern, so a change in the saved results fails loudly instead of silently swapping examples.
Two optional local sources add detail when present and are skipped otherwise: the processed
corpus (``data/processed/``, to re-verify every quote as an exact normalised substring of
the syllabus or opinion) and the LLM response cache (``data/cache/llm/``, to recover the free
summary text behind the E2 unprompted-mention scan, matched by ``request_sha256``).

    uv run --extra cu130 python scripts/export_worked_examples.py
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g4_taxonomy import categorise  # noqa: E402

from sigma_val.pipeline import load_config  # noqa: E402
from sigma_val.prompts import (  # noqa: E402
    canonicalize_summary,
    normalize_quote_text,
    quote_in_evidence,
)
from sigma_val.text_utils import split_legal_sentences  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "analysis" / "worked_examples.json"
_CFG = load_config(ROOT / "configs" / "e1_e2.yaml")
JUDGES = tuple(_CFG["e1"]["judges"])
ARMS = ("SYL", "FULL")
GENERATORS = list(_CFG["e1"]["generators"])
SECTIONS = ["Case", "Factual Background", "Procedural History", "Question Presented",
            "Holding and Disposition", "Reasoning of the Court", "Separate Opinions"]

# (case_id, generator, claim_id, label)
INSUFFICIENT_TO_SUPPORTED = [
    ("scotus-2009-08-1332", "opus55", "c14", "factual background detail"),
    ("scotus-2020-19-840", "opus55", "c03", "factual background detail"),
    ("scotus-2009-08-205", "opus55", "c68", "dissent"),
    ("scotus-2017-16-285", "opus55", "c49", "dissent"),
]
CONTRADICTED_TO_SUPPORTED = [
    ("scotus-2020-19-840", "opus55", "c25", "disposition worded differently in syllabus"),
    ("scotus-2017-16-285", "opus55", "c03", "stripped caption metadata in Case heading"),
]
G4_REJECTION_EXAMPLES = ["scotus-2019-18-556", "scotus-2020-19-783", "scotus-2019-18-1334",
                         "scotus-2019-18-1048"]
E2_APPROVED_EXAMPLES = ["scotus-2019-18-1195", "scotus-2023-22-193"]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    """Rows of ``path``, or of the gzipped archive ``<path>.gz`` when only that is present."""
    if path.exists():
        f = path.open(encoding="utf-8")
    else:
        gz = path.with_name(path.name + ".gz")
        if not gz.exists():
            raise FileNotFoundError(f"neither {path} nor {gz} exists")
        f = gzip.open(gz, "rt", encoding="utf-8")
    with f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# v0.1
# ---------------------------------------------------------------------------


def v01_examples(v01: dict) -> dict:
    nli = v01["nli_label_inversion"]
    aw = v01["quon_arch_wireless"]
    rs = v01["readme_vs_summary_stats"]
    pf = v01["judge_parse_failures"]
    return {
        "nli_label_inversion": {
            "model": nli["v01_model"],
            "v01_hardcoded_label_order": nli["v01_hardcoded_label_order"],
            "checkpoint_id2label": nli["checkpoint_id2label"],
            "n_reference_sentences_scored": nli["n_reference_sentences_scored"],
            "n_flagged_contradiction": nli["n_flagged_contradiction"],
            "fraction_of_flags_that_are_true_entailment":
                nli["fraction_of_flags_that_are_true_entailment"],
            "quon_examples": nli["quon_examples"],
        },
        "arch_wireless_reference_anchoring": {
            "case": aw["case"],
            "entity": aw["entity"],
            "mentions": {"oyez_reference_summary": aw["oyez_summary_mentions"],
                         "official_syllabus": aw["official_syllabus_mentions"],
                         "opinion_body": aw["opinion_body_mentions"],
                         "grok_summary": aw["grok_summary_mentions"]},
            "official_syllabus_excerpt": aw["official_syllabus_excerpt"],
            "judges_on_grok_summary": aw["judges_on_grok_summary"],
            "interpretation": aw["interpretation"],
        },
        "readme_table_source": {"readme_claim": rs["readme_claim"],
                                "rows_match_only": rs["readme_rows_match_only"],
                                "interpretation": rs["interpretation"]},
        "judge_parse_fallbacks": {j: v["n_parse_errors"] for j, v in pf["per_judge"].items()},
        "judge_parse_fallback_behavior": pf["v01_behavior"],
        "syllabus_leakage": {k: v for k, v in v01["syllabus_leakage"].items() if k != "cases"},
    }


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------


class Corpus:
    """Optional processed corpus for quote re-verification."""

    def __init__(self) -> None:
        self.dir = ROOT / "data" / "processed"
        self._cache: dict[str, dict] = {}

    def available(self, case_id: str) -> bool:
        return (self.dir / f"{case_id}.json").exists()

    def evidence(self, case_id: str, arm: str) -> str | None:
        if not self.available(case_id):
            return None
        if case_id not in self._cache:
            d = read_json(self.dir / f"{case_id}.json")
            self._cache[case_id] = {"SYL": normalize_quote_text(d["syllabus_text"]),
                                    "FULL": normalize_quote_text(d["opinion_text"])}
        return self._cache[case_id][arm]


def e1_index() -> tuple[dict, dict, dict]:
    summaries = {(s["case_id"], s["generator"]): s
                 for s in read_jsonl(RESULTS / "e1" / "full" / "summaries.jsonl")}
    claims = {}
    for x in read_jsonl(RESULTS / "e1" / "full" / "claims.jsonl"):
        for c in x["claims"]:
            claims[(x["case_id"], x["generator"], c["claim_id"])] = c
    records: dict[tuple, dict] = defaultdict(dict)
    for j in read_jsonl(RESULTS / "e1" / "full" / "judgments.jsonl"):
        if j.get("retest"):
            continue
        for r in j["records"]:
            records[(j["case_id"], j["generator"], r["claim_id"])][(j["judge"], j["arm"])] = r
    return summaries, claims, records


def e1_example(key: tuple, label: str, pattern: str, ctx: dict) -> dict:
    case_id, gen, cid = key[:3]
    claim = ctx["claims"][(case_id, gen, cid)]
    recs = ctx["records"][(case_id, gen, cid)]
    v = {(j, a): recs[(j, a)]["final_verdict"] for j in JUDGES for a in ARMS}
    if any(recs[(j, a)]["record_status"] != "valid" for j in JUDGES for a in ARMS):
        raise SystemExit(f"{key}: not valid in every judge x arm cell")
    if pattern == "insufficient_to_supported":
        ok = all(v[(j, "SYL")] == "insufficient_evidence" and v[(j, "FULL")] == "supported"
                 for j in JUDGES)
    else:
        ok = (all(v[(j, "FULL")] == "supported" for j in JUDGES)
              and any(v[(j, "SYL")] == "contradicted" for j in JUDGES))
    if not ok:
        raise SystemExit(f"{key}: verdicts {v} no longer match pattern {pattern}")

    summary = ctx["summaries"][(case_id, gen)]
    sentences = {s["sentence_id"]: s["text"]
                 for s in canonicalize_summary(summary["text"])["sentences"]}
    judges = {}
    for j in JUDGES:
        judges[j] = {}
        for a in ARMS:
            r = recs[(j, a)]
            ev = ctx["corpus"].evidence(case_id, a)
            quotes = []
            for q in r["evidence_quotes"]:
                quotes.append({"quote": q, "verified_in_source": None if ev is None
                               else quote_in_evidence(q, ev)})
            judges[j][a] = {"verdict": r["final_verdict"], "reason": r["brief_reason"],
                            "evidence_quotes": quotes}
    return {
        "label": label,
        "case_id": case_id,
        "case_name": ctx["case_names"][case_id],
        "stratum": summary["stratum"],
        "generator": gen,
        "claim_id": cid,
        "claim": claim["text"],
        "source_section": claim["source_section"],
        "attribution_type": claim["attribution_type"],
        "summary_sentence_id": claim["source_sentence_id"],
        "summary_sentence": sentences.get(claim["source_sentence_id"]),
        "judges": judges,
    }


def pattern_counts(ctx: dict, gen: str) -> dict:
    n_is = n_cs = 0
    for (_case_id, g, _), recs in ctx["records"].items():
        if g != gen or len(recs) < 4:
            continue
        if any(r["record_status"] != "valid" for r in recs.values()):
            continue
        v = {k: r["final_verdict"] for k, r in recs.items()}
        if all(v[(j, "SYL")] == "insufficient_evidence" and v[(j, "FULL")] == "supported"
               for j in JUDGES):
            n_is += 1
        if (all(v[(j, "FULL")] == "supported" for j in JUDGES)
                and any(v[(j, "SYL")] == "contradicted" for j in JUDGES)):
            n_cs += 1
    return {"both_judges_insufficient_to_supported": n_is,
            "full_supported_both_judges_syl_contradicted_any_judge": n_cs}


def generator_stats(ctx: dict, summary: dict) -> dict:
    """Claim density, section mix and per-section contribution to each generator's theta_1."""
    extractions = read_jsonl(RESULTS / "e1" / "full" / "claims.jsonl")
    e1 = summary["e1"]
    rs = e1["ranking_survival"]
    rank = {arm: {g: i + 1 for i, g in enumerate(sorted(GENERATORS, key=lambda g: -m[g]))}
            for arm, m in (("SYL", rs["means_x"]), ("FULL", rs["means_y"]))}

    # Paired-valid observations, as in sigma_val.analysis (claims valid in both arms per judge).
    units: dict[tuple, list[tuple[str, int]]] = defaultdict(list)
    for (case_id, gen, cid), recs in ctx["records"].items():
        sec = ctx["claims"][(case_id, gen, cid)]["source_section"]
        for j in JUDGES:
            syl, full = recs.get((j, "SYL")), recs.get((j, "FULL"))
            if not syl or not full or syl["record_status"] != "valid" \
                    or full["record_status"] != "valid":
                continue
            d = int(full["final_verdict"] == "supported") - int(
                syl["final_verdict"] == "supported")
            units[(gen, case_id, j)].append((sec, d))

    out = {}
    for g in GENERATORS:
        xs = [x for x in extractions if x["generator"] == g]
        ws = [s["word_count"] for (c, gg), s in ctx["summaries"].items() if gg == g]
        n_claims = [x["n_claims"] for x in xs]
        sec_counts = Counter(c["source_section"] for x in xs for c in x["claims"])
        att_counts = Counter(c["attribution_type"] for x in xs for c in x["claims"])
        per_case: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for (gen, case_id, _j), obs in units.items():
            if gen != g:
                continue
            for sec in [*SECTIONS, "unmapped"]:
                per_case[sec][case_id].append(
                    100.0 * sum(d for s, d in obs if s == sec) / len(obs))
        contrib = {sec: float(np.mean([np.mean(v) for v in per_case[sec].values()]))
                   for sec in [*SECTIONS, "unmapped"]}
        theta = e1["by_generator"][g]
        if not np.isclose(sum(contrib.values()), theta["estimate"], atol=1e-6):
            raise SystemExit(f"section contributions for {g} do not sum to theta_1")
        out[g] = {
            "n_summaries": len(xs),
            "mean_claims_per_summary": float(np.mean(n_claims)),
            "median_claims_per_summary": float(np.median(n_claims)),
            "mean_summary_words": float(np.mean(ws)),
            "claims_per_100_words": float(100 * np.mean(n_claims) / np.mean(ws)),
            "mean_claims_per_section": {s: sec_counts[s] / len(xs) for s in SECTIONS},
            "mean_claims_per_attribution": {k: v / len(xs) for k, v in sorted(att_counts.items())},
            "support_rate_syl": rs["means_x"][g],
            "support_rate_full": rs["means_y"][g],
            "rank_syl": rank["SYL"][g],
            "rank_full": rank["FULL"][g],
            "theta1_pp": theta,
            "theta1_contribution_by_section_pp": contrib,
        }
    hi_g = max(GENERATORS, key=lambda g: out[g]["theta1_pp"]["estimate"])
    lo_g = min(GENERATORS, key=lambda g: out[g]["theta1_pp"]["estimate"])
    gap = {s: out[hi_g]["theta1_contribution_by_section_pp"][s]
           - out[lo_g]["theta1_contribution_by_section_pp"][s] for s in SECTIONS}
    return {
        "label": "exploratory (generator contrasts)",
        "per_generator": out,
        f"{hi_g}_minus_{lo_g}_theta1_gap_by_section_pp": gap,
        f"{hi_g}_minus_{lo_g}_theta1_gap_pp": (out[hi_g]["theta1_pp"]["estimate"]
                                               - out[lo_g]["theta1_pp"]["estimate"]),
    }


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------


def cache_texts(request_hashes: set[str]) -> dict[str, str]:
    root = ROOT / "data" / "cache" / "llm"
    found: dict[str, str] = {}
    if not root.exists():
        return found
    for gen in GENERATORS:
        for p in (root / gen).rglob("*.json"):
            try:
                d = read_json(p)
            except (OSError, json.JSONDecodeError):
                continue
            h = d.get("request_sha256")
            if h in request_hashes and isinstance(d.get("text"), str):
                found[h] = d["text"]
    return found


def snippet(text: str | None, forms: list[str]) -> list[str]:
    if not text:
        return []
    norm_forms = [f.casefold() for f in forms]
    return [s.strip() for s in split_legal_sentences(text)
            if any(f in s.casefold() for f in norm_forms)]


def e2_examples(summary: dict) -> dict:
    g4 = read_json(RESULTS / "e2" / "g4_audit_summary.json")
    rejected = {r["case_id"]: r for r in categorise(
        read_json(RESULTS / "e2" / "g4_audit_rejections.json")["rejected"])}
    screened = {r["case_id"]: r for r in read_jsonl(RESULTS / "e2" / "e2_screened.jsonl")}
    approved = {r["case_id"]: r for r in read_jsonl(RESULTS / "e2" / "e2_items_approved.jsonl")}
    trials = read_jsonl(RESULTS / "e2" / "e2_trials.jsonl")
    scans = read_jsonl(RESULTS / "e2" / "e2_mention_scan.jsonl")
    texts = cache_texts({s["request_sha256"] for s in scans
                         if s["case_id"] in E2_APPROVED_EXAMPLES})

    rej = []
    for cid in G4_REJECTION_EXAMPLES:
        r, s = rejected[cid], screened[cid]
        rej.append({"case_id": cid, "case_name": s["case_name"], "stratum": r["stratum"],
                    "detail_type": s["detail_type"], "old_value": r["old_value"],
                    "new_value": r["new_value"], "probe_question": s["probe_question"],
                    "category": r["category_label"], "g4_reason": r["reason"]})

    items = []
    for cid in E2_APPROVED_EXAMPLES:
        it = approved[cid]
        answers = defaultdict(dict)
        for t in trials:
            if t["case_id"] == cid:
                answers[t["generator"]][t["arm"]] = {"answer": t["answer"], "label": t["label"],
                                                     "classifier": t["method"]}
        mentions = defaultdict(dict)
        for s in scans:
            if s["case_id"] != cid:
                continue
            arm = s["arm"]
            forms = it["new_forms"] if arm == "C_summary" else it["old_forms"]
            mentions[s["generator"]][arm] = {
                "old_mentions": s["old_mentions"], "new_mentions": s["new_mentions"],
                "word_count": s["word_count"],
                "sentences_naming_value": snippet(texts.get(s["request_sha256"]), forms),
            }
        items.append({
            "case_id": cid, "case_name": it["case_name"], "stratum": it["stratum"],
            "detail_type": it["detail_type"], "old_value": it["old_value"],
            "new_value": it["new_value"], "n_replacements": it["n_replacements"],
            "probe_question": it["probe_question"],
            "nondependence_rationale": it["nondependence_rationale"],
            "answers_by_generator": {g: answers[g] for g in GENERATORS},
            "free_summary_mentions_by_generator": {g: mentions[g] for g in GENERATORS},
        })
    return {
        "status": summary["e2"]["status"],
        "g4_counts": g4["counts"],
        "rejection_examples": rej,
        "approved_examples": items,
        "summary_text_source": ("data/cache/llm (local, gitignored), matched by request_sha256"
                                if texts else "unavailable (no local response cache)"),
    }


def main() -> None:
    summary = read_json(RESULTS / "analysis" / "summary.json")
    v01 = read_json(RESULTS / "v01_audit" / "v01_diagnostics.json")
    manifest = read_json(ROOT / "data" / "corpus_manifest.json")
    summaries, claims, records = e1_index()
    ctx = {"summaries": summaries, "claims": claims, "records": records, "corpus": Corpus(),
           "case_names": {m["case_id"]: m["case_name"] for m in manifest}}

    out = {
        "banner": summary["banner"],
        "analysis_commit": summary["code"]["commit"],
        "note": ("Examples are pinned by ID and re-checked against their verdict pattern. "
                 "verified_in_source is null when data/processed/ is absent."),
        "v01": v01_examples(v01),
        "e1": {
            "pattern_counts_opus55": pattern_counts(ctx, "opus55"),
            "syl_insufficient_to_full_supported": [
                e1_example(k, k[3], "insufficient_to_supported", ctx)
                for k in INSUFFICIENT_TO_SUPPORTED],
            "syl_contradicted_to_full_supported": [
                e1_example(k, k[3], "contradicted_to_supported", ctx)
                for k in CONTRADICTED_TO_SUPPORTED],
        },
        "generator_claim_density": generator_stats(ctx, summary),
        "e2": e2_examples(summary),
    }
    bad = [(ex["case_id"], ex["claim_id"], q["quote"])
           for group in ("syl_insufficient_to_full_supported",
                         "syl_contradicted_to_full_supported")
           for ex in out["e1"][group] for j in ex["judges"].values() for a in j.values()
           for q in a["evidence_quotes"] if q["verified_in_source"] is False]
    if bad:
        raise SystemExit(f"quotes not found in source text: {bad}")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
