"""Audit of the v0.1 hackathon artifacts (git tag ``v0.1-hackathon``).

Reads the v0.1 ``outputs/`` and ``oyez-data/`` directories and records, with exact counts:

1. corpus size (cases, summarizers, judges);
2. the NLI label inversion (hard-coded label order vs. the checkpoint's ``id2label``);
3. that every extracted source text v0.1 summarized still contains the official Syllabus;
4. the Ontario v. Quon "Arch Wireless" case: named in the official syllabus, absent from the
   Oyez reference, and penalized by the Opus 4.5 judge;
5. the README results table vs. the per-judge summary statistics;
6. judge parse failures that v0.1 silently scored 3/5 + 3/5.

No model is run and no API is called; the only optional network access is downloading the v0.1
NLI checkpoint's ``config.json`` to read its ``id2label``.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

V01_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
V01_HARDCODED_LABELS = ["contradiction", "neutral", "entailment"]
# id2label of the v0.1 checkpoint as published on the Hugging Face Hub; verified at audit time
# when the Hub is reachable.
V01_EXPECTED_ID2LABEL = {"0": "entailment", "1": "neutral", "2": "contradiction"}

_OPINION_START_RE = re.compile(
    r"(?:MR\.\s+)?(?:THE\s+)?(?:CHIEF\s+)?JUSTICE\s+(?:[A-Z][A-Za-z’'\-]+\s+)?"
    r"(?:delivered the opinion of the Court|announced the judgment of the Court)"
    r"|PER\s+CURIAM\.",
    re.IGNORECASE,
)


def _norm_ws(text: str) -> str:
    return " ".join(text.split())


def _case_and_model(stem: str, suffix: str) -> tuple[str, str]:
    base = stem[: -len(suffix)] if suffix and stem.endswith(suffix) else stem
    case, model = base.rsplit("_", 1)
    return case, model


def _fetch_id2label(model_id: str) -> tuple[dict[str, str] | None, str]:
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model_id, "config.json")
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in cfg["id2label"].items()}, "huggingface_hub"
    except Exception as exc:  # offline or hub error
        return None, f"unavailable ({type(exc).__name__})"


def audit_nli(outputs: Path) -> dict[str, Any]:
    files = sorted((outputs / "nli_results").glob("*_nli.json"))
    id2label, source = _fetch_id2label(V01_NLI_MODEL)
    effective = id2label or V01_EXPECTED_ID2LABEL
    # v0.1 named index i as V01_HARDCODED_LABELS[i]; the true label of index i is effective[i].
    relabel = {V01_HARDCODED_LABELS[int(i)]: lab.lower() for i, lab in effective.items()}

    total_sentences = 0
    flagged = 0
    flagged_true_label: Counter[str] = Counter()
    per_model: dict[str, dict[str, float]] = defaultdict(lambda: {"sentences": 0, "flagged": 0})
    cases: set[str] = set()
    examples: list[dict[str, Any]] = []
    for f in files:
        case, model = _case_and_model(f.stem, "_nli")
        cases.add(case)
        data = json.loads(f.read_text(encoding="utf-8"))
        for row in data["sentence_results"]:
            total_sentences += 1
            per_model[model]["sentences"] += 1
            if row["label"] != "contradiction":
                continue
            flagged += 1
            per_model[model]["flagged"] += 1
            stored = row["probabilities"]
            true_probs = {relabel[k]: v for k, v in stored.items()}
            true_label = max(true_probs, key=true_probs.__getitem__)
            flagged_true_label[true_label] += 1
            sentence = row["sentence"]
            if case.startswith("1 Ontario v. Quon") and model == "grok-4.1-fast" and (
                "Ninth Circuit reversed" in sentence or "Stevens concurred" in sentence
            ):
                examples.append(
                    {
                        "case": case,
                        "summarizer": model,
                        "reference_sentence": row["sentence"],
                        "v01_label": row["label"],
                        "v01_stored_probabilities": stored,
                        "true_probabilities_under_id2label": true_probs,
                        "true_label": true_label,
                    }
                )
    for stats in per_model.values():
        stats["flagged_rate"] = stats["flagged"] / stats["sentences"] if stats["sentences"] else 0
    return {
        "v01_model": V01_NLI_MODEL,
        "v01_hardcoded_label_order": V01_HARDCODED_LABELS,
        "checkpoint_id2label": effective,
        "id2label_source": source if id2label else f"expected (hub {source})",
        "index_to_v01_name_to_true_label": {
            str(i): {"v01_name": V01_HARDCODED_LABELS[int(i)], "true_label": lab}
            for i, lab in sorted(effective.items())
        },
        "v01_direction": "premise = LLM summary sentence, hypothesis = Oyez reference sentence; "
        "loop stops at the first summary sentence labelled 'contradiction'",
        "n_result_files": len(files),
        "n_cases": len(cases),
        "n_reference_sentences_scored": total_sentences,
        "n_flagged_contradiction": flagged,
        "flagged_by_true_label": dict(flagged_true_label),
        "fraction_of_flags_that_are_true_entailment": (
            flagged_true_label.get("entailment", 0) / flagged if flagged else None
        ),
        "per_summarizer": {k: dict(v) for k, v in sorted(per_model.items())},
        "quon_examples": examples,
        "interpretation": (
            "Every v0.1 'contradiction' flag is an argmax of logit index 0, which this checkpoint "
            "labels 'entailment'. v0.1 therefore penalized summaries for sentences the model "
            "judged ENTAILED, and could never flag a true contradiction (index 2, which v0.1 "
            "called 'entailment')."
        ),
    }


def _squash(text: str) -> tuple[str, list[int]]:
    """Text with whitespace, hyphens and soft hyphens removed, plus an index map back."""
    import unicodedata

    chars, index = [], []
    for i, ch in enumerate(text):
        if ch.isspace() or ch in "-­":
            continue
        for c in unicodedata.normalize("NFKC", ch):
            chars.append(c)
            index.append(i)
    return "".join(chars), index


def _locate(haystack: str, needle: str, key_chars: int = 80) -> int | None:
    squashed_hay, index = _squash(haystack)
    key = _squash(needle)[0][:key_chars]
    if len(key) < 20:
        return None
    pos = squashed_hay.find(key)
    return index[pos] if pos >= 0 else None


def audit_syllabus(outputs: Path, raw_pdfs: Path | None) -> dict[str, Any]:
    from sigma_val.text_utils import extract_pdf_pages, split_syllabus_and_opinion

    rows = []
    for f in sorted((outputs / "extracted_texts").glob("*.txt"),
                    key=lambda p: int(p.name.split()[0])):
        raw = f.read_text(encoding="utf-8")
        norm = _norm_ws(raw)
        syl_idx = norm.find("Syllabus")
        split = None
        pdfs = sorted(raw_pdfs.glob(f"{f.stem} *.pdf")) if raw_pdfs is not None else []
        if pdfs:
            split = split_syllabus_and_opinion(extract_pdf_pages(pdfs[0]))
        # Locate the opinion of the Court in the v0.1 text. Preferred: the first characters of
        # the PDF-derived opinion body, compared with all whitespace removed (v0.1's extractor
        # broke small caps into "J USTICE"). Fallback: the first opinion-start marker.
        start = _locate(norm, split["opinion_body"][:400]) if split else None
        method = "pdf_opinion_prefix"
        if start is None:
            m = _OPINION_START_RE.search(norm, max(syl_idx, 0) + 1) if syl_idx >= 0 else None
            start, method = (m.start() if m else None), "marker_regex"
        row: dict[str, Any] = {
            "case": f.stem,
            "contains_Syllabus": "Syllabus" in raw,
            "full_text_chars": len(raw),
            "full_text_chars_whitespace_normalized": len(norm),
            "syllabus_offset_normalized": syl_idx,
            "opinion_start_offset_normalized": start,
            "opinion_start_method": method,
            # Everything v0.1 sent before the opinion of the Court: syllabus plus front matter
            # (counsel listing or slip-opinion title block).
            "pre_opinion_chars_normalized": (start - syl_idx) if start and syl_idx >= 0
            else None,
        }
        if row["pre_opinion_chars_normalized"] is not None:
            row["pre_opinion_fraction"] = row["pre_opinion_chars_normalized"] / len(norm)
        if split is not None:
            row["pdf"] = pdfs[0].name
            row["pdf_syllabus_chars"] = len(split["syllabus"])
            row["pdf_front_matter_chars"] = len(split["front_matter"])
            row["pdf_opinion_body_chars"] = len(split["opinion_body"])
            row["pdf_boundary_page"] = split["boundary"]["page"]
            row["pdf_boundary_marker"] = split["boundary"]["marker"]
            row["pdf_syllabus_fraction_of_full_text"] = len(split["syllabus"]) / (
                len(split["syllabus"]) + len(split["front_matter"]) + len(split["opinion_body"])
            )
        rows.append(row)
    return {
        "n_extracted_texts": len(rows),
        "n_containing_Syllabus": sum(r["contains_Syllabus"] for r in rows),
        "all_contain_Syllabus": all(r["contains_Syllabus"] for r in rows),
        "interpretation": (
            "v0.1 sent the full extracted PDF text, official Syllabus included, to every "
            "summarizer, so summaries could paraphrase the Reporter's syllabus instead of the "
            "opinion."
        ),
        "cases": rows,
    }


def audit_quon(outputs: Path, oyez: Path, raw_pdfs: Path | None) -> dict[str, Any]:
    case = "1 Ontario v. Quon"
    out: dict[str, Any] = {"case": case, "entity": "Arch Wireless"}
    oyez_text = (oyez / f"{case} summary.txt").read_text(encoding="utf-8")
    out["oyez_summary_mentions"] = oyez_text.count("Arch Wireless")
    if raw_pdfs is not None:
        from sigma_val.text_utils import extract_pdf_pages, split_syllabus_and_opinion

        pdf = next(raw_pdfs.glob(f"{case} *.pdf"))
        split = split_syllabus_and_opinion(extract_pdf_pages(pdf))
        out["official_syllabus_mentions"] = split["syllabus"].count("Arch Wireless")
        out["opinion_body_mentions"] = split["opinion_body"].count("Arch Wireless")
        idx = split["syllabus"].find("Arch Wireless")
        out["official_syllabus_excerpt"] = split["syllabus"][max(0, idx - 80) : idx + 120]
    extracted = (outputs / "extracted_texts" / f"{case}.txt").read_text(encoding="utf-8")
    out["v01_extracted_text_mentions"] = _norm_ws(extracted).count("Arch Wireless")
    summary = (outputs / "llm_summaries" / f"{case}_grok-4.1-fast.txt").read_text(encoding="utf-8")
    out["grok_summary_mentions"] = summary.count("Arch Wireless")

    judges = {}
    for judge_dir in sorted((outputs / "judge_results").iterdir()):
        f = judge_dir / f"{case}_grok-4.1-fast_judge.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        penalties = [
            e for e in data.get("factual_errors", [])
            if "Arch Wireless" in e.get("error_quote", "") or "Arch Wireless" in e.get("issue", "")
        ]
        judges[judge_dir.name] = {
            "factual_accuracy": data.get("factual_accuracy"),
            "completeness": data.get("completeness"),
            "judge_score": data.get("judge_score"),
            "n_factual_errors": len(data.get("factual_errors", [])),
            "arch_wireless_penalties": penalties,
        }
    out["judges_on_grok_summary"] = judges
    out["interpretation"] = (
        "The Opus 4.5 judge was given only the Oyez summary as ground truth, so it scored a "
        "detail that is correct and stated in the official syllabus as a factual error."
    )
    return out


def _parse_readme_table(readme: Path) -> list[dict[str, Any]]:
    rows = []
    in_table = False
    for line in readme.read_text(encoding="utf-8").splitlines():
        if line.startswith("| Rank | Model | Score"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
            if set(cells[0]) <= {"-"}:
                continue
            rows.append(
                {
                    "rank": int(cells[0]),
                    "model": cells[1],
                    "score": float(cells[2]),
                    "nli": float(cells[3]),
                    "judge": float(cells[4]),
                    "coverage": float(cells[5]),
                }
            )
    return rows


def audit_readme_stats(outputs: Path, readme: Path) -> dict[str, Any]:
    stats_csv = outputs / "visualizations" / "benchmark_summary_stats.csv"
    per_judge: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with stats_csv.open(encoding="utf-8") as fh:
        for i, row in enumerate(csv.reader(fh)):
            if i < 3 or not row or not row[0]:
                continue
            judge, model = row[0], row[1]
            per_judge[judge][model] = {
                "composite": float(row[2]),
                "composite_std": float(row[3]),
                "nli": float(row[4]),
                "judge": float(row[5]),
                "coverage": float(row[6]),
            }

    # Recompute from the raw evaluation log with the v0.1 plotting filter.
    log_stats: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    log_path = outputs / "evaluation_log.csv"
    if log_path.exists():
        latest: dict[tuple[str, str, str], dict[str, str]] = {}
        with log_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                judge = row["Judge_Model"].split("/")[-1]
                if judge not in per_judge:
                    continue
                key = (row["Case"], row["Summarizer_Model"], row["Judge_Model"])
                if key not in latest or row["Timestamp"] >= latest[key]["Timestamp"]:
                    latest[key] = row
        acc: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for (_, summ, judge), row in latest.items():
            acc[(judge.split("/")[-1], summ.split("/")[-1].split(":")[0])].append(row)
        for (judge, model), rows in acc.items():
            log_stats[judge][model] = {
                "n_cases": len(rows),
                "composite": round(sum(float(r["Composite_Score"]) for r in rows) / len(rows), 4),
                "judge": round(sum(float(r["Judge_Score"]) for r in rows) / len(rows), 4),
            }

    readme_rows = _parse_readme_table(readme)
    judges = sorted(per_judge)
    comparison = []
    for r in readme_rows:
        model = r["model"]
        entry: dict[str, Any] = {"model": model, "readme": r}
        for j in judges:
            entry[j] = per_judge[j].get(model)
        if len(judges) == 2 and all(per_judge[j].get(model) for j in judges):
            a, b = (per_judge[j][model] for j in judges)
            entry["mean_of_two_judges"] = {
                "composite": round((a["composite"] + b["composite"]) / 2, 4),
                "judge": round((a["judge"] + b["judge"]) / 2, 4),
            }
        matches = [
            j for j in judges
            if per_judge[j].get(model)
            and abs(per_judge[j][model]["composite"] - r["score"]) < 5e-4
            and abs(per_judge[j][model]["judge"] - r["judge"]) < 5e-4
        ]
        entry["readme_matches_judge"] = matches
        comparison.append(entry)
    matched = {j for e in comparison for j in e["readme_matches_judge"]}
    return {
        "readme_claim": "Judge scores shown are averaged across Opus 4.5 and Gemini Flash "
        "Preview judges.",
        "per_judge_summary_stats_csv": {k: dict(v) for k, v in per_judge.items()},
        "recomputed_from_evaluation_log": {k: dict(v) for k, v in log_stats.items()},
        "readme_table": readme_rows,
        "comparison": comparison,
        "readme_rows_match_only": sorted(matched),
        "interpretation": (
            "The README table reproduces the gemini-3-flash-preview judge rows exactly, not the "
            "Opus/Gemini average it claims; under Opus 4.5 every composite and judge score is "
            "lower."
        ),
    }


def audit_judge_parse_failures(outputs: Path) -> dict[str, Any]:
    out = {}
    for judge_dir in sorted((outputs / "judge_results").iterdir()):
        files = sorted(judge_dir.glob("*_judge.json"))
        failures = []
        for f in files:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("parse_error"):
                failures.append(
                    {
                        "file": f.name,
                        "factual_accuracy": data.get("factual_accuracy"),
                        "completeness": data.get("completeness"),
                        "judge_score": data.get("judge_score"),
                    }
                )
        out[judge_dir.name] = {"n_files": len(files), "n_parse_errors": len(failures),
                               "parse_errors": failures}
    return {
        "v01_behavior": "parse_judge_response() returned factual_accuracy=3, completeness=3 "
        "(judge_score 0.6) whenever the judge reply was not valid JSON",
        "per_judge": out,
    }


def run_audit(
    outputs: Path,
    oyez: Path,
    readme: Path,
    raw_pdfs: Path | None = None,
) -> dict[str, Any]:
    summaries = sorted((outputs / "llm_summaries").glob("*.txt"))
    cases = sorted({_case_and_model(p.stem, "")[0] for p in summaries},
                   key=lambda c: int(c.split()[0]))
    models = sorted({_case_and_model(p.stem, "")[1] for p in summaries})
    judges = sorted(p.name for p in (outputs / "judge_results").iterdir() if p.is_dir())
    oyez_cases = sorted({p.name.rsplit(" summary", 1)[0] for p in oyez.glob("*summary.txt")},
                        key=lambda c: int(c.split()[0]))
    pdf_cases = sorted({p.name.split(" full")[0] for p in oyez.glob("*.pdf")},
                       key=lambda c: int(c.split()[0]))
    return {
        "audit": "sigma-val v0.1 diagnostics",
        "v01_git_tag": "v0.1-hackathon",
        "corpus": {
            "n_cases": len(cases),
            "n_summarizers": len(models),
            "n_judges": len(judges),
            "cases": cases,
            "summarizers": models,
            "judges": judges,
            "n_oyez_summaries": len(oyez_cases),
            "n_pdfs": len(pdf_cases),
            "oyez_cases_without_pdf": sorted(set(oyez_cases) - set(pdf_cases)),
        },
        "nli_label_inversion": audit_nli(outputs),
        "syllabus_leakage": audit_syllabus(outputs, raw_pdfs),
        "quon_arch_wireless": audit_quon(outputs, oyez, raw_pdfs),
        "readme_vs_summary_stats": audit_readme_stats(outputs, readme),
        "judge_parse_failures": audit_judge_parse_failures(outputs),
    }


def write_audit(result: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
