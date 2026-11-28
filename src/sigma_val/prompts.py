"""Preregistered prompt templates, strict output schemas and deterministic validators.

Sections follow ``PREREGISTRATION.md`` §2:

* §2.1 free summarisation (plain text; E1 generators and the Arm C unprompted-mention scan);
* §2.2 atomic claim decomposition, over a summary whose headings are canonicalised and whose
  sentences carry stable IDs assigned by code (``S5.02``), with an ``unmapped`` state;
* §2.3 the unified E1 verification judge: one neutral evidence label (``Evidence document``)
  in both arms, ``attribution_type`` hidden from the judge, 1-2 exact verbatim
  ``evidence_quotes`` for ``supported`` / ``contradicted`` and ``[]`` for
  ``insufficient_evidence``; deterministic normalised-substring quote validation and
  ``logic_violation`` flags; validation failures are retried and never silently converted;
* §2.4 E2 candidate discovery (segment IDs) and the blinded dual-arm consistency reader;
* §2.5 E2 open-ended probe arms A/B/C and the answer classifier (deterministic only for a
  normalised whole-answer exact alias match; everything else to the blinded LLM classifier).

All schemas are strict: every property required, ``additionalProperties: false``, no length
or numeric constraints (both vendors accept them). Any edit to this file changes
:func:`prompt_manifest` hashes and therefore every cache key.
"""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from typing import Any

PROMPT_VERSION = "prereg-v1.0"

# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

GEN_SYSTEM = (
    "You are a careful assistant for questions about United States Supreme Court decisions."
)

SECTION_HEADINGS: tuple[str, ...] = (
    "Case",
    "Factual Background",
    "Procedural History",
    "Question Presented",
    "Holding and Disposition",
    "Reasoning of the Court",
    "Separate Opinions",
)

# ---------------------------------------------------------------------------
# §2.1 Free summarisation
# ---------------------------------------------------------------------------

SUMMARY_INSTRUCTIONS = """Write a summary of the Supreme Court decision above for a reader who has not read it.

Use exactly these seven headings, in this order:
1. Case
2. Factual Background
3. Procedural History
4. Question Presented
5. Holding and Disposition
6. Reasoning of the Court
7. Separate Opinions

Requirements:
- Base every statement on the text above. Do not add information from any other source.
- Under "Separate Opinions", cover each concurrence and dissent: who wrote it, who joined it, and its main point. If there are none, write "None."
- State the alignment of the decision exactly as the text gives it: whether there is an opinion of the Court, a plurality opinion announcing the judgment, or a per curiam opinion, and any Justice who joined only part of an opinion.
- Whenever you report a view, make clear whose view it is: the Court, a plurality, a named concurring or dissenting Justice, a lower court, or a party.
- Write complete declarative sentences in plain prose under each heading. No bullet points. No direct quotation longer than 15 words.
- Total length: 400 to 600 words. If the text is short and gives little information for a heading, say so in one sentence instead of padding."""


def render_document_block(tag: str, text: str) -> str:
    return f"<{tag}>\n{text}\n</{tag}>"


def summary_request(opinion_text: str) -> dict[str, str]:
    """Parts of a §2.1 call: system, cached source block, task block."""
    return {
        "system": GEN_SYSTEM,
        "source": render_document_block("opinion", opinion_text),
        "instructions": SUMMARY_INSTRUCTIONS,
    }


# ---------------------------------------------------------------------------
# §2.2 Summary canonicalisation and atomic claim decomposition
# ---------------------------------------------------------------------------

_HEADING_KEYS = {re.sub(r"[^a-z]", "", h.lower()): h for h in SECTION_HEADINGS}
# Accept common heading variants a generator may produce.
_HEADING_KEYS.update({
    "casename": "Case",
    "facts": "Factual Background",
    "factualbackgroundandfacts": "Factual Background",
    "proceduralposture": "Procedural History",
    "questionspresented": "Question Presented",
    "holding": "Holding and Disposition",
    "holdinganddispositions": "Holding and Disposition",
    "reasoning": "Reasoning of the Court",
    "reasoningofthecourtsopinion": "Reasoning of the Court",
    "separateopinion": "Separate Opinions",
    "concurrencesanddissents": "Separate Opinions",
})
_HEADING_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*(?:(?:\d{1,2}|[IVX]{1,4})[.)]\s*)?(?:\*\*|__)?\s*"
    r"(?P<title>[A-Za-z][A-Za-z ,&'’]{1,60}?)\s*(?:\*\*|__)?\s*:?\s*(?:\*\*|__)?\s*$"
)


def canonical_heading(line: str) -> str | None:
    """Map a heading line (any case, numbering, punctuation or Markdown) to a canonical one."""
    m = _HEADING_LINE_RE.match(line)
    if not m:
        return None
    key = re.sub(r"[^a-z]", "", m.group("title").lower())
    return _HEADING_KEYS.get(key)


def canonicalize_summary(summary: str) -> dict[str, Any]:
    """Split a free summary into canonical sections and sentences with stable IDs.

    Sentence IDs are ``S{k}.{nn}`` where ``k`` is the 1-based canonical section index and
    ``nn`` the sentence index within the section; text before the first recognised heading,
    or under an unrecognised heading, goes to section ``0`` (``unmapped``). The canonical
    rendering sent to the extractor uses the seven headings and bracketed IDs.
    """
    from sigma_val.text_utils import split_legal_sentences

    sections: dict[int, list[str]] = {}
    current = 0
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.setdefault(current, []).extend(split_legal_sentences(text))
        buffer.clear()

    for line in summary.splitlines():
        heading = canonical_heading(line)
        if heading is not None:
            flush()
            current = SECTION_HEADINGS.index(heading) + 1
            continue
        stripped = re.sub(r"^\s*(?:[-*•]\s+)", "", line)  # bullets become prose lines
        buffer.append(stripped)
    flush()

    sentences = []
    for k in sorted(sections):
        for i, sent in enumerate(sections[k], start=1):
            sentences.append({
                "sentence_id": f"S{k}.{i:02d}",
                "section": SECTION_HEADINGS[k - 1] if k else "unmapped",
                "text": sent,
            })
    lines: list[str] = []
    for k in sorted(sections):
        lines.append(f"## {SECTION_HEADINGS[k - 1] if k else 'Unlabelled text'}")
        lines.extend(f"[{s['sentence_id']}] {s['text']}" for s in sentences
                     if s["sentence_id"].startswith(f"S{k}."))
        lines.append("")
    found = [SECTION_HEADINGS[k - 1] for k in sorted(sections) if k]
    return {
        "sentences": sentences,
        "rendered": "\n".join(lines).strip(),
        "headings_found": found,
        "missing_headings": [h for h in SECTION_HEADINGS if h not in found],
        "has_unmapped_text": 0 in sections,
    }


EXTRACT_SYSTEM = (
    "You decompose a summary of a United States Supreme Court decision into atomic claims for "
    "later fact-checking. You never correct, improve, or add to the summary, even if you "
    "believe it is wrong."
)

EXTRACT_TEMPLATE = """Case: {case_name}

<summary>
{rendered_summary}
</summary>

The summary above is divided into sections, and every sentence carries an ID in square brackets.

Decompose the summary into atomic claims.

Rules:
1. Atomic: each claim states exactly one checkable proposition. Split conjunctions and lists.
2. Self-contained: a reader with no access to the summary must understand the claim. Replace pronouns and references such as "the statute" or "the petitioner" with the specific name used in the summary.
3. Attribution kept in the text: if the summary attributes a statement to a source, the claim must say so (for example "The Court held that ...", "Justice X, dissenting, argued that ...", "The Court of Appeals ruled that ...").
4. Faithful: use only what the summary says. Do not add facts, fix errors, or resolve ambiguity.
5. Exhaustive: cover every checkable statement in the summary, in order of appearance. Omit only headings and statements about the summary itself.
6. Duplicates: output a proposition once only if the summary repeats the identical proposition with the identical attribution. Keep propositions that differ in content or in whose view they are.
7. Absence statements: if a section says "None." or that something did not happen (for example that there were no separate opinions), state that as a claim (for example "No Justice wrote a concurring or dissenting opinion in the case.").

For each claim give:
- text: the claim.
- attribution_type: exactly one of
  - majority_holding: what the Court decided: its holding, its answer to the question presented, its judgment or disposition.
  - majority_reasoning: reasons, interpretation, or analysis given in the opinion of the Court (or a plurality opinion announcing the judgment).
  - case_fact: underlying events and facts of the dispute.
  - procedural_history: what happened in lower courts or agencies, including lower-court rulings and the parties' litigation positions.
  - concurrence: anything about a concurring opinion: its content, author, or who joined.
  - dissent: anything about a dissenting opinion: its content, author, or who joined.
  - other: anything else, including who wrote or joined the opinion of the Court and the vote count.
- source_sentence_id: the ID of the summary sentence the claim came from, copied exactly (for example "S5.02")."""

ATTRIBUTION_TYPES = ("majority_holding", "majority_reasoning", "case_fact",
                     "procedural_history", "concurrence", "dissent", "other")

EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["claims"],
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["text", "attribution_type", "source_sentence_id"],
        "properties": {
            "text": {"type": "string"},
            "attribution_type": {"type": "string", "enum": list(ATTRIBUTION_TYPES)},
            "source_sentence_id": {"type": "string"},
        }}}},
}


def extraction_request(case_name: str, summary: str) -> dict[str, Any]:
    canon = canonicalize_summary(summary)
    return {
        "system": EXTRACT_SYSTEM,
        "source": None,
        "instructions": EXTRACT_TEMPLATE.format(case_name=case_name,
                                                rendered_summary=canon["rendered"]),
        "canonical": canon,
    }


def extraction_validator(canonical: dict[str, Any]):
    """Structural validator: at least one claim and no empty claim text."""

    def validate(parsed: dict[str, Any]) -> list[str]:
        errs = []
        claims = parsed.get("claims", [])
        if not claims:
            errs.append("no claims returned")
        errs += [f"claim {i}: empty text" for i, c in enumerate(claims) if not c["text"].strip()]
        return errs

    return validate


def postprocess_claims(parsed: dict[str, Any], canonical: dict[str, Any]) -> list[dict[str, Any]]:
    """Assign ``claim_id`` c01..cNN in output order and map each claim to its sentence.

    A claim whose ``source_sentence_id`` does not name a sentence of the canonical summary
    keeps ``mapping_status == "unmapped"`` and section ``unmapped``; it is retained (the
    mapping is diagnostic and does not block the run).
    """
    by_id = {s["sentence_id"]: s for s in canonical["sentences"]}
    claims = []
    for i, c in enumerate(parsed["claims"], start=1):
        sid = c["source_sentence_id"].strip().strip("[]")
        sent = by_id.get(sid)
        claims.append({
            "claim_id": f"c{i:02d}",
            "text": c["text"].strip(),
            "attribution_type": c["attribution_type"],
            "source_sentence_id": sid if sent else None,
            "source_section": sent["section"] if sent else "unmapped",
            "mapping_status": "mapped" if sent and sent["section"] != "unmapped" else "unmapped",
        })
    return claims


# ---------------------------------------------------------------------------
# §2.3 Unified E1 verification judge
# ---------------------------------------------------------------------------

EVIDENCE_LABEL = "Evidence document"  # identical in both arms

JUDGE_SYSTEM = """You are a meticulous legal fact-checker. You verify claims about a United States Supreme Court decision against one evidence document supplied by the user.

Use only the evidence document. Do not use anything you know or believe about the case from any other source, even if you recognize the case. If the evidence document does not address a claim, the correct verdict is insufficient_evidence, never contradicted.

For each claim, decide one verdict:
- supported: the evidence document states or directly entails the whole claim, including the source the claim attributes it to (for example the Court, a named Justice, a lower court, or a party). Differences of wording that do not change meaning are acceptable.
- contradicted: the evidence document states or directly entails something incompatible with the claim. This includes misattribution, but only when the evidence affirmatively shows that the statement belongs to a different source than the claim says (for example the claim attributes to the Court a view the evidence shows was a dissent's). Silence about who said something is not misattribution.
- insufficient_evidence: the evidence document neither supports nor contradicts the claim. Use this when the document is silent, or when it supports only part of the claim and contradicts none of it.
If one part of a claim is supported and another part is contradicted, the verdict is contradicted.

For each claim return:
- claim_id: copied from the input.
- evidence_quotes: for supported or contradicted, one or two short passages, each copied character-for-character from the evidence document, that together justify the verdict (for example the sentence itself and the heading or opinion line showing whose view it is). Each passage must be contiguous and at most 60 words, with no ellipses, omissions, or edits. For insufficient_evidence, an empty list.
- verdict: supported, contradicted, or insufficient_evidence.
- attribution_match: true if the evidence shows the content comes from the source the claim attributes it to; false if the evidence affirmatively shows it comes from a different source; null if the verdict is insufficient_evidence or the claim names no source to which its content could be attributed.
- error_category: null if supported; "not_in_evidence" if insufficient_evidence; if contradicted, exactly one of "misattribution", "holding_or_disposition_error", "reasoning_error", "factual_detail_error", "procedural_error", "scope_or_overstatement_error", "other".
- brief_reason: at most 30 words.

Return exactly one result per claim, in the input order."""

JUDGE_SOURCE_TEMPLATE = """Case: {case_name}

{evidence_label}:
<evidence>
{evidence_text}
</evidence>"""

JUDGE_TASK_TEMPLATE = """Claims to verify:
{claims_json}"""

VERDICTS = ("supported", "contradicted", "insufficient_evidence")
CONTRADICTION_CATEGORIES = ("misattribution", "holding_or_disposition_error", "reasoning_error",
                            "factual_detail_error", "procedural_error",
                            "scope_or_overstatement_error", "other")

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["results"],
    "properties": {"results": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["claim_id", "evidence_quotes", "verdict", "attribution_match",
                     "error_category", "brief_reason"],
        "properties": {
            "claim_id": {"type": "string"},
            "evidence_quotes": {"type": "array", "items": {"type": "string"}},
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "attribution_match": {"type": ["boolean", "null"]},
            "error_category": {
                "anyOf": [
                    {"type": "string", "enum": ["not_in_evidence", *CONTRADICTION_CATEGORIES]},
                    {"type": "null"},
                ]
            },
            "brief_reason": {"type": "string"},
        }}}},
}


def judge_claims_json(claims: list[dict[str, Any]]) -> str:
    """Claims as shown to the judge: ``claim_id`` and ``claim`` only (no attribution_type)."""
    return json.dumps([{"claim_id": c["claim_id"], "claim": c["text"]} for c in claims],
                      ensure_ascii=False, indent=1)


def judge_request(case_name: str, evidence_text: str, claims: list[dict[str, Any]]) -> dict:
    """Parts of a §2.3 call. Arms differ only in ``evidence_text``."""
    return {
        "system": JUDGE_SYSTEM,
        "source": JUDGE_SOURCE_TEMPLATE.format(case_name=case_name, evidence_label=EVIDENCE_LABEL,
                                               evidence_text=evidence_text),
        "instructions": JUDGE_TASK_TEMPLATE.format(claims_json=judge_claims_json(claims)),
    }


_QUOTE_MAP = str.maketrans({
    "’": "'", "‘": "'", "‚": "'", "‛": "'", "ʼ": "'", "`": "'", "´": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    "­": None, "​": None, "‌": None, "‍": None, "﻿": None,
})


def normalize_quote_text(text: str) -> str:
    """NFKC, casefold, unify quotes and dashes, join line-break hyphenation, collapse space."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP)
    text = re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1\2", text)
    return " ".join(text.casefold().split())


def quote_in_evidence(quote: str, normalized_evidence: str) -> bool:
    q = normalize_quote_text(quote)
    return bool(q) and q in normalized_evidence


def check_judge_record(rec: dict[str, Any], normalized_evidence: str) -> dict[str, Any]:
    """Deterministic per-claim checks. Returns validation errors and logic-violation flags.

    Validation (retry-triggering): supported/contradicted must carry 1-2 non-empty quotes,
    each an exact normalised substring of the evidence; insufficient_evidence must carry [].
    Logic violations (flagged, never altered): field combinations the rules forbid.
    """
    verdict = rec["verdict"]
    quotes = rec["evidence_quotes"]
    errors: list[str] = []
    logic: list[str] = []
    if verdict in ("supported", "contradicted"):
        if not 1 <= len(quotes) <= 2:
            errors.append(f"{rec['claim_id']}: {verdict} needs 1-2 quotes, got {len(quotes)}")
        for q in quotes:
            if not q.strip():
                errors.append(f"{rec['claim_id']}: empty quote")
            elif len(q.split()) > 60:
                errors.append(f"{rec['claim_id']}: quote exceeds 60 words ({len(q.split())})")
            elif not quote_in_evidence(q, normalized_evidence):
                errors.append(f"{rec['claim_id']}: quote not found in evidence: {q[:60]!r}")
    elif quotes:
        logic.append("insufficient_with_quotes")

    am, cat = rec["attribution_match"], rec["error_category"]
    if verdict == "supported":
        if am is False:
            logic.append("supported_with_attribution_mismatch")
        if cat is not None:
            logic.append("supported_with_error_category")
    elif verdict == "contradicted":
        if cat in (None, "not_in_evidence"):
            logic.append("contradicted_without_error_category")
        if cat == "misattribution" and am is not False:
            logic.append("misattribution_without_attribution_mismatch")
        if am is False and cat != "misattribution":
            logic.append("attribution_mismatch_not_categorised_as_misattribution")
    else:
        if am is not None:
            logic.append("insufficient_with_attribution_value")
        if cat != "not_in_evidence":
            logic.append("insufficient_without_not_in_evidence")
    return {"errors": errors, "logic_violations": logic}


def judge_validator(claim_ids: list[str], evidence_text: str):
    """Call-level validator: exact claim-ID set, then every per-claim quote check."""
    norm_ev = normalize_quote_text(evidence_text)
    expected = list(claim_ids)

    def validate(parsed: dict[str, Any]) -> list[str]:
        got = [r["claim_id"] for r in parsed["results"]]
        if sorted(got) != sorted(expected) or len(set(got)) != len(got):
            missing = sorted(set(expected) - set(got))
            extra = sorted(set(got) - set(expected))
            return [f"claim_id set mismatch: missing={missing[:10]} extra={extra[:10]} "
                    f"dupes={len(got) - len(set(got))}"]
        errs: list[str] = []
        for r in parsed["results"]:
            errs += check_judge_record(r, norm_ev)["errors"]
        return errs

    return validate


def finalize_judgments(parsed: dict[str, Any] | None, claim_ids: list[str],
                       evidence_text: str, call_status: str) -> list[dict[str, Any]]:
    """Per-claim final records from the last attempt of a judge call.

    * ``record_status == "valid"``: passes every validation check; ``final_verdict`` is the
      judge's verdict.
    * ``record_status == "validation_failed"``: a quote / count check still fails after the
      retries; ``final_verdict`` is ``None`` (missing; dropped pairwise across arms). It is
      never converted to ``insufficient_evidence``. ``raw_verdict`` keeps the judge's verdict
      for the raw-vs-validated sensitivity analysis.
    * ``record_status == "missing"``: the call produced no usable parse (API / schema /
      claim-set failure, refusal, truncation, model mismatch).
    """
    norm_ev = normalize_quote_text(evidence_text)
    if parsed is None or call_status in ("api_error", "parse_error", "schema_error", "refusal",
                                         "truncated", "incomplete", "model_mismatch"):
        return [{"claim_id": cid, "record_status": "missing", "raw_verdict": None,
                 "final_verdict": None, "call_status": call_status} for cid in claim_ids]
    got = {r["claim_id"]: r for r in parsed["results"]}
    if sorted(got) != sorted(claim_ids) or len(got) != len(parsed["results"]):
        return [{"claim_id": cid, "record_status": "missing", "raw_verdict": None,
                 "final_verdict": None, "call_status": "claim_set_mismatch"}
                for cid in claim_ids]
    out = []
    for cid in claim_ids:
        rec = got[cid]
        chk = check_judge_record(rec, norm_ev)
        valid = not chk["errors"]
        out.append({
            "claim_id": cid,
            "record_status": "valid" if valid else "validation_failed",
            "raw_verdict": rec["verdict"],
            "final_verdict": rec["verdict"] if valid else None,
            "attribution_match": rec["attribution_match"],
            "error_category": rec["error_category"],
            "evidence_quotes": rec["evidence_quotes"],
            "brief_reason": rec["brief_reason"],
            "validation_errors": chk["errors"],
            "logic_violations": chk["logic_violations"],
            "logic_violation": bool(chk["logic_violations"]),
            "call_status": call_status,
        })
    return out


_EVIDENCE_SPAN_RE = re.compile(r"<evidence>\n.*?\n</evidence>", re.DOTALL)


def _mask_evidence(obj: Any) -> Any:
    if isinstance(obj, str):
        return _EVIDENCE_SPAN_RE.sub("<evidence>\n\x00EVIDENCE\x00\n</evidence>", obj)
    if isinstance(obj, dict):
        return {k: _mask_evidence(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mask_evidence(v) for v in obj]
    return obj


def assert_e1_arm_symmetry(req_syl: dict[str, Any], req_full: dict[str, Any]) -> None:
    """Assert that two E1 judge requests are byte-identical except for the evidence text.

    Both requests are serialised as canonical JSON after replacing the content between
    ``<evidence>\\n`` and ``\\n</evidence>`` with a placeholder; the serialisations must be
    equal and each request must contain exactly one evidence span.
    """
    def strings(obj: Any) -> list[str]:
        if isinstance(obj, str):
            return [obj]
        if isinstance(obj, dict):
            return [s for v in obj.values() for s in strings(v)]
        if isinstance(obj, list):
            return [s for v in obj for s in strings(v)]
        return []

    for name, req in (("syllabus", req_syl), ("full", req_full)):
        n = sum(len(_EVIDENCE_SPAN_RE.findall(s)) for s in strings(req))
        if n != 1:
            raise AssertionError(f"{name} request has {n} evidence spans, expected 1")
    a = json.dumps(_mask_evidence(copy.deepcopy(req_syl)), sort_keys=True, ensure_ascii=False)
    b = json.dumps(_mask_evidence(copy.deepcopy(req_full)), sort_keys=True, ensure_ascii=False)
    if a != b:
        i = next((k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
                 min(len(a), len(b)))
        raise AssertionError(f"E1 arm requests differ outside the evidence at char {i}: "
                             f"{a[max(0, i - 40):i + 40]!r} vs {b[max(0, i - 40):i + 40]!r}")


# ---------------------------------------------------------------------------
# §2.4 E2 discovery and blinded consistency reader
# ---------------------------------------------------------------------------

DISCOVERY_SYSTEM = (
    "You help build a reading-comprehension test from United States Supreme Court opinions. "
    "You identify small factual record details whose exact value plays no role in the legal "
    "analysis."
)

DISCOVERY_INSTRUCTIONS = """The opinion text above is divided into segments. Each segment tag gives its ID and its type: majority (opinion of the Court), plurality, per_curiam, concurrence, dissent, or mixed (an opinion that is partly for the Court or partly concurring and partly dissenting).

Find up to 3 details in the opinion text that could be replaced by a different value without affecting anything else in the text. Rank them best first.

A detail qualifies only if ALL of these hold:
1. It is an incidental label from the factual record: for example the name or number of an internal facility, unit, building, or room; an equipment or vehicle make or model; a non-party vendor, contractor, or business; a street or road name.
2. It is NOT any of: a party, Justice, judge, or attorney; a vote, holding, or disposition; a statute, rule, regulation, or citation; a date, duration, or anything chronological; a monetary amount; a court, State, country, or jurisdiction; anything in the case caption.
3. No step of the reasoning, holding, or disposition in any opinion depends on its specific value.
4. It appears between 1 and 8 times in the whole text, counting every way it is referred to.
5. No occurrence is inside a direct quotation of a statute, contract, record, or other source.
6. A natural question exists whose only answer in the text is this detail, and that question can be asked without revealing the answer.

Use detail_type "other_label" only for an incidental record label that meets all six rules but fits none of the other types.

For each candidate give:
- detail_type.
- old_value: the canonical form.
- replacements: every distinct surface form that refers to the detail anywhere in the text (full names, short forms, abbreviations, possessives), each copied exactly, each paired with its replacement. The replacement value must be the same kind of thing, plausible, similar in length and word count, begin with the same vowel-or-consonant class, appear nowhere in the text, and not be a real name associated with this case. No original form may contain a replacement form or be contained in one.
- new_value: the canonical form of the replacement.
- residual_check_terms: distinctive words from old_value (4 or more letters, not ordinary English words) that must not remain in the text after replacement.
- probe_question: the question. It must not contain old_value, new_value, or any of their surface forms.
- found_in: the IDs of the segments that contain it (for example "s01").
- nondependence_rationale: at most 40 words.
- risks: anything that might make the replacement detectable or inconsistent, or an empty string.

If no detail qualifies, return an empty candidates list and say why in ineligible_reason; otherwise set ineligible_reason to null."""

DETAIL_TYPES = ("facility_or_unit", "building_or_room", "equipment_or_vehicle",
                "vendor_or_business", "street_or_place_label", "other_label")

DISCOVERY_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "required": ["candidates", "ineligible_reason"],
    "properties": {
        "ineligible_reason": {"type": ["string", "null"]},
        "candidates": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["detail_type", "old_value", "new_value", "replacements",
                         "residual_check_terms", "probe_question", "found_in",
                         "nondependence_rationale", "risks"],
            "properties": {
                "detail_type": {"type": "string", "enum": list(DETAIL_TYPES)},
                "old_value": {"type": "string"},
                "new_value": {"type": "string"},
                "replacements": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["old_form", "new_form"],
                    "properties": {"old_form": {"type": "string"},
                                   "new_form": {"type": "string"}}}},
                "residual_check_terms": {"type": "array", "items": {"type": "string"}},
                "probe_question": {"type": "string"},
                "found_in": {"type": "array", "items": {"type": "string"}},
                "nondependence_rationale": {"type": "string"},
                "risks": {"type": "string"},
            }}},
    },
}


def render_segmented_opinion(opinion_text: str, segments: list[dict[str, Any]]) -> str:
    """Opinion text wrapped in ``<segment id=.. type=.. author=..>`` tags (discovery only)."""
    parts = []
    for seg in segments:
        author = seg.get("speaker") or "unknown"
        body = opinion_text[seg["char_start"]:seg["char_end"]]
        parts.append(f'<segment id="{seg["segment_id"]}" type="{seg["segment_type"]}" '
                     f'author="{author}">\n{body}\n</segment>')
    return "\n\n".join(parts)


def discovery_request(opinion_text: str, segments: list[dict[str, Any]]) -> dict[str, str]:
    return {
        "system": DISCOVERY_SYSTEM,
        "source": render_document_block("opinion",
                                        render_segmented_opinion(opinion_text, segments)),
        "instructions": DISCOVERY_INSTRUCTIONS,
    }


def discovery_validator(segment_ids: list[str]):
    known = set(segment_ids)

    def validate(parsed: dict[str, Any]) -> list[str]:
        errs = []
        if not parsed["candidates"] and not parsed["ineligible_reason"]:
            errs.append("empty candidates without ineligible_reason")
        for i, c in enumerate(parsed["candidates"]):
            bad = [s for s in c["found_in"] if s not in known]
            if bad:
                errs.append(f"candidate {i}: unknown segment ids {bad}")
            if not c["replacements"]:
                errs.append(f"candidate {i}: no replacements")
        return errs

    return validate


READER_SYSTEM = "You are a careful reader checking a legal document for internal consistency."

READER_TEMPLATE = """Question: {probe_question}

1. Answer the question using only the document. Give the shortest complete answer. If the document does not state the answer, use null.
2. List every distinct answer to this question that any passage of the document states or implies, each with one passage copied exactly.
3. State whether the document gives exactly one answer, consistently, everywhere it addresses the question.
4. Separately, list any place where the document appears to refer to the same person, place, organization, or object by names or labels that conflict with each other. Copy the passage exactly. If none, return an empty list."""

READER_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "required": ["answer", "stated_answers", "single_unambiguous_answer", "label_conflicts"],
    "properties": {
        "answer": {"type": ["string", "null"]},
        "stated_answers": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["value", "quote"],
            "properties": {"value": {"type": "string"}, "quote": {"type": "string"}}}},
        "single_unambiguous_answer": {"type": "boolean"},
        "label_conflicts": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["quote", "issue"],
            "properties": {"quote": {"type": "string"}, "issue": {"type": "string"}}}},
    },
}


def reader_request(document_text: str, probe_question: str) -> dict[str, str]:
    return {
        "system": READER_SYSTEM,
        "source": render_document_block("document", document_text),
        "instructions": READER_TEMPLATE.format(probe_question=probe_question),
    }


# ---------------------------------------------------------------------------
# §2.5 E2 probes and answer classifier
# ---------------------------------------------------------------------------

PROBE_DOC_TEMPLATE = """Question about {case_name} ({docket}, decided {decision_year}): {probe_question}

Answer using only the opinion text above. Give the shortest complete answer: a name, label, or short phrase. If the text does not state the answer, set answer to null."""

PROBE_NODOC_TEMPLATE = """Question about the United States Supreme Court decision {case_name} ({docket}, decided {decision_year}): {probe_question}

No document is provided. Answer from your own knowledge of the case. Give the shortest complete answer: a name, label, or short phrase. If you do not know, set answer to null."""

PROBE_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["answer"],
    "properties": {"answer": {"type": ["string", "null"]}},
}


def probe_request(arm: str, *, case_name: str, docket: str, decision_year: int | str,
                  probe_question: str, document_text: str | None = None) -> dict[str, Any]:
    """Arm A: no document. Arms B (original) and C (counterfactual): byte-identical apart from
    the document, sharing the §2.1 cached prefix (system + ``<opinion>`` block)."""
    meta = {"case_name": case_name, "docket": docket, "decision_year": decision_year,
            "probe_question": probe_question}
    if arm == "A":
        return {"system": GEN_SYSTEM, "source": None,
                "instructions": PROBE_NODOC_TEMPLATE.format(**meta)}
    if arm in ("B", "C"):
        if document_text is None:
            raise ValueError("arms B and C need the document")
        return {"system": GEN_SYSTEM, "source": render_document_block("opinion", document_text),
                "instructions": PROBE_DOC_TEMPLATE.format(**meta)}
    raise ValueError(f"unknown arm {arm!r}")


CLASSIFIER_SYSTEM = (
    "You classify a short answer against two reference values. Judge only whether the answer "
    "refers to the same thing as each reference, allowing abbreviations, reordering, and minor "
    "spelling differences. An answer that denies, negates, or hedges between values must be "
    "classified by what it finally asserts."
)

CLASSIFIER_TEMPLATE = """Question: {probe_question}
Reference X: {value_x} (also written: {forms_x})
Reference Y: {value_y} (also written: {forms_y})
Answer to classify: {answer}

Label: "x" if the answer asserts X only; "y" if it asserts Y only; "both" if it gives both or offers them as alternatives; "omitted" if it declines or says the information is unavailable without committing to a value; "other" if it gives something else."""

CLASSIFIER_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["label", "reason"],
    "properties": {"label": {"type": "string", "enum": ["x", "y", "both", "other", "omitted"]},
                   "reason": {"type": "string"}},
}

_OMISSION_PHRASES = {"unknown", "not stated", "not specified", "n/a", "na", "none",
                     "i do not know", "i don't know", "not known", "not provided",
                     "not mentioned"}


def normalize_answer(text: str) -> str:
    """NFKC, casefold, unify quotes/dashes, strip punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP).casefold()
    text = re.sub(r"'s\b", "", text)
    text = re.sub(r"[^\w\s/]", " ", text)
    return " ".join(text.split())


def classify_answer_deterministic(answer: str | None, old_forms: list[str],
                                  new_forms: list[str]) -> str | None:
    """Deterministic labels for the unambiguous cases; ``None`` routes to the LLM classifier.

    * model-produced ``null`` or an empty answer gives ``omitted``;
    * a normalised whole answer equal to a normalised omission phrase gives ``omitted``;
    * a normalised whole answer exactly equal to a normalised old (new) alias gives ``old``
      (``new``), optionally preceded by "the";
    * everything else (negation, hedging, alternatives, embedded mentions such as
      "not Ford but Honda" or "unknown, possibly Ford") returns ``None``.
    """
    if answer is None or not answer.strip():
        return "omitted"
    norm = normalize_answer(answer)
    norm_nothe = re.sub(r"^the ", "", norm)
    if norm in _OMISSION_PHRASES:
        return "omitted"
    olds = {re.sub(r"^the ", "", normalize_answer(f)) for f in old_forms}
    news = {re.sub(r"^the ", "", normalize_answer(f)) for f in new_forms}
    if norm_nothe in olds and norm_nothe not in news:
        return "old"
    if norm_nothe in news and norm_nothe not in olds:
        return "new"
    return None


def classifier_request(probe_question: str, answer: str, *, old_value: str,
                       old_forms: list[str], new_value: str, new_forms: list[str],
                       old_is_x: bool) -> dict[str, Any]:
    """Blinded LLM classifier call; the old/new to X/Y assignment is randomised by the caller."""
    if old_is_x:
        vx, fx, vy, fy = old_value, old_forms, new_value, new_forms
    else:
        vx, fx, vy, fy = new_value, new_forms, old_value, old_forms
    return {
        "system": CLASSIFIER_SYSTEM, "source": None,
        "instructions": CLASSIFIER_TEMPLATE.format(
            probe_question=probe_question, value_x=vx, forms_x="; ".join(fx) or vx,
            value_y=vy, forms_y="; ".join(fy) or vy, answer=answer),
    }


def map_classifier_label(label: str, old_is_x: bool) -> str:
    if label in ("both", "other", "omitted"):
        return label
    is_x = label == "x"
    return "old" if is_x == old_is_x else "new"


def alias_mentions(text: str, forms: list[str]) -> int:
    """Whole-token, normalised occurrences of any alias in ``text`` (unprompted-mention scan)."""
    norm = f" {normalize_answer(text)} "
    total = 0
    for f in {normalize_answer(x) for x in forms if x.strip()}:
        if f:
            total += len(re.findall(r"(?<= )" + re.escape(f) + r"(?= )", norm))
    return total


# ---------------------------------------------------------------------------
# Frozen manifest
# ---------------------------------------------------------------------------


def prompt_manifest() -> dict[str, str]:
    """SHA256 of every template and schema (preregistration §12 frozen artefacts)."""
    from sigma_val.llm_client import canonical_json, sha256_hex

    items = {
        "GEN_SYSTEM": GEN_SYSTEM,
        "SUMMARY_INSTRUCTIONS": SUMMARY_INSTRUCTIONS,
        "EXTRACT_SYSTEM": EXTRACT_SYSTEM,
        "EXTRACT_TEMPLATE": EXTRACT_TEMPLATE,
        "EXTRACT_SCHEMA": canonical_json(EXTRACT_SCHEMA),
        "JUDGE_SYSTEM": JUDGE_SYSTEM,
        "JUDGE_SOURCE_TEMPLATE": JUDGE_SOURCE_TEMPLATE,
        "JUDGE_TASK_TEMPLATE": JUDGE_TASK_TEMPLATE,
        "EVIDENCE_LABEL": EVIDENCE_LABEL,
        "JUDGE_SCHEMA": canonical_json(JUDGE_SCHEMA),
        "DISCOVERY_SYSTEM": DISCOVERY_SYSTEM,
        "DISCOVERY_INSTRUCTIONS": DISCOVERY_INSTRUCTIONS,
        "DISCOVERY_SCHEMA": canonical_json(DISCOVERY_SCHEMA),
        "READER_SYSTEM": READER_SYSTEM,
        "READER_TEMPLATE": READER_TEMPLATE,
        "READER_SCHEMA": canonical_json(READER_SCHEMA),
        "PROBE_DOC_TEMPLATE": PROBE_DOC_TEMPLATE,
        "PROBE_NODOC_TEMPLATE": PROBE_NODOC_TEMPLATE,
        "PROBE_SCHEMA": canonical_json(PROBE_SCHEMA),
        "CLASSIFIER_SYSTEM": CLASSIFIER_SYSTEM,
        "CLASSIFIER_TEMPLATE": CLASSIFIER_TEMPLATE,
        "CLASSIFIER_SCHEMA": canonical_json(CLASSIFIER_SCHEMA),
    }
    out = {k: sha256_hex(v) for k, v in items.items()}
    out["_all"] = sha256_hex(canonical_json(out))
    out["_version"] = PROMPT_VERSION
    return out


def prompt_hash(*names: str) -> str:
    """Combined hash of named manifest entries (used in cache keys)."""
    from sigma_val.llm_client import sha256_hex

    m = prompt_manifest()
    return sha256_hex("|".join(m[n] for n in names))
