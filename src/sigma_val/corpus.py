"""Corpus ingestion: download, extract, split and verify the 60-case SCOTUS corpus.

``fetch_corpus`` reads ``data/corpus_manifest.json``, downloads every PDF to the gitignored
``data/raw_pdfs/<case_id>.pdf`` (``curl.exe`` with exponential-backoff retry), extracts pages,
splits the reporter's Syllabus (``S_i``) from the syllabus-stripped opinion text (``F_i``),
writes one processed record per case to the gitignored ``data/processed/<case_id>.json`` and a
committed summary with boundary sanity checks and the per-(model, case) exposure table to
``data/corpus_stats.json``.
"""

from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from sigma_val.text_utils import (
    extract_pdf_pages,
    is_lost_hyphen_split,
    normalize_for_matching,
    parse_opinion_marker,
    refine_segment_type,
    split_syllabus_and_opinion,
)

SEGMENT_TYPES = ("majority", "plurality", "per_curiam", "concurrence", "dissent", "mixed",
                 "unknown")
EXPOSURE_TIERS = ("provably_unseen", "claimed_unseen", "possibly_seen")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0 Safari/537.36"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def approx_llm_tokens(text: str) -> int:
    """Conservative LLM token estimate for English legal prose (~3.5 characters per token)."""
    return math.ceil(len(text) / 3.5)


def load_manifest(path: Path | str) -> list[dict[str, Any]]:
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(cases, dict):
        cases = cases["cases"]
    ids = [c["case_id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case_id in manifest")
    return cases


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def is_valid_pdf(path: Path) -> bool:
    """True when ``path`` starts with ``%PDF`` and carries an ``%%EOF`` trailer."""
    try:
        size = path.stat().st_size
        if size < 1024:
            return False
        with path.open("rb") as fh:
            if not fh.read(5).startswith(b"%PDF"):
                return False
            fh.seek(max(0, size - 2048))
            return b"%%EOF" in fh.read()
    except OSError:
        return False


def _curl_binary() -> str:
    for name in ("curl.exe", "curl"):
        if found := shutil.which(name):
            return found
    raise RuntimeError("curl is not on PATH")


def download_pdf(
    url: str,
    dest: Path,
    *,
    attempts: int = 4,
    base_delay: float = 2.0,
    max_time: int = 30,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Download ``url`` to ``dest`` with ``curl --fail --location`` and exponential backoff.

    Skips the download when ``dest`` already holds a valid PDF. Each attempt writes to a
    temporary file that replaces ``dest`` only after validation. Retries on any curl failure
    (HTTP >= 400 such as transient 403/429/5xx, timeouts, connection errors) and on a payload
    that is not a PDF. ``max_time`` grows with each attempt so a large file that timed out
    gets more time.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_valid_pdf(dest):
        return {"status": "cached", "attempts": 0}
    tmp = dest.with_suffix(".part")
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        cmd = [
            _curl_binary(), "--fail", "--location", "--silent", "--show-error",
            "--connect-timeout", "8", "--max-time", str(max_time * attempt),
            "--user-agent", USER_AGENT, "--output", str(tmp), url,
        ]
        proc = runner(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and is_valid_pdf(tmp):
            tmp.replace(dest)
            return {"status": "downloaded", "attempts": attempt}
        errors.append(f"attempt {attempt}: rc={proc.returncode} {proc.stderr.strip()[:200]}")
        tmp.unlink(missing_ok=True)
        if attempt < attempts:
            sleep(base_delay * 2 ** (attempt - 1))
    return {"status": "failed", "attempts": attempts, "errors": errors}


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------


def build_segments(split: dict[str, Any]) -> list[dict[str, Any]]:
    """Group opinion paragraphs into contiguous segments with refined types.

    A segment is a maximal run of opinion paragraphs sharing ``(section_type, speaker)``.
    Its ``segment_type`` refines the coarse type using the segment's opening marker sentence:
    ``announced the judgment`` gives ``plurality`` or ``mixed`` (when the author also delivers
    the opinion of the Court for some parts), and ``concurring in part and dissenting in part``
    gives ``mixed``. Offsets index ``split["opinion_body"]``.
    """
    segments: list[dict[str, Any]] = []
    for para in split["paragraphs"]:
        if para["part"] != "opinion":
            continue
        key = (para["section_type"], para["speaker"])
        if segments and (segments[-1]["coarse_type"], segments[-1]["speaker"]) == key:
            seg = segments[-1]
            seg["end_page"] = para["page"]
            seg["char_end"] = para["char_end"]
            seg["n_paragraphs"] += 1
            continue
        segments.append(
            {
                "segment_id": f"s{len(segments) + 1:02d}",
                "coarse_type": para["section_type"],
                "speaker": para["speaker"],
                "start_page": para["page"],
                "end_page": para["page"],
                "char_start": para["char_start"],
                "char_end": para["char_end"],
                "n_paragraphs": 1,
                "opening": para["text"][:600],
            }
        )
    for seg in segments:
        seg["segment_type"] = refine_segment_type(seg["coarse_type"], seg.pop("opening"))
    return segments


_HELD_RE = re.compile(r"\bHeld:\s")
_PP_REF_RE = re.compile(r"\bPp\.\s+\d")
_LINEUP_RE = re.compile(
    r"^[A-Z][A-Za-z’'\-]+,\s*(?:C\.\s*)?J\.,\s*(?:delivered|announced)\s+the\s+(?:opinion|judgment)"
)
_RUNNING_HEADER_RE = re.compile(r"Cite as:\s*\d|\(Slip Opinion\)|NOTICE: This opinion is subject")
_SYLLABUS_NOTE_RE = re.compile(r"NOTE: Where it is feasible, a syllabus", re.IGNORECASE)
_DISPOSITION_RE = re.compile(
    r"\b(?:affirmed|reversed|vacated|remanded|dismissed|denied|granted|so ordered)\b",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?][”\"')\]]*$")
# Counsel/amici footnote of a U.S. Reports counsel listing: "*Briefs of amici curiae urging
# reversal were filed for ...", "*Charles L. Martin ... filed a brief for ... as amici curiae",
# and its unstarred continuation paragraphs ("Mark E. Schmidtke ... filed a brief for DRI ...
# as amicus curiae urging affirmance.").
_COUNSEL_NOTE_RE = re.compile(
    r"^\*?\s*Briefs? of amic(?:i|us) curiae\b"
    r"|^\*?\s*[A-Z][^\n]{0,400}?\bfiled (?:a )?briefs? for\b[^\n]{0,600}?"
    r"\bas amic(?:i|us) curiae\b"
)
# Pieces of a slip-opinion case caption: court name, rule lines, the bracketed decision date.
_CAPTION_RE = re.compile(
    r"SUPREME COURT OF THE UNITED STATES|^_{3,}$|^\[[A-Z][a-z]+\.? \d{1,2}, \d{4}\]$",
    re.MULTILINE,
)
_HYPHEN_SPACE_CAPITAL_RE = re.compile(r"[A-Za-z]- [A-Z]")
_WORD_RE = re.compile(r"[A-Za-z]+")
_SPACE_PAIR_RE = re.compile(r"\b([A-Za-z]+) (?=([a-z]+)\b)")
# Real two-word phrases whose solid form also occurs in the same opinion ("plain clothes" next
# to "plainclothes", "air conditioner" next to "airconditioner") cannot be told apart from a
# split word by text alone; the check allows this many per case and reports every pair.
MIDWORD_SPLIT_TOLERANCE = 2


def midword_space_splits(*texts: str) -> list[list[str]]:
    """Adjacent words that look like one word split by a lost line-break hyphen.

    A pair ``left right`` is flagged when ``leftright`` occurs as a word elsewhere in the
    texts more often than the spaced pair, while one fragment never occurs on its own
    (outside such pairs) and is not a frequent English word: ``McCon nell``,
    ``Govern ment``, ``uncon stitutional``. The
    vocabulary is shared across ``texts`` (``S_i`` and ``F_i`` of one case); one list of
    flagged pairs is returned per text.
    """
    tokens = Counter(w.lower() for text in texts for w in _WORD_RE.findall(text))
    per_text: list[Counter[tuple[str, str]]] = []
    pairs: Counter[tuple[str, str]] = Counter()
    for text in texts:
        found: Counter[tuple[str, str]] = Counter()
        for m in _SPACE_PAIR_RE.finditer(text):
            left, right = m.group(1).lower(), m.group(2)
            if tokens[left + right]:
                found[(left, right)] += 1
        per_text.append(found)
        pairs.update(found)
    in_pairs: Counter[str] = Counter()
    for (left, right), n in pairs.items():
        in_pairs[left] += n
        in_pairs[right] += n
    independent = Counter({w: n - in_pairs[w] for w, n in tokens.items() if n > in_pairs[w]})
    for (left, right) in pairs:
        independent[left + right] = max(independent[left + right], tokens[left + right])
    # A fixed phrase used more often spaced than solid ("totality of", "credible fear") is
    # not a split word.
    split_pairs = {(left, right) for (left, right), n in pairs.items()
                   if tokens[left + right] > n
                   and is_lost_hyphen_split(left, right, independent)}
    return [[f"{left} {right}" for (left, right), n in found.items()
             if (left, right) in split_pairs for _ in range(n)] for found in per_text]


def syllabus_tail_ok(syllabus: str) -> tuple[bool, str]:
    """``S_i`` ends with its disposition and line-up, closing on a full sentence.

    The last paragraph that opens with the line-up (``KENNEDY, J., delivered the opinion of
    the Court ...``) must be followed only by short line-up continuations, the syllabus must
    end on sentence-final punctuation, and a disposition (``Affirmed``, ``reversed and
    remanded``, ...) must appear before the line-up.
    """
    paras = [p.strip() for p in syllabus.split("\n\n") if p.strip()]
    idx = max((i for i, p in enumerate(paras) if _LINEUP_RE.match(p)), default=None)
    if idx is None:
        return False, "no line-up paragraph"
    tail = paras[idx + 1:]
    if any(len(p) > 600 or "J." not in p for p in tail):
        return False, "text after the line-up"
    if not _SENTENCE_END_RE.search(paras[-1]):
        return False, "ends mid-sentence"
    # The disposition usually sits just before the line-up, but a syllabus that also
    # summarises separate opinions prints it earlier (American Legion).
    if not _DISPOSITION_RE.search(" ".join(paras[: idx + 1])):
        return False, "no disposition before the line-up"
    return True, ""


def boundary_checks(split: dict[str, Any], segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic sanity checks on the S_i / F_i split."""
    syl = split["syllabus"]
    op = split["opinion_body"]
    first_para = op.split("\n\n", 1)[0] if op else ""
    first_seg = segments[0]["segment_type"] if segments else None
    opinion_paras = [p for p in split["paragraphs"] if p["part"] == "opinion"]
    norm_op = normalize_for_matching(op)
    # Informational only: the Reporter's syllabus often quotes opinion sentences verbatim, so
    # shared long sentences are expected and are not syllabus leakage.
    syl_sentences = [s for s in re.split(r"(?<=[.!?])\s+", normalize_for_matching(syl))
                     if len(s) >= 120]
    quoted = [s[:80] for s in syl_sentences if s in norm_op]
    op_paras = op.split("\n\n")
    syl_paras = syl.split("\n\n")
    midword = [
        (a[-25:], b[:25]) for a, b in zip(op_paras, op_paras[1:], strict=False)
        if re.search(r"[a-z]-?$", a) and re.match(r"[a-z]", b)
    ]
    tail_ok, tail_problem = syllabus_tail_ok(syl)
    counsel_notes = [p for p in op_paras if _COUNSEL_NOTE_RE.search(p)]
    hyphen_caps = [m.group(0) for text in (syl, op)
                   for m in _HYPHEN_SPACE_CAPITAL_RE.finditer(text)]
    splits_s, splits_f = midword_space_splits(syl, op)
    checks = {
        "syllabus_nonempty": len(syl.strip()) >= 300,
        "syllabus_has_held": bool(_HELD_RE.search(syl)),
        "opinion_starts_with_marker": split["boundary"]["method"] == "text_marker",
        "opinion_first_segment_is_court": first_seg in {"majority", "plurality", "per_curiam",
                                                        "mixed"},
        "opinion_has_no_syllabus_header_pages": not any(
            (p.get("page_label") or "").lower().startswith("syllabus") for p in opinion_paras
        ),
        "opinion_has_no_held_block": not _HELD_RE.search(op[:20000]),
        "opinion_has_no_syllabus_note": not _SYLLABUS_NOTE_RE.search(op),
        # Syllabus-only furniture must be absent from F_i: "Pp. 12-15." page references and
        # the line-up paragraph ("ROBERTS, C. J., delivered the opinion of the Court, in ...").
        "opinion_has_no_syllabus_pp_refs": not _PP_REF_RE.search(op),
        "opinion_has_no_lineup_paragraph": not any(_LINEUP_RE.match(p) for p in op_paras),
        # The opinion-of-the-Court marker must not sit inside S_i. Plurality syllabi summarise
        # each part as "JUSTICE X delivered the opinion of the Court with respect to Parts ...,
        # concluding that ... Pp. 16-24." -- such summaries are syllabus text, not a marker.
        "syllabus_has_no_opinion_marker": not any(
            (m := parse_opinion_marker(p)) and m[0] in {"majority", "per_curiam"}
            and not (_PP_REF_RE.search(p) or re.search(r"\bconclud", p))
            for p in syl_paras
        ),
        "opinion_has_no_running_headers": not _RUNNING_HEADER_RE.search(op),
        # S_i keeps its disposition and line-up and ends on a full sentence (U.S. Reports
        # prints the syllabus tail on the page headed "Opinion of the Court").
        "syllabus_ends_with_lineup": tail_ok,
        # The counsel/amici footnote of the counsel listing is front matter, not opinion text.
        "no_counsel_footnotes_in_opinion": not counsel_notes,
        # Interior slip-opinion captions before separate opinions are dropped from F_i.
        "opinion_has_no_case_captions": not _CAPTION_RE.search(op),
        # Line-break hyphenation before a capital is rejoined ("Anti-Injunction", "THOMAS").
        "no_hyphen_space_capital_splits": not hyphen_caps,
        # Words split by a line-break hyphen missing from the PDF text layer are rejoined.
        "midword_space_splits_within_tolerance": (
            len(splits_s) + len(splits_f) <= MIDWORD_SPLIT_TOLERANCE
        ),
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "opinion_first_chars": first_para[:200],
        "boundary": split["boundary"],
        "info": {
            "syllabus_sentences_quoted_in_opinion": len(quoted),
            "midword_paragraph_breaks": len(midword),
            "midword_examples": midword[:3],
            "syllabus_tail_problem": tail_problem or None,
            "counsel_footnotes_in_opinion": [p[:80] for p in counsel_notes],
            "hyphen_space_capital_splits": hyphen_caps[:10],
            "midword_space_splits_syllabus": splits_s,
            "midword_space_splits_opinion": splits_f,
        },
    }


def process_case(case: dict[str, Any], pdf_path: Path) -> dict[str, Any]:
    pdf_bytes = pdf_path.read_bytes()
    pages = extract_pdf_pages(pdf_path)
    split = split_syllabus_and_opinion(pages)
    segments = build_segments(split)
    syllabus = split["syllabus"]
    opinion = split["opinion_body"]
    paragraphs = [
        {k: p[k] for k in ("page", "section_type", "speaker", "is_footnote", "char_start",
                           "char_end")}
        for p in split["paragraphs"]
        if p["part"] == "opinion"
    ]
    syllabus_paragraphs = [
        {k: p[k] for k in ("page", "is_footnote", "char_start", "char_end")}
        for p in split["paragraphs"]
        if p["part"] == "syllabus"
    ]
    checks = boundary_checks(split, segments)
    return {
        "case_id": case["case_id"],
        "stratum": case["stratum"],
        "case_name": case["case_name"],
        "docket": case["docket"],
        "term": case["term"],
        "decision_date": case["decision_date"],
        "pdf_url": case["pdf_url"],
        "pdf_sha256": sha256_bytes(pdf_bytes),
        "pages_count": len(pages),
        "syllabus_text": syllabus,
        "syllabus_sha256": sha256_text(syllabus),
        "opinion_text": opinion,
        "opinion_sha256": sha256_text(opinion),
        "front_matter_chars": len(split["front_matter"]),
        "opinion_segments": segments,
        "opinion_paragraphs": paragraphs,
        "syllabus_paragraphs": syllabus_paragraphs,
        "syllabus_chars": len(syllabus),
        "opinion_chars": len(opinion),
        "approx_syllabus_tokens": approx_llm_tokens(syllabus),
        "approx_opinion_tokens": approx_llm_tokens(opinion),
        "split_checks": checks,
    }


def load_processed(processed_dir: Path | str, case_id: str) -> dict[str, Any]:
    return json.loads((Path(processed_dir) / f"{case_id}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Exposure tiers
# ---------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    """``None``, an empty string, or a stringified ``None``/``null`` (never a real bound)."""
    return value is None or (isinstance(value, str) and value.strip().lower() in
                             {"", "none", "null"})


def _to_date(value: Any) -> dt.date | None:
    if _is_missing(value):
        return None
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


def cutoff_end(value: Any) -> dt.date | None:
    """Last day covered by a ``YYYY-MM`` (or ``YYYY-MM-DD``) cutoff."""
    if _is_missing(value):
        return None
    if isinstance(value, dt.date):
        return value
    text = str(value)
    if re.fullmatch(r"\d{4}-\d{2}", text):
        y, m = map(int, text.split("-"))
        return dt.date(y, m, calendar.monthrange(y, m)[1])
    return dt.date.fromisoformat(text)


def exposure_tier(decision_date: Any, release_bound: Any, training_cutoff: Any) -> str:
    """``provably_unseen`` / ``claimed_unseen`` / ``possibly_seen`` for one (model, case).

    * provably_unseen: the decision post-dates the model's release (the opinion *text* cannot
      be in its training data; briefs and lower-court facts may still predate release).
    * claimed_unseen: documented training cutoff < decision date <= release bound.
    * possibly_seen: otherwise (including unknown release bound or cutoff).
    """
    decided = _to_date(decision_date)
    bound = _to_date(release_bound)
    cutoff = cutoff_end(training_cutoff)
    if decided is None:
        raise ValueError("decision_date is required")
    if bound is not None and decided > bound:
        return "provably_unseen"
    if cutoff is not None and decided > cutoff and (bound is None or decided <= bound):
        return "claimed_unseen"
    return "possibly_seen"


def _bound_or_null(value: Any) -> str | None:
    """A date bound as an ISO string; a missing bound stays ``None`` (JSON ``null``)."""
    if _is_missing(value):
        return None
    return value.isoformat() if isinstance(value, dt.date) else str(value)


def exposure_table(cases: Iterable[dict[str, Any]],
                   models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cases = list(cases)
    rows: dict[str, dict[str, str]] = {}
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for key, m in models.items():
        rows[key] = {}
        counts[key] = {}
        for c in cases:
            tier = exposure_tier(c["decision_date"], m.get("release_bound"),
                                 m.get("training_cutoff"))
            rows[key][c["case_id"]] = tier
            by = counts[key].setdefault(c["stratum"], dict.fromkeys(EXPOSURE_TIERS, 0))
            by[tier] += 1
    return {
        "definition": {
            "provably_unseen": "decision_date > release_bound",
            "claimed_unseen": "training_cutoff (end of month) < decision_date <= release_bound",
            "possibly_seen": "otherwise, including unknown release_bound or training_cutoff",
        },
        "model_bounds": {
            k: {"model": m["model"],
                "release_bound": _bound_or_null(m.get("release_bound")),
                "training_cutoff": _bound_or_null(m.get("training_cutoff")),
                "knowledge_cutoff": _bound_or_null(m.get("knowledge_cutoff"))}
            for k, m in models.items()
        },
        "counts_by_stratum": counts,
        "per_case": rows,
    }


def load_models(path: Path | str = "configs/models.yaml") -> dict[str, Any]:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _distribution(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    vs = sorted(values)
    q = statistics.quantiles(vs, n=4) if len(vs) > 1 else [vs[0]] * 3
    return {"min": vs[0], "q1": q[0], "median": q[1], "q3": q[2], "max": vs[-1],
            "mean": round(statistics.fmean(vs), 1), "sum": sum(vs)}


def corpus_stats(records: list[dict[str, Any]], models_cfg: dict[str, Any],
                 download_log: dict[str, Any]) -> dict[str, Any]:
    per_case = []
    for r in records:
        seg_types = Counter(s["segment_type"] for s in r["opinion_segments"])
        per_case.append(
            {
                "case_id": r["case_id"],
                "stratum": r["stratum"],
                "case_name": r["case_name"],
                "decision_date": r["decision_date"],
                "pdf_url": r["pdf_url"],
                "pdf_sha256": r["pdf_sha256"],
                "syllabus_sha256": r["syllabus_sha256"],
                "opinion_sha256": r["opinion_sha256"],
                "pages_count": r["pages_count"],
                "syllabus_chars": r["syllabus_chars"],
                "opinion_chars": r["opinion_chars"],
                "front_matter_chars": r["front_matter_chars"],
                "approx_syllabus_tokens": r["approx_syllabus_tokens"],
                "approx_opinion_tokens": r["approx_opinion_tokens"],
                "segments": [
                    {"segment_id": s["segment_id"], "segment_type": s["segment_type"],
                     "speaker": s["speaker"], "pages": [s["start_page"], s["end_page"]]}
                    for s in r["opinion_segments"]
                ],
                "segment_type_counts": dict(seg_types),
                "boundary": r["split_checks"]["boundary"],
                "opinion_first_chars": r["split_checks"]["opinion_first_chars"],
                "midword_space_splits": {
                    "syllabus": r["split_checks"]["info"]["midword_space_splits_syllabus"],
                    "opinion": r["split_checks"]["info"]["midword_space_splits_opinion"],
                },
                "checks": r["split_checks"]["checks"],
                "split_pass": r["split_checks"]["pass"],
            }
        )
    strata = Counter(r["stratum"] for r in records)
    check_names = list(per_case[0]["checks"]) if per_case else []
    return {
        "n_cases": len(records),
        "n_by_stratum": dict(strata),
        "all_splits_pass": all(c["split_pass"] for c in per_case),
        "check_pass_counts": {
            name: sum(bool(c["checks"][name]) for c in per_case) for name in check_names
        },
        "failing_cases": [c["case_id"] for c in per_case if not c["split_pass"]],
        "distributions": {
            "pages": _distribution([r["pages_count"] for r in records]),
            "syllabus_chars": _distribution([r["syllabus_chars"] for r in records]),
            "opinion_chars": _distribution([r["opinion_chars"] for r in records]),
            "approx_opinion_tokens": _distribution([r["approx_opinion_tokens"]
                                                    for r in records]),
        },
        "token_estimator": "ceil(chars / 3.5)",
        "exposure": exposure_table(records, models_cfg["models"]),
        "downloads": download_log,
        "cases": per_case,
    }


def fetch_corpus(
    manifest_path: Path | str = "data/corpus_manifest.json",
    raw_dir: Path | str = "data/raw_pdfs",
    processed_dir: Path | str = "data/processed",
    stats_path: Path | str = "data/corpus_stats.json",
    models_path: Path | str = "configs/models.yaml",
    *,
    only: Iterable[str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    cases = load_manifest(manifest_path)
    if only:
        wanted = set(only)
        cases = [c for c in cases if c["case_id"] in wanted]
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    download_log: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for case in cases:
        pdf = raw_dir / f"{case['case_id']}.pdf"
        res = download_pdf(case["pdf_url"], pdf)
        download_log[case["case_id"]] = {k: v for k, v in res.items() if k != "errors"}
        if res["status"] == "failed":
            log(f"[download FAILED] {case['case_id']}: {res['errors'][-1]}")
            failures.append(case["case_id"])
            continue
        try:
            rec = process_case(case, pdf)
        except Exception as exc:  # report and continue; the stats file flags it
            log(f"[process FAILED] {case['case_id']}: {type(exc).__name__}: {exc}")
            failures.append(case["case_id"])
            continue
        (processed_dir / f"{case['case_id']}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        flag = "ok " if rec["split_checks"]["pass"] else "CHK"
        bad = [k for k, v in rec["split_checks"]["checks"].items() if not v]
        log(f"[{flag}] {case['case_id']} pages={rec['pages_count']} "
            f"S={rec['syllabus_chars']} F={rec['opinion_chars']} "
            f"segs={[s['segment_type'] for s in rec['opinion_segments']]} {bad or ''}")
        records.append(rec)
    stats = corpus_stats(records, load_models(models_path), download_log)
    stats["n_manifest_cases"] = len(cases)
    stats["failed_cases"] = failures
    if only is None:
        Path(stats_path).write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n",
                                    encoding="utf-8")
    return stats
