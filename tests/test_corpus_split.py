"""Corpus ingestion: downloads, segment refinement, exposure tiers, split checks."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from sigma_val import corpus as C
from sigma_val.text_utils import _merge_midword_breaks, refine_segment_type

PDF = b"%PDF-1.7\n" + b"x" * 2000 + b"\n%%EOF\n"


def test_download_retries_with_backoff_then_succeeds(tmp_path):
    calls, sleeps = [], []

    def runner(cmd, **kw):
        calls.append(cmd)
        out = cmd[cmd.index("--output") + 1]
        if len(calls) < 3:
            return SimpleNamespace(returncode=22, stderr="HTTP 403")
        with open(out, "wb") as fh:
            fh.write(PDF)
        return SimpleNamespace(returncode=0, stderr="")

    dest = tmp_path / "x.pdf"
    res = C.download_pdf("https://example.org/x.pdf", dest, runner=runner, sleep=sleeps.append)
    assert res == {"status": "downloaded", "attempts": 3}
    assert sleeps == [2.0, 4.0]
    assert "--fail" in calls[0] and "--location" in calls[0]
    assert calls[0][calls[0].index("--connect-timeout") + 1] == "8"
    assert C.download_pdf("u", dest, runner=runner)["status"] == "cached"


def test_download_rejects_html_payload_and_gives_up(tmp_path):
    def runner(cmd, **kw):
        out = cmd[cmd.index("--output") + 1]
        with open(out, "wb") as fh:
            fh.write(b"<html>blocked</html>" * 100)
        return SimpleNamespace(returncode=0, stderr="")

    res = C.download_pdf("u", tmp_path / "y.pdf", runner=runner, sleep=lambda s: None)
    assert res["status"] == "failed" and res["attempts"] == 4
    assert not (tmp_path / "y.pdf").exists()


def test_curl_binary_found():
    assert subprocess.run([C._curl_binary(), "--version"], capture_output=True).returncode == 0


@pytest.mark.parametrize("coarse, opening, expected", [
    ("majority", "JUSTICE KAGAN delivered the opinion of the Court.", "majority"),
    ("majority", "JUSTICE ALITO announced the judgment of the Court and delivered the opinion "
                 "of the Court with respect to Parts I, II-B, and an opinion with respect to "
                 "Parts II-A, in which THE CHIEF JUSTICE joins.", "mixed"),
    ("majority", "JUSTICE BREYER announced the judgment of the Court and delivered an opinion, "
                 "in which JUSTICE KENNEDY joins.", "plurality"),
    ("dissent", "JUSTICE THOMAS, concurring in part and dissenting in part.", "mixed"),
    ("dissent", "JUSTICE SOTOMAYOR, with whom JUSTICE KAGAN joins, dissenting.", "dissent"),
    ("concurrence", "JUSTICE GORSUCH, concurring.", "concurrence"),
    ("per_curiam", "PER CURIAM.", "per_curiam"),
])
def test_refine_segment_type(coarse, opening, expected):
    assert refine_segment_type(coarse, opening) == expected


def test_midword_break_repair():
    flat = [
        {"page": 1, "text": "The Code prohibits debtors from discharg", "is_footnote": False},
        {"page": 1, "text": "ing debts. Discharging debts is common.", "is_footnote": False},
        {"page": 1, "text": "public class Math", "is_footnote": False},
        {"page": 1, "text": "Another sentence.", "is_footnote": False},
    ]
    out = _merge_midword_breaks(flat)
    assert out[0]["text"].startswith("The Code prohibits debtors from discharging debts.")
    assert len(out) == 3


@pytest.mark.parametrize("decided, bound, cutoff, tier", [
    ("2026-06-30", "2026-03-17", None, "provably_unseen"),
    ("2026-06-30", "2026-09-22", "2026-06", "possibly_seen"),   # cutoff covers all of June
    ("2026-06-30", "2026-09-22", "2026-05", "claimed_unseen"),
    ("2024-06-28", "2025-10-15", "2025-07", "possibly_seen"),
    ("2026-04-17", None, None, "possibly_seen"),
])
def test_exposure_tier(decided, bound, cutoff, tier):
    assert C.exposure_tier(decided, bound, cutoff) == tier


def test_exposure_table_counts():
    cases = [{"case_id": "a", "stratum": "recent", "decision_date": "2026-06-01"},
             {"case_id": "b", "stratum": "famous_pre", "decision_date": "2010-01-21"}]
    models = {"m": {"model": "x", "release_bound": "2026-03-17", "training_cutoff": None}}
    t = C.exposure_table(cases, models)
    assert t["per_case"]["m"] == {"a": "provably_unseen", "b": "possibly_seen"}
    assert t["counts_by_stratum"]["m"]["recent"]["provably_unseen"] == 1


def _split(syllabus_paras, opinion_paras):
    paragraphs, off = [], 0
    for t in syllabus_paras:
        paragraphs.append({"part": "syllabus", "text": t, "page": 1, "page_label": "Syllabus",
                           "section_type": "syllabus", "speaker": "REPORTER"})
    for t in opinion_paras:
        paragraphs.append({"part": "opinion", "text": t, "page": 2,
                           "page_label": "Opinion of the Court", "section_type": "majority",
                           "speaker": "KAGAN", "char_start": off, "char_end": off + len(t),
                           "is_footnote": False})
        off += len(t) + 2
    return {"syllabus": "\n\n".join(syllabus_paras), "opinion_body": "\n\n".join(opinion_paras),
            "front_matter": "", "paragraphs": paragraphs,
            "boundary": {"method": "text_marker", "page": 2, "paragraph_index": 0,
                         "marker": "JUSTICE KAGAN delivered the opinion of the Court"}}


SYL = ["Petitioner sued. " * 20, "Held: The judgment is reversed. Pp. 3-9.",
       "KAGAN, J., delivered the opinion of the Court, in which all other Members joined."]
OP = ["JUSTICE KAGAN delivered the opinion of the Court.", "The question is narrow. " * 10]


def test_boundary_checks_pass_on_clean_split():
    split = _split(SYL, OP)
    chk = C.boundary_checks(split, C.build_segments(split))
    assert chk["pass"], chk["checks"]


@pytest.mark.parametrize("op, failing", [
    (OP + ["Held: The judgment is reversed. Pp. 3-9."], "opinion_has_no_syllabus_pp_refs"),
    (OP + ["KAGAN, J., delivered the opinion of the Court, in which all joined."],
     "opinion_has_no_lineup_paragraph"),
    (OP + ["Cite as: 602 U. S. 1 (2024)"], "opinion_has_no_running_headers"),
])
def test_boundary_checks_catch_syllabus_furniture(op, failing):
    split = _split(SYL, op)
    chk = C.boundary_checks(split, C.build_segments(split))
    assert not chk["checks"][failing]


def test_plurality_syllabus_summary_is_not_flagged_as_marker():
    syl = SYL + ["JUSTICE ALITO delivered the opinion of the Court with respect to Parts I and "
                 "II, concluding that the Cross does not violate the Clause. Pp. 16-24."]
    split = _split(syl, OP)
    assert C.boundary_checks(split, C.build_segments(split))["checks"][
        "syllabus_has_no_opinion_marker"]
