"""Regression tests for the Gate G1 corpus audit fixes.

B1 syllabus tail on an "Opinion of the Court" page, B2 counsel/amici footnotes, B3 words split
by a lost line-break hyphen, M1 footnotes continued across a page break, M2 line-break hyphens
before a capital, M3 interior case captions, and JSON ``null`` for missing model bounds.
"""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter

import pytest

from sigma_val import corpus as C
from sigma_val.text_utils import (
    _join_lines,
    _Line,
    _merge_page_continuations,
    _word_vocabulary,
    is_lost_hyphen_split,
    split_syllabus_and_opinion,
)

SOFT = "­"


def _para(text, *, footnote=False, size=10.95):
    return {"text": text, "is_footnote": footnote, "font_size": size}


def _pg(n, label, *paras):
    return {"page": n, "label": label,
            "paragraphs": [p if isinstance(p, dict) else _para(p) for p in paras]}


def _lines(*texts):
    return [_Line(72.0, 100.0 + 14 * i, 500.0, 110.0 + 14 * i, 11.0, t)
            for i, t in enumerate(texts)]


# --- B1: syllabus tail printed on the page headed "Opinion of the Court" ----------------


def _us_reports_case():
    small = dict(size=8.96)
    return [
        _pg(1, "Syllabus",
            _para("HARDT v. RELIANCE STANDARD LIFE INSURANCE CO.", **small),
            _para("Held: A fee claimant need not be a prevailing party. Pp. 251-252.", **small),
            _para("2. A court may award fees. The District Court found that Reliance failed "
                  "to comply with ERISA. She also", **small)),
        _pg(2, "Opinion of the Court",
            # Reduced type on a page whose body is the opinion: flagged as footnotes.
            _para("obtained the remand order, after which Reliance awarded the benefits she "
                  "sought. Pp. 252-256.", footnote=True, **small),
            _para("336 Fed. Appx. 332, reversed and remanded.", footnote=True, **small),
            _para("Thomas, J., delivered the opinion of the Court, in which Roberts, C. J., "
                  "and Scalia, Kennedy, Ginsburg, Breyer, Alito, and Sotomayor, JJ., joined.",
                  footnote=True, **small),
            "John R. Ates argued the cause for petitioner.",
            "Nicholas Quinn Rosenkranz argued the cause for respondent.*",
            "Justice Thomas delivered the opinion of the Court.",
            "In most lawsuits seeking relief under ERISA, each party pays its own fees.",
            _para("*Briefs of amici curiae urging reversal were filed for AARP et al. by Mary "
                  "Ellen Signorille; and for United Policyholders by Mark D. DeBofsky.",
                  footnote=True, **small),
            _para("Mark E. Schmidtke and John R. Kouris filed a brief for DRI as amicus curiae "
                  "urging affirmance.", footnote=True, **small)),
        _pg(3, "Opinion of the Court",
            "The Court of Appeals erred.",
            _para("1 Section 1132(g)(1) provides for fees.", footnote=True, **small)),
    ]


def test_b1_syllabus_tail_on_opinion_page_stays_in_syllabus():
    result = split_syllabus_and_opinion(_us_reports_case())
    syl = result["syllabus"]
    # The page break inside the sentence is rejoined and the tail keeps disposition + line-up.
    assert "She also obtained the remand order" in syl
    assert "336 Fed. Appx. 332, reversed and remanded." in syl
    assert syl.endswith("Sotomayor, JJ., joined.")
    assert C.syllabus_tail_ok(syl) == (True, "")
    assert "argued the cause" in result["front_matter"]
    assert result["opinion_body"].startswith("Justice Thomas delivered the opinion")
    tail = [p for p in result["paragraphs"] if p["part"] == "syllabus"][-1]
    assert tail["is_footnote"] is False


@pytest.mark.parametrize("syllabus, problem", [
    ("Held: reversed.\n\nThe District Court found that Reliance failed. She also",
     "no line-up paragraph"),
    ("Held: reversed.\n\nTHOMAS, J., delivered the opinion of the Court, in which all other "
     "Members joined, except", "ends mid-sentence"),
    ("Held: the claim fails.\n\nTHOMAS, J., delivered the opinion for a unanimous Court.",
     "no disposition before the line-up"),
])
def test_b1_syllabus_tail_check_rejects_truncated_syllabi(syllabus, problem):
    assert C.syllabus_tail_ok(syllabus) == (False, problem)


# --- B2: counsel/amici footnote anchored to the counsel listing --------------------------


def test_b2_counsel_footnotes_leave_the_opinion_but_real_footnotes_stay():
    result = split_syllabus_and_opinion(_us_reports_case())
    op, front = result["opinion_body"], result["front_matter"]
    assert "Briefs of amici curiae" not in op and "filed a brief for DRI" not in op
    assert "Briefs of amici curiae" in front and "filed a brief for DRI" in front
    assert "1 Section 1132(g)(1) provides for fees." in op


def test_b2_starred_opinion_footnote_is_not_a_counsel_footnote():
    pages = [
        _pg(1, "Syllabus", "Held: affirmed.",
            "Roberts, C. J., delivered the opinion for a unanimous Court."),
        _pg(2, "Opinion of the Court", "Chief Justice Roberts delivered the opinion of the "
            "Court.", "Fees may be awarded.",
            _para("*In Fogerty v. Fantasy, Inc., 510 U. S. 517 (1994), we did not identify a "
                  "standard.", footnote=True, size=8.96)),
    ]
    result = split_syllabus_and_opinion(pages)
    assert "*In Fogerty v. Fantasy" in result["opinion_body"]


def test_b2_boundary_check_flags_counsel_footnotes():
    split = _split_record(
        ["Held: reversed.", "KAGAN, J., delivered the opinion of the Court."],
        ["JUSTICE KAGAN delivered the opinion of the Court.", "The rule is narrow.",
         "*Briefs of amici curiae urging reversal were filed for AARP et al. by Jane Doe."])
    chk = C.boundary_checks(split, C.build_segments(split))
    assert not chk["checks"]["no_counsel_footnotes_in_opinion"]


# --- B3: words split by a line-break hyphen missing from the PDF text layer ---------------


def _doc_vocab():
    body = _lines(
        "The decision in McConnell v. FEC upheld the statute and the Government",
        "argued that the Government may regulate it, as McConnell held, and the",
        "law is unconstitutional on its face because unconstitutional laws fall",
        "a long line of cases holds that we turn over the record each time.",
    )
    return _word_vocabulary([body])


@pytest.mark.parametrize("first, second, expected", [
    ("we discussed McCon", "nell in detail", "we discussed McConnell in detail"),
    ("the Govern", "ment argues", "the Government argues"),
    ("is uncon", "stitutional here", "is unconstitutional here"),
    # Two real words stay apart even when their solid form exists ("a long" / "along").
    ("over a", "long period", "over a long period"),
    ("we turn", "over now", "we turn over now"),
])
def test_b3_lost_hyphen_rejoined_only_for_non_word_fragments(first, second, expected):
    vocab = _doc_vocab()
    vocab.whole.update({"along": 1, "turnover": 1})
    assert _join_lines(_lines(first, second), vocab) == expected


def test_b3_is_lost_hyphen_split_rules():
    whole = Counter({"government": 3, "govern": 1, "mcconnell": 2, "along": 1, "long": 0})
    assert is_lost_hyphen_split("Govern", "ment", whole)
    assert is_lost_hyphen_split("McCon", "nell", whole)
    assert not is_lost_hyphen_split("a", "long", whole)       # both are words
    assert not is_lost_hyphen_split("con", "trary", whole)    # solid form unknown
    assert is_lost_hyphen_split("con", "trary", Counter(), known={"contrary"})


def test_b3_page_break_rejoins_split_word():
    flat = [
        {"page": 1, "text": "The Govern", "is_footnote": False, "font_size": 11.0},
        {"page": 2, "text": "ment argues that the Government may act.", "is_footnote": False,
         "font_size": 11.0},
    ]
    out = _merge_page_continuations(flat, Counter({"government": 4}))
    assert [p["text"] for p in out] == ["The Government argues that the Government may act."]


def test_b3_midword_space_split_check():
    text = ("The Government argued that the Government acted. The Govern ment is bound. "
            "We turn over the record; turnover is rare. McCon nell controls; McConnell "
            "and McConnell agree.")
    splits_s, splits_f = C.midword_space_splits("", text)
    assert splits_s == [] and sorted(splits_f) == ["govern ment", "mccon nell"]
    clean = "The Government argued. A totality of circumstances; totalityof once."
    assert C.midword_space_splits(clean) == [[]]


# --- M1: footnote continued across a page break onto the next opinion's first page --------


def test_m1_footnote_continuation_stays_with_its_opinion():
    small = dict(footnote=True, size=8.96)
    pages = [
        _pg(1, "Syllabus", "Held: reversed.",
            "Kennedy, J., delivered the opinion of the Court."),
        _pg(2, "Opinion of the Court", "Justice Kennedy delivered the opinion of the Court.",
            "The search was reasonable."),
        _pg(3, "Opinion of Stevens, J.", "Justice Stevens, concurring.",
            "I join the Court's opinion.",
            _para("1 Justice Scalia would apply the warrant requirement to workplace "
                  "searches, id., at", **small)),
        _pg(4, "Opinion of Scalia, J.",
            "Justice Scalia, concurring in part and concurring in the judgment.",
            "I concur in the judgment.",
            _para("732 (dissenting opinion), whereas a majority would not. See ante, at 754.",
                  **small),
            _para("1 The plurality's test is standardless.", **small)),
    ]
    result = split_syllabus_and_opinion(pages)
    paras = {p["text"][:20]: p for p in result["paragraphs"]}
    stevens_note = paras["1 Justice Scalia wou"]
    assert stevens_note["speaker"] == "STEVENS"
    assert stevens_note["text"].endswith("id., at 732 (dissenting opinion), whereas a majority "
                                         "would not. See ante, at 754.")
    assert not any(p["text"].startswith("732 (") for p in result["paragraphs"])
    # Scalia's own footnote 1 restarts the numbering: it opens a new footnote.
    assert paras["1 The plurality's te"]["speaker"] == "SCALIA"


def test_m1_new_numbered_or_superscript_footnote_is_not_merged():
    flat = [
        {"page": 1, "text": "Body.", "is_footnote": False, "font_size": 11.0},
        {"page": 1, "text": "4 The statute was amended in", "is_footnote": True,
         "font_size": 9.0},
        {"page": 2, "text": "More body.", "is_footnote": False, "font_size": 11.0},
        {"page": 2, "text": "5The current minimum wage is $7.25.", "is_footnote": True,
         "font_size": 9.0},
    ]
    out = _merge_page_continuations(flat)
    assert len(out) == 4


def test_m1_footnote_rule_glyph_is_dropped():
    pages = [
        _pg(1, "Syllabus", "Held: affirmed.", "KAGAN, J., delivered the opinion of the Court."),
        _pg(2, "Opinion of the Court", "JUSTICE KAGAN delivered the opinion of the Court.",
            "The rule holds.", _para("——————", footnote=True, size=9.0),
            _para("1 See the statute, which provides that", footnote=True, size=9.0)),
        _pg(3, "Opinion of the Court", "We affirm.",
            _para("—————— the rule applies.", footnote=True, size=9.0)),
    ]
    op = split_syllabus_and_opinion(pages)["opinion_body"]
    assert "—" not in op
    assert "1 See the statute, which provides that the rule applies." in op


# --- M2: line-break hyphen before a capital ------------------------------------------------


@pytest.mark.parametrize("first, second, extra_vocab, expected", [
    ("JUSTICE THOM-", "AS, concurring.", {"thomas"}, "JUSTICE THOMAS, concurring."),
    ("JUSTICE SO-", "TOMAYOR, dissenting.", {"sotomayor"}, "JUSTICE SOTOMAYOR, dissenting."),
    ("JUSTICE KA-", "VANAUGH filed", {"kavanaugh"}, "JUSTICE KAVANAUGH filed"),
    ("the Anti-", "Injunction Act bars", {"anti-injunction"}, "the Anti-Injunction Act bars"),
    ("the Rooker-", "Feldman doctrine", set(), "the Rooker-Feldman doctrine"),
    ("JUSTICE SO" + SOFT, "TOMAYOR, dissenting.", {"sotomayor"},
     "JUSTICE SOTOMAYOR, dissenting."),
    ("See Merriam" + SOFT, "Webster's dictionary", set(), "See Merriam-Webster's dictionary"),
    ("https://perma.cc/Z3YB" + SOFT, "M88H).", set(), "https://perma.cc/Z3YB-M88H)."),
])
def test_m2_hyphen_before_capital(first, second, extra_vocab, expected):
    vocab = _word_vocabulary([_lines("placeholder words here")])
    vocab.update(extra_vocab)
    assert _join_lines(_lines(first, second), vocab) == expected


def test_m2_hyphen_across_page_break_before_capital():
    flat = [
        {"page": 1, "text": "which Rooker" + SOFT, "is_footnote": False, "font_size": 11.0},
        {"page": 2, "text": "Feldman would not bar.", "is_footnote": False, "font_size": 11.0},
    ]
    # _join_lines turns a paragraph-final soft hyphen into a visible hyphen.
    flat[0]["text"] = _join_lines(_lines(flat[0]["text"]), set())
    assert flat[0]["text"] == "which Rooker-"
    out = _merge_page_continuations(flat, Counter())
    assert [p["text"] for p in out] == ["which Rooker-Feldman would not bar."]


# --- M3: interior case captions before separate opinions ----------------------------------


def test_m3_interior_caption_with_continuation_lines_is_dropped():
    pages = [
        _pg(1, "Syllabus", "Held: reversed.",
            "KENNEDY, J., delivered the opinion of the Court."),
        _pg(2, "Opinion of the Court", "SUPREME COURT OF THE UNITED STATES",
            "_________________", "No. 08–205", "_________________",
            "CITIZENS UNITED, APPELLANT v. FEDERAL", "ELECTION COMMISSION",
            "JUSTICE KENNEDY delivered the opinion of the Court.", "The ban is invalid."),
        _pg(3, "Opinion of STEVENS, J.", "SUPREME COURT OF THE UNITED STATES",
            _para("_________________", footnote=True, size=8.0), "No. 08–205",
            _para("_________________", footnote=True, size=8.0),
            "CITIZENS UNITED, APPELLANT v. FEDERAL", "ELECTION COMMISSION",
            "ON APPEAL FROM THE UNITED STATES DISTRICT COURT FOR",
            "THE DISTRICT OF COLUMBIA", "[January 21, 2010]",
            "JUSTICE STEVENS, with whom JUSTICE GINSBURG joins, concurring in part and "
            "dissenting in part.", "The Court's ruling threatens to undermine elected "
            "institutions."),
    ]
    result = split_syllabus_and_opinion(pages)
    op = result["opinion_body"]
    for piece in ("SUPREME COURT", "ELECTION COMMISSION", "No. 08–205", "_____",
                  "[January 21, 2010]", "ON APPEAL FROM"):
        assert piece not in op
    assert op.count("\n\n") == 3  # two majority and two dissent paragraphs
    assert [(o["section_type"], o["speaker"]) for o in result["opinions"]] == [
        ("majority", "KENNEDY"), ("dissent", "STEVENS")]
    assert "ELECTION COMMISSION" in result["front_matter"]


def test_m3_boundary_check_flags_interior_caption():
    split = _split_record(
        ["Held: reversed.", "KAGAN, J., delivered the opinion of the Court."],
        ["JUSTICE KAGAN delivered the opinion of the Court.", "The rule is narrow.",
         "SUPREME COURT OF THE UNITED STATES", "[June 18, 2018]"])
    assert not C.boundary_checks(split, C.build_segments(split))["checks"][
        "opinion_has_no_case_captions"]


# --- B4: missing model bounds serialise as JSON null ---------------------------------------


def test_b4_missing_bounds_serialise_as_null():
    cases = [{"case_id": "a", "stratum": "recent", "decision_date": "2026-06-01"}]
    models = {
        "known": {"model": "x", "release_bound": dt.date(2026, 3, 17),
                  "training_cutoff": "2025-07", "knowledge_cutoff": None},
        "unknown": {"model": "y", "release_bound": None, "training_cutoff": None},
        "string_none": {"model": "z", "release_bound": "None", "training_cutoff": ""},
    }
    bounds = C.exposure_table(cases, models)["model_bounds"]
    assert bounds["known"] == {"model": "x", "release_bound": "2026-03-17",
                               "training_cutoff": "2025-07", "knowledge_cutoff": None}
    for key in ("unknown", "string_none"):
        assert bounds[key]["release_bound"] is None
        assert bounds[key]["training_cutoff"] is None
    dumped = json.dumps(bounds)
    assert '"None"' not in dumped and '"release_bound": null' in dumped


# --- helpers -------------------------------------------------------------------------------


def _split_record(syllabus_paras, opinion_paras):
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
