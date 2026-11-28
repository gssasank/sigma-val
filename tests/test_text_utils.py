"""Sentence splitting, PDF extraction and syllabus/opinion splitting."""

from __future__ import annotations

import pymupdf
import pytest

from sigma_val.text_utils import (
    extract_pdf_pages,
    split_legal_sentences,
    split_syllabus_and_opinion,
)

# --- sentence splitting --------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Employees filed a 42 U.S.C. § 1983 claim in federal court.",
        "See Quon v. Arch Wireless Operating Co., 529 F. 3d 892 (CA9 2008).",
        "The Court cited 130 S. Ct. 2619 and 177 L. Ed. 2d 216 in passing.",
        "Justice Anthony M. Kennedy wrote for the majority.",
        "Id. at 725 the plurality said so.",
        "The case is No. 08–1332 on the docket.",
        "It relied on 98 F. Supp. 529 and 103 F. 2d 920 below.",
        "See Dept. of Revenue v. Assn. of Retailers, Inc., 5 F. 4th 1 (Cir. 2021).",
        "Under Art. III, Sec. 2 and § 2.1 of the Act, the claim fails.",
        "KENNEDY, J., delivered the opinion of the Court, in which ROBERTS, C. J., and "
        "THOMAS, ALITO, and SOTOMAYOR, JJ., joined.",
        "The rate was 3.5 percent, e.g., in Pet. App. 12a.",
        "Respondents rely on Resp. Br. 14 and the Corp. filings.",
    ],
)
def test_no_split_inside_citations(text):
    assert split_legal_sentences(text) == [text]


def test_splits_real_boundaries_and_paragraphs():
    text = (
        "The district court entered judgment for the defendants. On appeal, the Ninth Circuit "
        "reversed in part.\n\nQuestion\n1) Does a city employee have a reasonable expectation "
        "of privacy? The Court said “no.” Justice Stevens concurred!"
    )
    assert split_legal_sentences(text) == [
        "The district court entered judgment for the defendants.",
        "On appeal, the Ninth Circuit reversed in part.",
        "Question 1) Does a city employee have a reasonable expectation of privacy?",
        "The Court said “no.”",
        "Justice Stevens concurred!",
    ]


def test_v01_regression_usc_sentence_stays_whole():
    # v0.1 (nltk) split this sentence after "U.S.C." and scored the halves separately.
    text = (
        "Employees of the City of Ontario, California police department filed a 42 U.S.C. "
        "§ 1983 claim in a California federal district court against the police department."
    )
    assert len(split_legal_sentences(text)) == 1


def test_empty_and_whitespace():
    assert split_legal_sentences("") == []
    assert split_legal_sentences(" \n\n \n") == []


# --- PDF extraction (synthetic PDF built in memory, no downloads) -------------------------


def _make_pdf(path, pages):
    doc = pymupdf.open()
    for header_left, header_right, label, body_lines in pages:
        page = doc.new_page(width=612, height=792)
        page.insert_text((156, 122), header_left, fontsize=9)
        page.insert_text((420, 122), header_right, fontsize=9)
        page.insert_text((270, 146), label, fontsize=9)
        y = 170.0
        for indent, text in body_lines:
            page.insert_text((156 + indent, y), text, fontsize=11)
            y += 13.2
    doc.save(path)
    doc.close()


def test_extract_pdf_pages_strips_headers_and_rebuilds_paragraphs(tmp_path):
    pdf = tmp_path / "case.pdf"
    _make_pdf(
        pdf,
        [
            ("2", "KANSAS v. GLOVER", "Syllabus",
             [(11, "The deputy ran the plate and learned the"), (0, "owner's license was revoked."),
              (11, "Held: the stop was reasonable.")]),
            ("Cite as: 589 U. S. ____ (2020)", "3", "Opinion of the Court",
             [(11, "JUSTICE THOMAS delivered the opinion of the Court."),
              (11, "This case presents the question whether an offi­"),
              (0, "cer may stop a vehicle."),
              # Full-width justified lines establish the right margin.
              (11, "The District Court granted the motion to suppress all of the evidence"),
              (0, "seized during the stop, and the Kansas Court of Appeals then reversed it,"),
              (0, "holding that the inference drawn by the deputy was a reasonable one.")]),
        ],
    )
    pages = extract_pdf_pages(pdf)
    assert [p["page"] for p in pages] == [1, 2]
    assert pages[0]["label"] == "Syllabus"
    assert pages[1]["label"] == "Opinion of the Court"
    assert pages[0]["printed_page"] == "2" and pages[1]["printed_page"] == "3"
    assert "KANSAS v. GLOVER" not in pages[0]["text"]
    assert "Cite as" not in pages[1]["text"]
    assert [p["text"] for p in pages[0]["paragraphs"]] == [
        "The deputy ran the plate and learned the owner's license was revoked.",
        "Held: the stop was reasonable.",
    ]
    body = [p["text"] for p in pages[1]["paragraphs"]]
    assert body[0] == "JUSTICE THOMAS delivered the opinion of the Court."
    # The soft hyphen is drawn as "-" by the base-14 font; the line-break hyphen is removed.
    assert body[1] == "This case presents the question whether an officer may stop a vehicle."
    assert body[2].startswith("The District Court granted") and body[2].endswith("one.")
    assert len(body) == 3


# --- syllabus / opinion splitting ---------------------------------------------------------


def _page(n, label, *paras):
    return {"page": n, "label": label, "paragraphs": [{"text": t, "is_footnote": False}
                                                      for t in paras]}


def _slip_opinion():
    return [
        _page(1, "Syllabus",
              "NOTE: Where it is feasible, a syllabus (headnote) will be released.",
              "KANSAS v. GLOVER", "Held: The stop was reasonable.",
              "THOMAS, J., delivered the opinion of the Court, in which ROBERTS, C. J.,",
              "and GINSBURG, BREYER, and ALITO, JJ., joined. SOTOMAYOR, J., filed a "
              "dissenting opinion."),
        _page(2, "Opinion of the Court",
              "NOTICE: This opinion is subject to formal revision before publication.",
              "SUPREME COURT OF THE UNITED STATES", "No. 18–556",
              "JUSTICE THOMAS delivered the opinion of the Court.",
              "We hold that the stop was reasonable."),
        _page(3, "Opinion of the Court", "The judgment is reversed."),
        _page(4, "KAGAN, J., concurring", "SUPREME COURT OF THE UNITED STATES",
              "JUSTICE KAGAN, with whom JUSTICE GINSBURG joins, concurring.",
              "I join the Court's opinion."),
        _page(5, "SOTOMAYOR, J., dissenting",
              "JUSTICE SOTOMAYOR, dissenting.", "I respectfully dissent."),
        _page(6, "SOTOMAYOR, J., dissenting", "The stop was unreasonable."),
    ]


def test_split_boundary_and_parts():
    result = split_syllabus_and_opinion(_slip_opinion())
    assert result["boundary"]["page"] == 2
    assert result["boundary"]["method"] == "text_marker"
    assert result["syllabus"].startswith("KANSAS v. GLOVER")
    assert "and GINSBURG, BREYER, and ALITO, JJ., joined." in result["syllabus"]
    assert "NOTE:" not in result["syllabus"] and "NOTICE:" not in result["front_matter"]
    # The majority's title block and the separate opinion's interior caption are front matter.
    assert result["front_matter"] == ("SUPREME COURT OF THE UNITED STATES\n\nNo. 18–556"
                                      "\n\nSUPREME COURT OF THE UNITED STATES")
    assert result["opinion_body"].startswith("JUSTICE THOMAS delivered the opinion")


def test_split_tags_opinions_and_offsets():
    result = split_syllabus_and_opinion(_slip_opinion())
    runs = [(o["section_type"], o["speaker"], o["start_page"], o["end_page"])
            for o in result["opinions"]]
    assert runs == [
        ("majority", "THOMAS", 2, 3),
        ("concurrence", "KAGAN", 4, 4),
        ("dissent", "SOTOMAYOR", 5, 6),
    ]
    # The separate opinion's caption is dropped from the opinion text; its marker opens it.
    page4 = [p for p in result["paragraphs"] if p["page"] == 4]
    assert page4[0]["part"] == "front_matter"
    assert page4[1]["part"] == "opinion" and page4[1]["section_type"] == "concurrence"
    assert "SUPREME COURT" not in result["opinion_body"]
    for p in result["paragraphs"]:
        body = {"syllabus": result["syllabus"], "front_matter": result["front_matter"],
                "opinion": result["opinion_body"]}[p["part"]]
        assert body[p["char_start"] : p["char_end"]] == p["text"]


def test_plurality_syllabus_marker_is_not_the_boundary():
    pages = [
        _page(1, "Syllabus", "JUSTICE ALITO delivered the opinion of the Court with respect "
              "to Parts I and II, concluding that the Cross is constitutional."),
        _page(2, "Opinion of the Court", "JUSTICE ALITO announced the judgment of the Court "
              "and delivered the opinion of the Court with respect to Parts I and II.",
              "The cross stands."),
    ]
    result = split_syllabus_and_opinion(pages)
    assert result["boundary"]["page"] == 2
    assert result["opinions"][0]["section_type"] == "majority"


def test_prelim_print_header_without_type_uses_marker():
    pages = [
        _page(1, "Syllabus", "Held: the search was reasonable.",
              "Kennedy, J., delivered the opinion of the Court."),
        _page(2, "Syllabus", "Kent L. Richland argued the cause for petitioners."),
        _page(3, "Opinion of the Court", "Justice Kennedy delivered the opinion of the Court.",
              "Reversed.", "Justice Stevens, concurring.", "I agree."),
        _page(4, "Opinion of Stevens, J.", "More concurring text."),
        _page(5, "Opinion of Thomas, J.",
              "Justice Thomas, concurring in part and dissenting in part.", "I dissent in part."),
    ]
    result = split_syllabus_and_opinion(pages)
    assert "argued the cause" in result["front_matter"]
    assert [(o["section_type"], o["speaker"]) for o in result["opinions"]] == [
        ("majority", "KENNEDY"), ("concurrence", "STEVENS"), ("dissent", "THOMAS")
    ]


def test_per_curiam_and_old_style_chief_justice():
    pc = split_syllabus_and_opinion([
        _page(1, "Syllabus", "Held: reversed."),
        _page(2, "Per Curiam", "PER CURIAM.", "The petition is granted."),
    ])
    assert pc["opinions"][0]["section_type"] == "per_curiam"
    brown = split_syllabus_and_opinion([
        _page(1, "Syllabus.", "Segregation is unconstitutional."),
        _page(2, "Opinion of the Court.", "MR. CHIEF JUSTICE WARREN delivered the opinion of "
              "the Court.", "Separate is inherently unequal."),
    ])
    assert brown["opinions"][0]["speaker"] == "WARREN"


def test_split_raises_without_opinion():
    with pytest.raises(ValueError):
        split_syllabus_and_opinion([_page(1, "Syllabus", "Held: nothing.")])
