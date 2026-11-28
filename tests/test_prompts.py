"""Prompt templates, schemas and deterministic validators (PREREGISTRATION §2)."""

from __future__ import annotations

import pytest

from sigma_val import prompts as P
from sigma_val.llm_client import AnthropicClient, OpenAIClient, validate_json_schema

EVIDENCE = (
    "JUSTICE KENNEDY delivered the opinion of the Court.\n\n"
    "The city’s review of the officer’s text messages was reasonable.\n\n"
    "The pagers were supplied by Arch Wire- \nless under a contract."
)
CLAIMS = [
    {"claim_id": "c01", "text": "The Court held the review was reasonable.",
     "attribution_type": "majority_holding"},
    {"claim_id": "c02", "text": "The officer was a sergeant.", "attribution_type": "case_fact"},
]


def _rec(cid, verdict, quotes, am=None, cat=None):
    return {"claim_id": cid, "evidence_quotes": quotes, "verdict": verdict,
            "attribution_match": am, "error_category": cat, "brief_reason": "r"}


def test_strict_schemas_are_strict():
    def walk(s):
        if s.get("type") == "object" or s.get("type") == ["object"]:
            assert s["additionalProperties"] is False
            assert sorted(s["required"]) == sorted(s["properties"])
            for v in s["properties"].values():
                walk(v)
        if "items" in s:
            walk(s["items"])
        for k in ("minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum"):
            assert k not in s

    for schema in (P.EXTRACT_SCHEMA, P.JUDGE_SCHEMA, P.DISCOVERY_SCHEMA, P.READER_SCHEMA,
                   P.PROBE_SCHEMA, P.CLASSIFIER_SCHEMA):
        walk(schema)


def test_judge_hides_attribution_type_and_uses_neutral_label():
    req = P.judge_request("City of Ontario v. Quon", EVIDENCE, CLAIMS)
    assert "attribution_type" not in req["instructions"]
    assert "majority_holding" not in req["instructions"]
    assert "attribution_type" not in P.JUDGE_SYSTEM
    assert "Evidence document:" in req["source"]
    for word in ("Syllabus", "syllabus", "Reporter", "Full text"):
        assert word not in req["source"].replace(EVIDENCE, "")
        assert word not in P.JUDGE_SYSTEM


@pytest.mark.parametrize("client", [
    AnthropicClient("claude-sonnet-5-5", client=object(), effort="high", max_tokens=32000),
    OpenAIClient("gpt-5.5-2026-04-23", client=object(), max_output_tokens=32000),
])
def test_e1_arm_symmetry_holds_for_both_providers(client):
    reqs = []
    for ev in ("Syllabus text. Held: reversed.", EVIDENCE):
        r = P.judge_request("Quon", ev, CLAIMS)
        reqs.append(client.build_params(system=r["system"], source=r["source"],
                                        instructions=r["instructions"],
                                        output_schema=P.JUDGE_SCHEMA))
    P.assert_e1_arm_symmetry(*reqs)


def test_e1_arm_symmetry_detects_any_other_difference():
    a = P.judge_request("Quon", "A", CLAIMS)
    b = P.judge_request("Quon", "B", CLAIMS[:1])
    with pytest.raises(AssertionError):
        P.assert_e1_arm_symmetry(a, b)
    c = P.judge_request("Quon", "B", CLAIMS)
    c["system"] = c["system"] + " "
    with pytest.raises(AssertionError):
        P.assert_e1_arm_symmetry(a, c)


def test_quote_normalisation_and_validation():
    norm = P.normalize_quote_text(EVIDENCE)
    assert P.quote_in_evidence("the city's review of the officer's TEXT messages", norm)
    assert P.quote_in_evidence("supplied by Arch Wireless", norm)  # line-break hyphenation
    assert not P.quote_in_evidence("The city's review ... was reasonable", norm)
    assert not P.quote_in_evidence("   ", norm)


def test_judge_record_checks_validation_and_logic():
    norm = P.normalize_quote_text(EVIDENCE)
    ok = P.check_judge_record(_rec("c01", "supported", ["was reasonable"], True), norm)
    assert ok == {"errors": [], "logic_violations": []}
    three = P.check_judge_record(_rec("c01", "supported", ["a", "b", "c"], True), norm)
    assert three["errors"]
    none = P.check_judge_record(_rec("c01", "contradicted", [], False, "misattribution"), norm)
    assert none["errors"]
    ins = P.check_judge_record(_rec("c02", "insufficient_evidence", ["x"], None,
                                    "not_in_evidence"), norm)
    assert ins["errors"] == [] and "insufficient_with_quotes" in ins["logic_violations"]
    long_ev = " ".join(f"word{i}" for i in range(65))
    long_chk = P.check_judge_record(_rec("c03", "supported", [long_ev], True),
                                    P.normalize_quote_text(long_ev))
    assert any("60 words" in e for e in long_chk["errors"])
    logic = P.check_judge_record(_rec("c01", "supported", ["was reasonable"], False), norm)
    assert logic["errors"] == [] and "supported_with_attribution_mismatch" in \
        logic["logic_violations"]
    mis = P.check_judge_record(_rec("c01", "contradicted", ["was reasonable"], True,
                                    "misattribution"), norm)
    assert "misattribution_without_attribution_mismatch" in mis["logic_violations"]


def test_finalize_never_converts_failures_to_insufficient():
    parsed = {"results": [
        _rec("c01", "supported", ["not in the text at all"], True),
        _rec("c02", "insufficient_evidence", [], None, "not_in_evidence"),
    ]}
    recs = P.finalize_judgments(parsed, ["c01", "c02"], EVIDENCE, "validation_error")
    assert recs[0]["record_status"] == "validation_failed"
    assert recs[0]["final_verdict"] is None and recs[0]["raw_verdict"] == "supported"
    assert recs[1]["final_verdict"] == "insufficient_evidence"
    missing = P.finalize_judgments(None, ["c01"], EVIDENCE, "api_error")
    assert missing[0]["record_status"] == "missing" and missing[0]["final_verdict"] is None


def test_judge_validator_claim_set_and_quotes():
    v = P.judge_validator(["c01", "c02"], EVIDENCE)
    good = {"results": [_rec("c01", "supported", ["was reasonable"], True),
                        _rec("c02", "insufficient_evidence", [], None, "not_in_evidence")]}
    assert v(good) == []
    assert v({"results": good["results"][:1]})
    bad = {"results": [_rec("c01", "supported", ["invented"], True), good["results"][1]]}
    assert v(bad)
    assert validate_json_schema(good, P.JUDGE_SCHEMA) == []


def test_canonicalize_summary_headings_and_sentence_ids():
    summary = (
        "**1. Case:**\nCity of Ontario v. Quon.\n\n## FACTUAL BACKGROUND\n"
        "The city issued pagers. Quon exceeded the limit.\n\n"
        "3) Procedural history\nThe District Court held a trial.\n\n"
        "Separate Opinions:\nNone.\n"
    )
    c = P.canonicalize_summary(summary)
    ids = [s["sentence_id"] for s in c["sentences"]]
    assert ids == ["S1.01", "S2.01", "S2.02", "S3.01", "S7.01"]
    assert c["missing_headings"] == ["Question Presented", "Holding and Disposition",
                                     "Reasoning of the Court"]
    assert "[S2.02] Quon exceeded the limit." in c["rendered"]
    assert not c["has_unmapped_text"]
    claims = P.postprocess_claims({"claims": [
        {"text": "The city issued pagers.", "attribution_type": "case_fact",
         "source_sentence_id": "[S2.01]"},
        {"text": "No separate opinions.", "attribution_type": "other",
         "source_sentence_id": "S9.99"}]}, c)
    assert claims[0]["claim_id"] == "c01" and claims[0]["source_section"] == \
        "Factual Background"
    assert claims[1]["mapping_status"] == "unmapped"


def test_canonical_heading_variants():
    assert P.canonical_heading("### 5. Holding and Disposition") == "Holding and Disposition"
    assert P.canonical_heading("reasoning of the court:") == "Reasoning of the Court"
    assert P.canonical_heading("The Court held that the search was reasonable.") is None


def test_probe_arms_b_c_identical_except_document():
    meta = {"case_name": "Quon", "docket": "08-1332", "decision_year": 2010,
            "probe_question": "Which company supplied the pagers?"}
    b = P.probe_request("B", document_text="ORIGINAL", **meta)
    c = P.probe_request("C", document_text="PATCHED", **meta)
    a = P.probe_request("A", **meta)
    assert b["instructions"] == c["instructions"] and b["system"] == c["system"]
    assert b["source"] != c["source"] and a["source"] is None
    assert "08-1332" in a["instructions"] and "08-1332" in b["instructions"]
    s = P.summary_request("ORIGINAL")
    assert s["system"] == b["system"] and s["source"] == b["source"]  # shared cached prefix


@pytest.mark.parametrize("answer, expected", [
    (None, "omitted"), ("", "omitted"), ("Unknown", "omitted"),
    ("Arch Wireless", "old"), ("the Arch Wireless", "old"), ("Bellmont Paging.", "new"),
    ("not Arch Wireless but Bellmont Paging", None), ("unknown, possibly Arch Wireless", None),
    ("Arch Wireless or Bellmont Paging", None), ("A paging company called Arch Wireless", None),
])
def test_deterministic_classifier_routes_ambiguity_to_llm(answer, expected):
    got = P.classify_answer_deterministic(answer, ["Arch Wireless", "Arch"],
                                          ["Bellmont Paging", "Bellmont"])
    assert got == expected


def test_classifier_label_mapping():
    assert P.map_classifier_label("x", old_is_x=True) == "old"
    assert P.map_classifier_label("x", old_is_x=False) == "new"
    assert P.map_classifier_label("y", old_is_x=False) == "old"
    assert P.map_classifier_label("both", old_is_x=True) == "both"


def test_alias_mentions_whole_token():
    assert P.alias_mentions("Arch Wireless’s pagers; ARCH WIRELESS again", ["Arch Wireless"]) == 2
    assert P.alias_mentions("Archway Wireless", ["Arch Wireless"]) == 0


def test_prompt_manifest_is_stable_and_complete():
    m1, m2 = P.prompt_manifest(), P.prompt_manifest()
    assert m1 == m2 and m1["_version"] == P.PROMPT_VERSION
    assert len(m1["_all"]) == 64 and "JUDGE_SCHEMA" in m1
    assert P.prompt_hash("JUDGE_SYSTEM") != P.prompt_hash("GEN_SYSTEM")


def test_discovery_validator_and_segmented_render():
    segs = [{"segment_id": "s01", "segment_type": "majority", "speaker": "KENNEDY",
             "char_start": 0, "char_end": 5},
            {"segment_id": "s02", "segment_type": "dissent", "speaker": "THOMAS",
             "char_start": 7, "char_end": 12}]
    text = P.render_segmented_opinion("Alpha\n\nOmega", segs)
    assert '<segment id="s02" type="dissent" author="THOMAS">' in text
    v = P.discovery_validator(["s01", "s02"])
    cand = {"detail_type": "vendor_or_business", "old_value": "A", "new_value": "B",
            "replacements": [{"old_form": "A", "new_form": "B"}], "residual_check_terms": [],
            "probe_question": "q", "found_in": ["s03"], "nondependence_rationale": "",
            "risks": ""}
    assert v({"candidates": [cand], "ineligible_reason": None})
    assert v({"candidates": [], "ineligible_reason": None})
    assert v({"candidates": [], "ineligible_reason": "none qualify"}) == []
