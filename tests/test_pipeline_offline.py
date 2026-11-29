"""End-to-end E1 + E2 + analysis wiring against fake vendor SDKs (no network, no cost)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import yaml

from sigma_val import pipeline as PL
from sigma_val.analysis import run_analysis
from sigma_val.llm_client import make_client

OPINION = (
    "JUSTICE KAGAN delivered the opinion of the Court.\n\n"
    "The officers drove a Ford Explorer to the scene. The Ford Explorer was parked outside. "
    "The city hired Arch Wireless to supply pagers. The question presented is narrow.\n\n"
    "We hold that the search was reasonable. The judgment is reversed."
)
SYLLABUS = "The city hired a vendor. Held: The search was reasonable. Pp. 3-9."
SUMMARY = (
    "1. Case\nCity v. Quon.\n\n2. Factual Background\nThe city hired Arch Wireless.\n\n"
    "5. Holding and Disposition\nThe Court held the search was reasonable.\n\n"
    "7. Separate Opinions\nNone.\n"
)


def _case(i: int, stratum: str) -> dict:
    return {
        "case_id": f"case-{i}", "stratum": stratum, "case_name": f"City {i} v. Quon",
        "docket": f"0{i}-1", "term": 2020, "decision_date": "2021-06-01",
        "opinion_text": OPINION, "syllabus_text": SYLLABUS,
        "opinion_sha256": PL.sha256_text(OPINION),
        "opinion_segments": [{"segment_id": "s01", "segment_type": "majority",
                              "speaker": "KAGAN", "char_start": 0,
                              "char_end": len(OPINION)}],
    }


def _respond(params: dict) -> str | dict:
    """Deterministic fake model behaviour keyed on the prompt content."""
    text = json.dumps(params, ensure_ascii=False)
    fmt = (params.get("output_config") or {}).get("format") or \
        (params.get("text") or {}).get("format")
    if fmt is None:
        return SUMMARY
    schema = fmt["schema"]
    props = schema["properties"]
    if "claims" in props:
        return {"claims": [
            {"text": "The city hired Arch Wireless.", "attribution_type": "case_fact",
             "source_sentence_id": "S2.01"},
            {"text": "The Court held the search was reasonable.",
             "attribution_type": "majority_holding", "source_sentence_id": "S5.01"},
        ]}
    if "results" in props:
        ids = re.findall(r'\\"claim_id\\": \\"(c\d+)\\"', text)
        syl = "Pp. 3-9" in text
        res = []
        for cid in ids:
            if syl and cid == "c01":
                res.append({"claim_id": cid, "evidence_quotes": [], "verdict":
                            "insufficient_evidence", "attribution_match": None,
                            "error_category": "not_in_evidence", "brief_reason": "silent"})
            else:
                res.append({"claim_id": cid, "evidence_quotes": ["the search was reasonable"],
                            "verdict": "supported", "attribution_match": True,
                            "error_category": None, "brief_reason": "stated"})
        return {"results": res}
    if "candidates" in props:
        return {"ineligible_reason": None, "candidates": [{
            "detail_type": "equipment_or_vehicle", "old_value": "Ford Explorer",
            "new_value": "Fiat Ensign",
            "replacements": [{"old_form": "Ford Explorer", "new_form": "Fiat Ensign"}],
            "residual_check_terms": ["Explorer"],
            "probe_question": "What vehicle did the officers drive to the scene?",
            "found_in": ["s01"], "nondependence_rationale": "incidental", "risks": ""}]}
    if "stated_answers" in props:
        val = "Fiat Ensign" if "Fiat Ensign" in text else "Ford Explorer"
        return {"answer": val, "stated_answers": [{"value": val, "quote": f"drove a {val}"}],
                "single_unambiguous_answer": True, "label_conflicts": []}
    if set(props) == {"answer"}:
        if "No document is provided" in text:
            return {"answer": "Ford Explorer"}
        return {"answer": "Fiat Ensign" if "Fiat Ensign" in text else "the Ford Explorer"}
    if "label" in props:
        return {"label": "x", "reason": "r"}
    raise AssertionError("unexpected request")


class FakeAnthropicSDK:
    def __init__(self, model):
        self.model = model
        self.messages = SimpleNamespace(create=self._create, stream=self._stream)

    def _msg(self, params):
        out = _respond(params)
        body = out if isinstance(out, str) else json.dumps(out)
        usage = {"input_tokens": 100, "output_tokens": 50, "cache_creation_input_tokens": 0,
                 "cache_read_input_tokens": 900}
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=body)],
                               usage=SimpleNamespace(model_dump=lambda: usage),
                               stop_reason="end_turn", stop_details=None, model=self.model)

    def _create(self, **params):
        return self._msg(params)

    def _stream(self, **params):
        msg = self._msg(params)

        class S:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get_final_message(self):
                return msg

        return S()


class FakeOpenAISDK:
    def __init__(self, model):
        self.model = model
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **params):
        out = _respond(params)
        body = out if isinstance(out, str) else json.dumps(out)
        usage = {"input_tokens": 1000, "output_tokens": 50,
                 "input_tokens_details": {"cached_tokens": 900}}
        return SimpleNamespace(output_text=body, output=[], status="completed",
                               model=self.model, incomplete_details=None,
                               usage=SimpleNamespace(model_dump=lambda: usage))


def factory(spec, **kw):
    sdk = (FakeAnthropicSDK if spec["provider"] == "anthropic" else FakeOpenAISDK)(spec["model"])
    return make_client(spec, client=sdk, **kw)


def _setup(tmp_path: Path) -> str:
    cfg = yaml.safe_load(Path("configs/e1_e2.yaml").read_text(encoding="utf-8"))
    cases = [_case(i, s) for i, s in enumerate(["famous_pre", "obscure_pre", "recent"] * 2)]
    proc = tmp_path / "processed"
    proc.mkdir()
    manifest = []
    for c in cases:
        (proc / f"{c['case_id']}.json").write_text(json.dumps(c), encoding="utf-8")
        manifest.append({k: c[k] for k in ("case_id", "stratum", "case_name", "docket", "term",
                                           "decision_date")})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cfg["paths"].update(manifest=str(tmp_path / "manifest.json"), processed_dir=str(proc),
                        llm_cache=str(tmp_path / "cache"), results=str(tmp_path / "results"),
                        pilot_raw=str(tmp_path / "pilot"))
    cfg["workers"] = 2
    cfg["e1"]["test_retest"]["n_summaries"] = 2
    cfg["analysis"]["n_resamples"] = 200
    cfg["retries"]["backoff_s"] = 0.0
    p = tmp_path / "e1_e2.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(p)


def test_full_pipeline_offline(tmp_path):
    cfg_path = _setup(tmp_path)
    cfg = PL.load_config(cfg_path)
    runner = PL.Runner(cfg, client_factory=factory)

    rep = PL.run_e1("full", cfg_path=cfg_path, runner=runner)
    assert rep["call_failures"]["n_failed_after_retries"] == 0
    judgments = PL.read_jsonl(tmp_path / "results/e1/full/judgments.jsonl")
    main = [j for j in judgments if not j["retest"]]
    assert len(main) == 6 * 4 * 2 * 2 and all(j["symmetry_ok"] for j in main)
    assert sum(j["retest"] for j in judgments) == 2 * 2 * 2

    scr = PL.run_e2_screen(cfg_path=cfg_path, runner=runner)
    assert scr["n_items"] == 6, scr
    items = tmp_path / "results/e2/e2_screened.jsonl"
    probes = PL.run_e2_probes(str(items), cfg_path=cfg_path, runner=runner)
    assert probes["n_items"] == 6
    trials = PL.read_jsonl(tmp_path / "results/e2/e2_trials.jsonl")
    labels = {(t["arm"]): t["label"] for t in trials}
    assert labels == {"A": "old", "B": "old", "C": "new"}

    out = run_analysis(cfg_path=cfg_path, force=True)
    assert out["synthetic_selftest"]["pass"]
    g5 = out["g5_integrity"]["checks"]
    assert g5["call_matrix_complete"] and g5["arm_symmetry_100pct"] and g5["claim_ids_intact"]
    assert g5["judgments_present"] and g5["e1_retest_complete"]
    assert out["g5_integrity"]["expected"]["cases_in_manifest"] == 6  # from the manifest
    assert "retry_balance" in out["g5_integrity"]
    # c01 is insufficient under SYL and supported under FULL; c02 supported in both: 50 pp.
    assert abs(out["e1"]["primary"]["theta1"]["estimate"] - 50.0) < 1e-9
    assert abs(out["e1"]["primary"]["delta_insufficient"]["estimate"] - 50.0) < 1e-9
    assert out["e2"]["theta2"]["estimate"] == 0.0
    assert (tmp_path / "results/analysis/tables.md").exists()
    assert out["human_audit"]["n_sampled"] == 48  # whole frame (6x4x2) is under 120

    # G7: label the blind workbooks (all supported) and score them.
    import csv

    from sigma_val.analysis import score_human_audit

    audit = tmp_path / "results/human_audit"
    for name in ("pass1_syllabus.csv", "pass2_full_opinion.csv"):
        rows = list(csv.reader((audit / name).open(encoding="utf-8")))
        for r in rows[1:]:
            r[5] = "supported"
        with (audit / name).open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    g7 = score_human_audit(audit, judgments, PL.read_jsonl(tmp_path / "results/e1/full/"
                                                           "claims.jsonl"), cfg["analysis"])
    assert g7["n_labelled"] == 48
    assert g7["human_theta1_pp"]["estimate"] == 0.0
    j0, j1 = cfg["e1"]["judges"]
    assert g7["judge_accuracy"][f"{j0}:FULL"]["estimate"] == 1.0
    assert g7["judge_accuracy"][f"{j0}:SYL"]["estimate"] == 0.5
    assert g7["among_human_full_supported"][j1]["contradiction_rate_SYL"]["estimate"] == 0


def test_pilot_reports_only_masked_health(tmp_path):
    cfg_path = _setup(tmp_path)
    cfg = PL.load_config(cfg_path)
    runner = PL.Runner(cfg, client_factory=factory)
    cases = PL.load_cases(cfg)
    ids = PL.pilot_case_ids(cases, {"seed": 1, "n_by_stratum": {"famous_pre": 1,
                                                                 "obscure_pre": 1,
                                                                 "recent": 1}})
    assert len(ids) == 3
    rep = PL.run_e1("full", cfg_path=cfg_path, runner=runner)
    summaries = PL.read_jsonl(Path(rep["out_dir"]) / "summaries.jsonl")
    extractions = PL.read_jsonl(Path(rep["out_dir"]) / "claims.jsonl")
    judgments = PL.read_jsonl(Path(rep["out_dir"]) / "judgments.jsonl")
    crit = yaml.safe_load(Path("configs/pilot.yaml").read_text(encoding="utf-8"))["g3_criteria"]
    health = PL.pilot_health(summaries, extractions, judgments, crit)
    flat = json.dumps(health)
    assert "support" not in flat.replace("arm-level support rates", "")
    assert health["metrics"]["parse_success"] == 1.0
    assert health["metrics"]["symmetry_pass_rate"] == 1.0


def test_sliding_windows_overlap_and_offsets():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    wins = PL.sliding_windows(text, lambda s: len(s.split()), max_tokens=60, stride=30)
    assert len(wins) > 3
    for w in wins:
        assert text[w["char_start"]:w["char_end"]] == w["text"] and w["n_tokens"] <= 60
    assert wins[1]["char_start"] < wins[0]["char_end"]  # overlapping


def test_screen_candidate_rejects_collisions_and_probe_leaks():
    case = _case(0, "recent")
    good = {"detail_type": "equipment_or_vehicle", "old_value": "Ford Explorer",
            "new_value": "Fiat Ensign",
            "replacements": [{"old_form": "Ford Explorer", "new_form": "Fiat Ensign"}],
            "residual_check_terms": ["Explorer"], "probe_question": "What vehicle?",
            "found_in": ["s01"], "nondependence_rationale": "", "risks": ""}
    ok = PL.screen_candidate(case, good)
    assert ok["pass"] and ok["n_replacements"] == 2
    leak = {**good, "probe_question": "Was it the Ford Explorer?"}
    assert not PL.screen_candidate(case, leak)["checks"]["probe_has_no_alias"]
    coll = {**good, "new_value": "Ford Explorer XL",
            "replacements": [{"old_form": "Ford Explorer", "new_form": "Ford Explorer XL"}]}
    assert not PL.screen_candidate(case, coll)["pass"]
    item = {"original_sha256": case["opinion_sha256"], "edits": ok["edits"],
            "patched_sha256": ok["patched_sha256"]}
    assert "Fiat Ensign" in PL.patched_text_for(case, item)


# --- Gate G0 prompt-cache criterion ---------------------------------------------------------

# Usage blocks as returned by the Responses API and the Messages API on the G0 smoke calls.
_SOL_FIRST = {"input_tokens": 3937, "output_tokens": 63, "input_tokens_details": {
    "cached_tokens": 0, "cache_write_tokens": 3921,
    "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3921}}}
_SOL_REPEAT = {"input_tokens": 3940, "output_tokens": 60, "input_tokens_details": {
    "cached_tokens": 0, "cache_write_tokens": 3924,
    "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 3924}}}
_ANTHROPIC_FIRST = {"input_tokens": 23, "cache_creation_input_tokens": 6914,
                    "cache_read_input_tokens": 0}


def test_cache_write_input_tokens_both_providers():
    from sigma_val.llm_client import cache_write_input_tokens, cached_input_tokens

    assert cache_write_input_tokens({"usage": _SOL_FIRST}) == 3921
    assert cached_input_tokens({"usage": _SOL_REPEAT}) == 0
    assert cache_write_input_tokens({"usage": _ANTHROPIC_FIRST}) == 6914
    assert cache_write_input_tokens({"usage": {}}) == 0


def test_g0_generator_only_openai_accepts_cache_write():
    from sigma_val.llm_client import cache_write_input_tokens, cached_input_tokens

    sol = {"provider": "openai", "roles": ["generator"]}
    verdict = PL.g0_cache_verdict(sol, cached_input_tokens({"usage": _SOL_REPEAT}),
                                  cache_write_input_tokens({"usage": _SOL_FIRST}),
                                  cache_write_input_tokens({"usage": _SOL_REPEAT}))
    assert verdict == {"cache_rule": "read_or_write", "cache_read_on_repeat": 0,
                       "cache_write_on_first": 3921, "cache_write_on_repeat": 3924,
                       "cache_ok": True}
    assert PL.g0_cache_verdict(sol, 0, 0, 0)["cache_ok"] is False
    assert PL.g0_cache_verdict(sol, 3712, 0)["cache_ok"] is True


def test_g0_judges_and_anthropic_models_require_cache_read():
    judge = {"provider": "openai", "roles": ["judge", "e2_blind_reader"]}
    claude_gen = {"provider": "anthropic", "roles": ["generator"]}
    for model in (judge, claude_gen):
        verdict = PL.g0_cache_verdict(model, 0, 6914, 6914)
        assert verdict["cache_rule"] == "read_required" and verdict["cache_ok"] is False
        assert PL.g0_cache_verdict(model, 2816, 0)["cache_ok"] is True
