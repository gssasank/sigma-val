"""Analysis estimators on synthetic data with known answers."""

from __future__ import annotations

import pytest

from sigma_val import analysis as A

ACFG = {"n_resamples": 1000, "bootstrap_seed": 20261128, "synthetic_planted_theta_pp": 12.0}


def _p(case, stratum, gen, judge, cid, syl, full, **kw):
    return {"case_id": case, "stratum": stratum, "generator": gen, "judge": judge,
            "claim_id": cid, "SYL": syl, "FULL": full, **kw}


def test_selftest_recovers_planted_effect_and_null():
    st = A.synthetic_selftest(ACFG)
    assert st["pass"], st
    assert abs(st["estimate"] - 12.0) < 3.0


def test_theta1_decomposition_is_exact_on_identical_observations():
    paired = A.synthetic_paired(10.0, seed=3, n_per_stratum=6, n_claims=10)
    t = A.theta1_block(paired, ACFG)
    assert abs(t["decomposition_residual_pp"]) < 1e-9
    assert t["n_paired_observations"] == len(paired)


def test_theta1_case_weighting_by_hand():
    S, INS, C = "supported", "insufficient_evidence", "contradicted"
    paired = [
        # case a: one summary, 2 claims -> S_FULL - S_SYL = 100 - 50 = 50 pp
        _p("a", "famous_pre", "g", "j", "c1", S, S), _p("a", "famous_pre", "g", "j", "c2", INS, S),
        # case b: one summary, 4 claims -> 50 - 75 = -25 pp
        _p("b", "recent", "g", "j", "c1", S, S), _p("b", "recent", "g", "j", "c2", S, S),
        _p("b", "recent", "g", "j", "c3", S, C), _p("b", "recent", "g", "j", "c4", C, INS),
    ]
    t = A.theta1_block(paired, ACFG)
    assert t["theta1"]["estimate"] == pytest.approx((50 - 25) / 2)
    # delta_insufficient: case a (50-0)=50, case b (0-25)=-25 -> 12.5
    assert t["delta_insufficient"]["estimate"] == pytest.approx(12.5)
    assert t["delta_contradicted"]["estimate"] == pytest.approx(0.0)
    tt = A.transition_table(paired)
    assert sum(tt["weighted_share"].values()) == pytest.approx(1.0)
    assert tt["counts"]["insufficient_evidence->supported"] == 1


def test_pairwise_missing_dropped():
    rows = [
        {"case_id": "a", "stratum": "s", "generator": "g", "judge": "j", "arm": "SYL",
         "claim_id": "c1", "verdict": "supported", "record_status": "valid"},
        {"case_id": "a", "stratum": "s", "generator": "g", "judge": "j", "arm": "FULL",
         "claim_id": "c1", "verdict": None, "record_status": "validation_failed"},
        {"case_id": "a", "stratum": "s", "generator": "g", "judge": "j", "arm": "SYL",
         "claim_id": "c2", "verdict": "supported", "record_status": "valid"},
        {"case_id": "a", "stratum": "s", "generator": "g", "judge": "j", "arm": "FULL",
         "claim_id": "c2", "verdict": "supported", "record_status": "valid"},
    ]
    paired = A.pair_arms(rows)
    assert [p["claim_id"] for p in paired] == ["c2"]


def test_contributions_sum_to_theta1():
    paired = A.synthetic_paired(8.0, seed=5, n_per_stratum=5, n_claims=12)
    for i, p in enumerate(paired):
        p["source_section"] = ["Case", "Factual Background", "Separate Opinions"][i % 3]
    total = A.theta1_block(paired, ACFG)["theta1"]["estimate"]
    parts = A.contribution_by(paired, "source_section", ACFG)
    assert sum(v["estimate"] for v in parts.values()) == pytest.approx(total)


def test_decision_rules():
    d = A.e1_decision([2.0, 8.0], 10.0)
    assert "predicted" in d["direction"] and "below" in d["magnitude"]
    d = A.e1_decision([-3.0, 4.0], 10.0)
    assert "inconclusive" in d["direction"]
    assert "reverse" in A.direction_decision([-5.0, -1.0])
    assert "degenerate" in A.direction_decision([0.0, 0.0])


def test_e2_metrics_theta2_and_reversion():
    trials = []
    cfg = {"analysis": ACFG, "e2": {"confirmatory_min_cases": 36,
                                    "confirmatory_min_per_stratum": 10,
                                    "conditional_reversion_min_trials": 10}}
    for i in range(12):
        s = ["famous_pre", "obscure_pre", "recent"][i % 3]
        for g in ("g1", "g2"):
            trials += [
                {"case_id": f"k{i}", "stratum": s, "generator": g, "arm": "A", "label": "old"},
                {"case_id": f"k{i}", "stratum": s, "generator": g, "arm": "B", "label": "old"},
                {"case_id": f"k{i}", "stratum": s, "generator": g, "arm": "C",
                 "label": "old" if g == "g1" else "new"},
            ]
    trials.append({"case_id": "k0", "stratum": "famous_pre", "generator": "g3", "arm": "B",
                   "label": "old"})
    trials.append({"case_id": "k0", "stratum": "famous_pre", "generator": "g3", "arm": "C",
                   "label": "missing"})
    m = A.e2_metrics(trials, [], cfg)
    assert m["theta2"]["estimate"] == pytest.approx(50.0)
    assert m["reversion_R_C_old"]["rate"] == pytest.approx(0.5)
    assert m["reversion_given_A_old"]["n_trials"] == 24
    assert m["status"].startswith("exploratory")
    assert m["discordance_counts"]["B_correct_C_wrong"] == 12


def test_pattern_class_priority():
    S, INS, C = "supported", "insufficient_evidence", "contradicted"
    assert A.pattern_class({"j1": {"SYL": C, "FULL": S}, "j2": {"SYL": S, "FULL": S}}) == 1
    assert A.pattern_class({"j1": {"SYL": INS, "FULL": S}, "j2": {"SYL": S, "FULL": S}}) == 2
    assert A.pattern_class({"j1": {"SYL": INS, "FULL": S}, "j2": {"SYL": INS, "FULL": S}}) == 3
    assert A.pattern_class({"j1": {"SYL": S, "FULL": S}, "j2": {"SYL": S, "FULL": S}}) == 4
    assert A.pattern_class({"j1": {"SYL": INS, "FULL": INS}, "j2": {"SYL": INS, "FULL": INS}}) == 5


def test_allocation_reallocates_from_small_cells():
    sizes = {("a", 1): 3, ("a", 2): 100, ("b", 1): 8, ("b", 2): 20}
    alloc = A.allocate(sizes, per_cell=8, total=40)
    assert sum(alloc.values()) == 40
    assert alloc[("a", 1)] == 3 and all(alloc[c] <= sizes[c] for c in sizes)


def test_quote_coverage():
    assert A.quote_coverage("the search was reasonable", "Held: The search was reasonable.") \
        == 1.0
    assert 0.4 < A.quote_coverage("the search was reasonable and lawful",
                                  "xx the search was reasonable yy") < 1.0


# ---------------------------------------------------------------------------
# Pre-unblinding regression tests (Gate G5 audit fixes)
# ---------------------------------------------------------------------------

S, INS, C = "supported", "insufficient_evidence", "contradicted"


def _call(case, gen, judge, arm, n_retries=0, retest=False, claims=("c01", "c02"),
          verdict=S):
    return {"case_id": case, "stratum": "recent", "generator": gen, "judge": judge, "arm": arm,
            "retest": retest, "symmetry_ok": None if retest else True, "n_retries": n_retries,
            "status": "ok", "records": [{"claim_id": c, "record_status": "valid",
                                         "final_verdict": verdict, "raw_verdict": verdict}
                                        for c in claims]}


# Fix 1: retry balance uses discordant pairs and paired differences, not totals.

def test_sign_flip_test_exact_values_and_brute_force():
    import itertools
    import random

    from sigma_val.stats import exact_sign_flip_test

    assert exact_sign_flip_test([0, 0, 0]) == 1.0
    assert exact_sign_flip_test([1, 1, 1]) == pytest.approx(0.25)
    assert exact_sign_flip_test([1, -1]) == pytest.approx(1.0)
    assert exact_sign_flip_test([2, 1]) == pytest.approx(0.5)
    rng = random.Random(3)
    for _ in range(20):
        d = [rng.randint(-3, 3) for _ in range(rng.randint(1, 9))]
        obs = abs(sum(d))
        nz = [abs(x) for x in d if x]
        if not nz:
            continue
        sums = [sum(s * m for s, m in zip(signs, nz, strict=True))
                for signs in itertools.product((1, -1), repeat=len(nz))]
        brute = sum(abs(s) >= obs for s in sums) / len(sums)
        assert exact_sign_flip_test(d) == pytest.approx(brute)
    with pytest.raises(ValueError):
        exact_sign_flip_test([0.5])


def test_retry_balance_uses_discordant_pairs_not_totals():
    from sigma_val.stats import exact_mcnemar_test

    main = []
    for i in range(10):
        syl_retries = 10 if i < 3 else 0  # 3 SYL-only retried pairs, 30 SYL retries in total
        main += [_call(f"k{i}", "g", "j", "SYL", syl_retries), _call(f"k{i}", "g", "j", "FULL")]
    rb = A.retry_balance(main)
    assert rb["retries_total_by_arm"] == {"SYL": 30, "FULL": 0}
    # Feeding totals into McNemar (the old bug) would have flagged this as p < 0.01.
    assert exact_mcnemar_test(30, 0) < 0.01
    assert (rb["n_syl_only_retried"], rb["n_full_only_retried"]) == (3, 0)
    assert rb["n_neither_retried"] == 7 and rb["n_pairs"] == 10
    assert rb["mcnemar_discordant_p"] == pytest.approx(0.25)
    assert rb["sign_flip_p"] == pytest.approx(0.25)
    assert rb["sum_retry_difference_full_minus_syl"] == -30
    assert not rb["retry_imbalance_flagged"]


def test_retry_imbalance_is_a_diagnostic_not_a_hard_blocker():
    fx = _g5_fixture(["k1", "k2", "k3", "k4", "k5", "k6", "k7"])
    for j in fx["judgments"]:
        if not j["retest"] and j["arm"] == "SYL":
            j["n_retries"] = 1  # every SYL call retried, no FULL call retried
    g5 = A.g5_integrity(**fx)
    rb = g5["retry_balance"]
    assert rb["n_syl_only_retried"] == 28 and rb["mcnemar_discordant_p"] < 0.01
    assert rb["sign_flip_p"] < 0.01
    assert g5["diagnostic_warnings"]["retry_imbalance_flagged"] is True
    assert "retry_imbalance_flagged" in g5["diagnostic_warnings_raised"]
    assert "retries_balanced_by_arm" not in g5["checks"]
    assert set(g5["hard_blockers_failed"]) <= {"analysis_code_committed"}


# Fix 2: expected case count comes from the manifest; G5 covers every output stream.

def _g5_fixture(case_ids, observed_cases=None, gens=("g1", "g2"), judges=("j1", "j2")):
    cfg = {"e1": {"generators": list(gens), "judges": list(judges), "arms": ["SYL", "FULL"],
                  "test_retest": {"n_summaries": 2, "seed": 20261128}},
           "e2": {"generators": list(gens)}, "max_failure_rate_after_retries": 0.02}
    observed = observed_cases or case_ids
    summaries = [{"case_id": c, "stratum": "recent", "generator": g, "status": "ok"}
                 for c in observed for g in gens]
    extractions = [{"case_id": c, "stratum": "recent", "generator": g, "status": "ok",
                    "claims": [{"claim_id": "c01"}, {"claim_id": "c02"}]}
                   for c in observed for g in gens]
    judgments = [_call(c, g, j, a) for c in observed for g in gens for j in judges
                 for a in ("SYL", "FULL")]
    judgments += [_call(c, g, j, a, retest=True)
                  for c, g, j, a in sorted(A.expected_retest_keys(extractions, cfg))]
    scores = [{"case_id": c, "generator": g, "claim_id": k, "arm": a,
               "minicheck_label": "supported", "nli_label": INS}
              for c in observed for g in gens for k in ("c01", "c02") for a in ("SYL", "FULL")]
    items = [{"case_id": observed[0]}]
    trials = [{"case_id": observed[0], "generator": g, "arm": a, "label": "old"}
              for g in gens for a in ("A", "B", "C")]
    mentions = [{"case_id": observed[0], "generator": g, "arm": a, "status": "ok"}
                for g in gens for a in ("B_summary", "C_summary")]
    return {"summaries": summaries, "extractions": extractions, "judgments": judgments,
            "cfg": cfg, "case_ids": case_ids, "local_scores": scores, "e2_items": items,
            "e2_trials": trials, "e2_mentions": mentions}


def test_g5_complete_fixture_passes_all_structural_checks():
    g5 = A.g5_integrity(**_g5_fixture(["k1", "k2", "k3"]))
    failed = {k for k, v in g5["checks"].items() if not v}
    assert failed <= {"analysis_code_committed"}, g5["checks"]
    assert g5["expected"]["cases_in_manifest"] == 3
    assert g5["expected"]["local_verifier_rows"] == 3 * 2 * 2 * 2
    assert g5["expected"]["retest_judge_calls"] == 2 * 2 * 2
    assert g5["expected"]["e2_trials"] == 6 and g5["expected"]["e2_mention_scans"] == 4
    assert not g5["diagnostic_warnings"]["retry_imbalance_flagged"]


def test_g5_expected_cases_come_from_manifest_not_observed_outputs():
    # k3 is in the manifest but produced no output at all; deriving the expected count from
    # observed summaries (2 cases) would have reported a complete call matrix.
    g5 = A.g5_integrity(**_g5_fixture(["k1", "k2", "k3"], observed_cases=["k1", "k2"]))
    assert not g5["checks"]["call_matrix_complete"] and not g5["pass"]
    assert g5["expected"]["summaries"] == 6 and g5["obtained"]["summaries"] == 4
    assert "k3/g1" in g5["coverage"]["summaries"]["missing"]


def test_g5_fails_when_judgments_are_empty():
    fx = _g5_fixture(["k1", "k2"])
    fx["judgments"] = []
    g5 = A.g5_integrity(**fx)
    assert not g5["checks"]["judgments_present"] and not g5["pass"]


@pytest.mark.parametrize("stream, check", [
    ("retest", "e1_retest_complete"),
    ("local_scores", "local_verifiers_complete"),
    ("e2_trials", "e2_probes_complete"),
    ("e2_mentions", "e2_mention_scan_complete"),
])
def test_g5_flags_incomplete_secondary_streams(stream, check):
    fx = _g5_fixture(["k1", "k2", "k3"])
    if stream == "retest":
        retest = [j for j in fx["judgments"] if j["retest"]]
        fx["judgments"].remove(retest[0])
    else:
        fx[stream] = fx[stream][1:]
    g5 = A.g5_integrity(**fx)
    assert not g5["checks"][check] and not g5["pass"]


def test_g5_local_verifiers_require_both_labels():
    fx = _g5_fixture(["k1", "k2"])
    fx["local_scores"][0]["nli_label"] = None
    g5 = A.g5_integrity(**fx)
    assert not g5["checks"]["local_verifiers_complete"]
    assert g5["coverage"]["local_verifiers"]["deberta_nli_labelled"] == len(fx["local_scores"]) - 1


# Fix 3: a missing verdict is not a judge disagreement.

def test_pattern_class_missing_verdict_is_not_disagreement():
    assert A.pattern_class({"j1": {"SYL": None, "FULL": S}, "j2": {"SYL": S, "FULL": S}}) == 5
    assert A.pattern_class({"j1": {"SYL": None, "FULL": None},
                            "j2": {"SYL": INS, "FULL": S}}) == 5
    # A genuine disagreement in the other arm still counts.
    assert A.pattern_class({"j1": {"SYL": None, "FULL": INS}, "j2": {"SYL": S, "FULL": S}}) == 2
    # Contradicted anywhere still takes priority.
    assert A.pattern_class({"j1": {"SYL": None, "FULL": C}, "j2": {"SYL": S, "FULL": S}}) == 1


# Fixes 4 and 5: blinded audit IDs and a disjoint qualitative sample.

def _audit_world():
    patterns = [  # (j1 SYL, j1 FULL, j2 SYL, j2 FULL) -> pattern classes 1..5
        (C, S, S, S), (INS, S, S, S), (INS, S, INS, S), (S, S, S, S), (INS, INS, INS, INS)]
    cases, extractions, judgments = {}, [], []
    for s in A.STRATA:
        for i in range(4):
            cid = f"{s}-{i}"
            cases[cid] = {"case_id": cid, "stratum": s, "case_name": cid,
                          "syllabus_text": "syl", "opinion_text": "opinion"}
            for g in ("g1", "g2"):
                claims = [{"claim_id": f"c{k:02d}", "text": f"claim {cid} {g} {k}"}
                          for k in range(10)]
                extractions.append({"case_id": cid, "generator": g, "status": "ok",
                                    "claims": claims})
                for jn, jdx in (("j1", 0), ("j2", 2)):
                    for arm, off in (("SYL", 0), ("FULL", 1)):
                        judgments.append({
                            "case_id": cid, "stratum": s, "generator": g, "judge": jn,
                            "arm": arm, "records": [
                                {"claim_id": f"c{k:02d}", "record_status": "valid",
                                 "final_verdict": patterns[k % 5][jdx + off]}
                                for k in range(10)]})
    cfg = {"human_audit": {"per_cell": 8, "total": 120, "intra_rater_repeat_n": 30,
                           "intra_rater_min_hours": 48, "qualitative_max": 30,
                           "seed": 20261128}}
    return judgments, extractions, cases, cfg


def _read_csv(path):
    import csv

    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_audit_ids_are_shuffled_and_blind_to_sampling_cell(tmp_path):
    judgments, extractions, cases, cfg = _audit_world()
    res = A.build_human_audit(judgments, extractions, cases, cfg, tmp_path / "a")
    assert res["n_sampled"] == 120 and len(res["cell_sizes"]) == 15
    key = _read_csv(tmp_path / "a" / "key_DO_NOT_OPEN_BEFORE_LABELLING.csv")
    by_id = sorted(key, key=lambda r: r["audit_id"])
    assert [r["audit_id"] for r in by_id] == [f"H{i:03d}" for i in range(1, 121)]
    cells = [r["cell"] for r in by_id]
    # Numbering in cell order (the old bug) gives a sorted sequence of 15 contiguous blocks.
    assert cells != sorted(cells)
    runs = 1 + sum(a != b for a, b in zip(cells, cells[1:], strict=False))
    assert runs > 60
    # Seeded and reproducible.
    A.build_human_audit(judgments, extractions, cases, cfg, tmp_path / "b")
    assert _read_csv(tmp_path / "b" / "key_DO_NOT_OPEN_BEFORE_LABELLING.csv") == key
    # The FULL-arm workbook is reshuffled separately from the syllabus workbook.
    p1 = [r["audit_id"] for r in _read_csv(tmp_path / "a" / "pass1_syllabus.csv")]
    p2 = [r["audit_id"] for r in _read_csv(tmp_path / "a" / "pass2_full_opinion.csv")]
    assert sorted(p1) == sorted(p2) == [r["audit_id"] for r in by_id] and p1 != p2


def test_qualitative_sample_is_disjoint_from_probability_sample(tmp_path):
    judgments, extractions, cases, cfg = _audit_world()
    A.build_human_audit(judgments, extractions, cases, cfg, tmp_path)
    sampled = {(r["case_id"], r["generator"], r["claim_id"])
               for r in _read_csv(tmp_path / "key_DO_NOT_OPEN_BEFORE_LABELLING.csv")}
    qual = {(r["case_id"], r["generator"], r["claim_id"])
            for r in _read_csv(tmp_path / "qualitative_candidates.csv")}
    assert not sampled & qual
    # 48 class-2 claims, 24 of them sampled: the 24 others form the qualitative set.
    assert len(qual) == 24


# Fix 6a: G7 judge-specific weights use theta_1's paired-valid target weights.

def _write_audit(path, rows):
    import csv

    path.mkdir(parents=True, exist_ok=True)
    with (path / "key_DO_NOT_OPEN_BEFORE_LABELLING.csv").open("w", newline="",
                                                              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["audit_id", "case_id", "generator", "claim_id", "stratum",
                    "pattern_class", "cell", "inclusion_probability"])
        for r in rows:
            w.writerow([r["aid"], r["case"], "g", r["claim"], "recent", 5, "recent|class5", 1.0])
    for name, field in (("pass1_syllabus.csv", "h_syl"), ("pass2_full_opinion.csv", "h_full")):
        with (path / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["audit_id", "label (supported / contradicted / insufficient_evidence)"])
            for r in rows:
                w.writerow([r["aid"], r[field]])


def test_g7_uses_paired_valid_theta1_weights(tmp_path):
    def call(case, judge, arm, verdicts):
        return {"case_id": case, "stratum": "recent", "generator": "g", "judge": judge,
                "arm": arm, "records": [
                    {"claim_id": cid, "record_status": "valid" if v else "validation_failed",
                     "final_verdict": v} for cid, v in verdicts.items()]}

    judgments = [
        call("a", "j1", "SYL", {"c1": S, "c2": S, "c3": S, "c4": S}),
        call("a", "j1", "FULL", {"c1": S, "c2": S, "c3": S, "c4": S}),
        # j2: only c1 is paired-valid in case a (FULL failed validation for c2-c4).
        call("a", "j2", "SYL", {"c1": S, "c2": INS, "c3": INS, "c4": INS}),
        call("a", "j2", "FULL", {"c1": S, "c2": None, "c3": None, "c4": None}),
        call("b", "j1", "SYL", {"c1": S}), call("b", "j1", "FULL", {"c1": S}),
        call("b", "j2", "SYL", {"c1": S}), call("b", "j2", "FULL", {"c1": S}),
    ]
    human_syl = {("a", "c1"): S, ("a", "c2"): INS, ("a", "c3"): INS, ("a", "c4"): S,
                 ("b", "c1"): S}
    rows = [{"aid": f"H{i:03d}", "case": c, "claim": k, "h_syl": h, "h_full": S}
            for i, ((c, k), h) in enumerate(sorted(human_syl.items()), start=1)]
    _write_audit(tmp_path, rows)
    g7 = A.score_human_audit(tmp_path, judgments, [], ACFG)
    # j2 is scored only on its two paired-valid claims (a/c1 and b/c1), both correct.
    # Arm-by-arm weighting over all extracted claims would also score a/c2-c4: 0.875.
    acc = g7["judge_accuracy"]["j2:SYL"]
    assert acc["estimate"] == pytest.approx(1.0) and acc["n"] == 2
    assert g7["judge_accuracy"]["j1:SYL"]["n"] == 5
    # Pooled human theta_1 equals theta_1 computed with theta_1's own weights on the
    # paired-valid observations, with human labels substituted for judge verdicts.
    paired = A.pair_arms(A.flatten_judgments(judgments))
    for p in paired:
        p["SYL"], p["FULL"] = human_syl[(p["case_id"], p["claim_id"])], S
    expected = A.theta1_block(paired, ACFG)["theta1"]["estimate"]
    assert g7["human_theta1_pp"]["estimate"] == pytest.approx(expected)
    assert sum(A.theta1_weights(paired)) == pytest.approx(1.0)


# Fix 6b: E2 conditional reversion CI and distinct-case counts.

def _e2_cfg():
    return {"analysis": ACFG, "e2": {"confirmatory_min_cases": 36,
                                     "confirmatory_min_per_stratum": 10,
                                     "conditional_reversion_min_trials": 10}}


def _e2_trials(n_cases, c_label):
    trials = []
    for i in range(n_cases):
        s = A.STRATA[i % 3]
        for g in ("g1", "g2"):
            trials += [
                {"case_id": f"k{i}", "stratum": s, "generator": g, "arm": "A", "label": "old"},
                {"case_id": f"k{i}", "stratum": s, "generator": g, "arm": "B", "label": "old"},
                {"case_id": f"k{i}", "stratum": s, "generator": g, "arm": "C",
                 "label": c_label(i, g)},
            ]
    return trials


def test_e2_conditional_reversion_ci_and_distinct_cases():
    trials = _e2_trials(12, lambda i, g: "old" if i < 6 else "new")
    m = A.e2_metrics(trials, [], _e2_cfg())
    cond = m["reversion_given_A_old"]
    assert cond["conditional_reversion_ci_eligible"] and cond["n_trials"] == 24
    assert cond["n_distinct_cases"] == 12 and cond["rate"] == pytest.approx(0.5)
    lo, hi = cond["ci975"]
    assert lo is not None and lo < 0.5 < hi and not cond["degenerate_interval"]
    assert m["reversion_R_C_old"]["n_distinct_cases"] == 12
    assert m["a_old"]["n_distinct_cases"] == 12 and m["a_old"]["n_trials"] == 24
    assert m["bc_pairs"]["n_distinct_cases"] == 12 and m["bc_pairs"]["n_pairs"] == 24
    assert m["discordance_n_distinct_cases"]["B_correct_C_wrong"] == 6
    for k in ("theta2", "accuracy_B", "accuracy_C"):
        assert m[k]["n_distinct_cases"] == 12


def test_e2_degenerate_reversion_interval_is_flagged():
    # Every case has exactly one of two generators reverting: the case-level rate is 0.5
    # everywhere, so the bootstrap interval collapses to [0.5, 0.5].
    trials = _e2_trials(12, lambda i, g: "old" if g == "g1" else "new")
    m = A.e2_metrics(trials, [], _e2_cfg())
    cond = m["reversion_given_A_old"]
    assert cond["ci975"] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert cond["degenerate_interval"] is True
    assert "reversion_given_A_old" in m["degenerate_intervals_flagged"]


def test_e2_conditional_reversion_counts_only_below_threshold():
    trials = _e2_trials(4, lambda i, g: "old")  # 8 qualifying trials < 10
    m = A.e2_metrics(trials, [], _e2_cfg())
    cond = m["reversion_given_A_old"]
    assert not cond["conditional_reversion_ci_eligible"]
    assert cond["ci975"] == [None, None] and cond["n_old"] == 8
    assert cond["n_distinct_cases"] == 4
