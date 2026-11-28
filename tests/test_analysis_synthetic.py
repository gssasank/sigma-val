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
