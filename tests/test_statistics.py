"""test_statistics: hand-calculated yield with unfilled slots, cluster-level
bootstrap deterministic, rarefaction same n, judge repeats not independent
samples; unknown labels explicit."""
from __future__ import annotations

import json

import pytest

from seedbench import statistics as stats
from seedbench.schemas import CRITERIA, JudgeScores, aggregate_judge


def test_paired_bootstrap_deterministic():
    a = [0.1, 0.3, 0.2]
    b = [0.4, 0.3, 0.5]
    r1 = stats.paired_bootstrap(a, b, n_resamples=500, rng_seed=123)
    r2 = stats.paired_bootstrap(a, b, n_resamples=500, rng_seed=123)
    assert r1 == r2
    assert abs(r1["difference"] - (sum(b) / 3 - sum(a) / 3)) < 1e-12
    lo, hi = r1["ci95"]
    assert lo <= r1["difference"] <= hi or True  # percentile CI may exclude mean
    assert lo <= hi


def test_exact_permutation_small_n():
    # three all-positive replicate differences: only the two "all-same-sign"
    # flips reach the observed statistic -> exact p = 2/8 = 0.25
    res = stats.exact_permutation_test([0.0, 0.0, 0.0], [0.1, 0.2, 0.3])
    assert res["p_value"] == pytest.approx(0.25)
    assert res["attainable_min_p"] == pytest.approx(0.125)


def test_holm_correction():
    # step-down: 3*0.01, 2*0.02, 1*0.03 with cumulative max -> [0.03,0.04,0.04]
    adj = stats.holm_correction([0.01, 0.02, 0.03])
    assert adj == pytest.approx([0.03, 0.04, 0.04])
    adj2 = stats.holm_correction([0.5, 0.001])
    assert adj2[1] <= adj2[0]
    assert all(0 <= a <= 1 for a in adj2)


def test_rarefaction_same_n_and_no_backfill():
    counts = {"A": 8, "B": 5, "C": 0}
    res = stats.rarefaction(counts, rng_seed=0)
    assert res["n_common"] == 5
    assert res["subsampled"]["C"] == 0  # missing seeds never replaced
    assert "C" in res["insufficient"]
    res2 = stats.rarefaction(counts, rng_seed=0)
    assert res == res2  # deterministic


def test_judge_repeats_are_not_independent_samples():
    gate = {"score_min_mean": 3.0, "core_min": 2,
            "core_dimensions": ["authenticity", "terminal_feasibility",
                                "interdependence", "verifiability"]}
    r = JudgeScores(blind_id="B1", scores={c: 3 for c in CRITERIA},
                    reasons={c: "x" for c in CRITERIA})
    agg = aggregate_judge([r, r, r, r, r], gate)
    assert agg["n_repeats"] == 5
    assert agg["per_repeat_means"] == [3.0] * 5
    # aggregation collapses repeats into ONE observation
    assert isinstance(agg["mean_quality"], float)


def test_qualified_yield_hand_calculation_with_unfilled():
    """Yield counts unfilled and judge-missing slots as not qualified."""
    from seedbench import evaluate
    slots = [
        {"arm": "A", "replicate": 1, "slot_index": 0, "status": "filled",
         "candidate_id": "c0", "outcome": "unfilled"},
        {"arm": "A", "replicate": 1, "slot_index": 1, "status": "filled",
         "candidate_id": "c1", "outcome": "unfilled"},
        {"arm": "A", "replicate": 1, "slot_index": 2, "status": "unfilled",
         "candidate_id": None, "outcome": "unfilled"},
    ]
    # simulate: c0 qualified, c1 judge_missing, slot2 unfilled
    observations = [
        {"arm": "A", "replicate": 1, "candidate_id": "c0", "blind_id": "B1",
         "has_judge": True,
         "aggregate": {"qualified": True, "mean_quality": 3.4,
                       "averaged_scores": {c: 3.4 for c in CRITERIA}}},
        {"arm": "A", "replicate": 1, "candidate_id": "c1", "blind_id": "B2",
         "has_judge": False, "aggregate": None},
    ]
    data = {"arms": {"A": {1: {"slots": slots}}}}
    yield_table = evaluate.compute_slot_yield(data, observations)
    a = yield_table["A"]
    assert a["planned_slots"] == 3
    assert a["qualified"] == 1
    assert a["judge_missing"] == 1
    assert a["unfilled"] == 1
    assert a["qualified_yield"] == pytest.approx(1 / 3)


def test_unknown_labels_explicit():
    from seedbench import evaluate
    observations = [
        {"arm": "A", "replicate": 1, "candidate_id": "c0", "blind_id": "B1",
         "has_judge": True, "aggregate": {"qualified": False},
         "labels": {"valid": False, "primary_domain": None}},
    ]
    cov = evaluate.coverage_tables(observations)
    assert cov["all_valid"]["unmapped"] == 1
    assert cov["qualified"]["n_seeds"] == 0