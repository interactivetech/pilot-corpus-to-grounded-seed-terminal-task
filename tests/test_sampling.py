"""test_sampling: E rejects low quality, favors undercovered labels when
comparable, averages multi-label gains, no duplicates, deterministic tie
resolution, no forced filling under gate."""
from __future__ import annotations

import numpy as np

from seedbench import sampling
from seedbench.mock_data import mock_seed
from seedbench.schemas import SeedBody, SeedRecord, content_hash


def make_candidate(cid, seed_i=0, internal=None, arm="E"):
    body = mock_seed(seed_i)
    seed = SeedBody.model_validate(body)
    return SeedRecord(
        experiment_id="t", arm=arm, replicate=1, batch=0, candidate_id=cid,
        seed=seed, content_hash=content_hash(body), status="valid",
        internal_scores={"internal_score": internal} if internal is not None
        else None,
        generator_labels={"domains": [], "occupations": [], "pattern": []})


def test_random_select_no_duplicates_and_bounded():
    cands = [make_candidate(f"c{i}", seed_i=i, arm="A") for i in range(5)]
    chosen = sampling.random_select(cands, 10, rng_seed=7)  # ask for more
    assert len(chosen) == 5  # never fills beyond eligible
    assert len({c.candidate_id for c in chosen}) == 5
    again = sampling.random_select(cands, 3, rng_seed=7)
    again2 = sampling.random_select(cands, 3, rng_seed=7)
    assert [c.candidate_id for c in again] == [c.candidate_id for c in again2]


def test_filter_eligible_filters_invalid_and_duplicates():
    seen: set[str] = set()
    a = make_candidate("a", 0)
    b = make_candidate("b", 0)  # identical content -> duplicate hash
    c = make_candidate("c", 1)
    invalid = make_candidate("d", 2)
    invalid.status = "schema_failure"
    eligible = sampling.filter_eligible([a, b, c, invalid], seen)
    assert [e.candidate_id for e in eligible] == ["a", "c"]
    # second pass with same seen set: everything is a duplicate now
    assert sampling.filter_eligible([a], seen) == []


def test_e_rejects_low_quality():
    low = make_candidate("low", 0, internal=0.4)   # below 0.60 gate
    high = make_candidate("high", 1, internal=0.9)
    selected, _ = sampling.quality_gated_select(
        [low, high], 2, internal_gate_min=0.60,
        weights={"quality_weight": 0.5, "coverage_weight": 0.35,
                 "novelty_weight": 0.15},
        embeddings={c.candidate_id: np.array([1.0, 0.0]) for c in (low, high)},
        candidate_labels={c.candidate_id: {"domain": [], "occupation": [],
                                           "pattern": []} for c in (low, high)},
        rng_seed=1)
    assert [c.candidate_id for c in selected] == ["high"]
    assert low.status != "selected"


def test_e_no_forced_filling_under_gate():
    cands = [make_candidate(f"c{i}", i, internal=0.1) for i in range(5)]
    selected, _ = sampling.quality_gated_select(
        cands, 5, internal_gate_min=0.60,
        weights={"quality_weight": 0.5, "coverage_weight": 0.35,
                 "novelty_weight": 0.15},
        embeddings={c.candidate_id: np.array([1.0, 0.0]) for c in cands},
        candidate_labels={c.candidate_id: {"domain": [], "occupation": [],
                                           "pattern": []} for c in cands},
        rng_seed=1)
    assert selected == []  # gaps stay visible; weak seeds never fill slots


def test_coverage_favors_undercovered_labels():
    counts = {"domain": {"D1": 5}, "occupation": {}, "pattern": {}}
    labels_comparable = {
        "covered": {"domain": ["D1"], "occupation": [], "pattern": []},
        "uncovered": {"domain": ["D2"], "occupation": [], "pattern": []},
    }
    g_cov = sampling.coverage_gain(counts, labels_comparable["covered"])
    g_unc = sampling.coverage_gain(counts, labels_comparable["uncovered"])
    assert g_unc > g_cov


def test_multi_label_gain_averaged_not_summed():
    counts = {"domain": {}, "occupation": {}, "pattern": {}}
    one = {"domain": ["D1", "D2"], "occupation": [], "pattern": []}
    # gain of {D1,D2} = mean(1, 1) = 1 on the domain axis; axis-mean = 1
    assert abs(sampling.coverage_gain(counts, one) - 1.0) < 1e-9
    counts2 = {"domain": {"D1": 1}, "occupation": {}, "pattern": {}}
    # after D1 seen once: mean(1/2, 1) = 0.75
    assert abs(sampling.coverage_gain(counts2, one) - 0.75) < 1e-9


def test_deterministic_tie_resolution():
    # identical quality/coverage; novelty differs only via embeddings;
    # with equal embeddings everything ties -> candidate_id decides
    cands = [make_candidate(f"c{i}", 0, internal=0.8) for i in range(3)]
    emb = {c.candidate_id: np.array([1.0, 0.0, 0.0]) for c in cands}
    labels = {c.candidate_id: {"domain": [], "occupation": [], "pattern": []}
              for c in cands}
    weights = {"quality_weight": 0.5, "coverage_weight": 0.35,
               "novelty_weight": 0.15}
    s1, _ = sampling.quality_gated_select(cands, 3, 0.6, weights, emb,
                                          labels, rng_seed=3)
    s2, _ = sampling.quality_gated_select(
        [make_candidate(f"c{i}", 0, internal=0.8) for i in range(3)],
        3, 0.6, weights, emb, labels, rng_seed=99)
    assert [c.candidate_id for c in s1] == ["c0", "c1", "c2"]
    assert [c.candidate_id for c in s2] == [c.candidate_id for c in s1]
def test_quality_is_already_normalized():
    c = make_candidate("high", 0, internal=0.9)
    selected, _ = sampling.quality_gated_select(
        [c], 1, 0.60, {"quality_weight": 0.5, "coverage_weight": 0.35,
        "novelty_weight": 0.15}, {"high": np.array([1.0, 0.0])},
        {"high": {"domain": ["D"], "dwa": ["W"]}}, 1)
    assert len(selected) == 1
    assert abs(selected[0].selection_components["quality"] - 0.9) < 1e-9
