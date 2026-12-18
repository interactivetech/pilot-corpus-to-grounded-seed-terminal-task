"""Slot selection.

A-D: predeclared random sampling among eligible candidates (no quality
ranking, no diversity objective), deterministic given the arm/replicate RNG
seed; duplicate filtering with identical code for every arm.

E: internal quality gate + greedy marginal-coverage/novelty selection per
EXPERIMENT_1.md §3:
    score = 0.50*Q + 0.35*coverage + 0.15*novelty
    coverage = weighted mean of marginal label gains 1/(1+count(label)) over
    domain, occupation/DWA and dependency-pattern axes; multi-label gain
    within an axis is AVERAGED (prevents verbose-label gaming), recomputed
    after each selection.
    novelty = 1 - max cosine similarity to already-selected standardized
    embeddings, clipped [0,1]; empty selection novelty = 1.
Tie-break by candidate hash. Never elevate a below-gate candidate; never fill
slots with weak seeds; leave gaps visible.
"""
from __future__ import annotations

import random
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .schemas import SeedRecord, content_hash

AXES = ("domain", "occupation", "dwa", "pattern")


def filter_eligible(candidates: Sequence[SeedRecord],
                    seen_hashes: set[str]) -> list[SeedRecord]:
    """Shared identical filter: schema-valid, not exact duplicate."""
    eligible = []
    for cand in candidates:
        if cand.status != "valid" or cand.seed is None:
            continue
        h = content_hash(cand.seed.to_plain())
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        eligible.append(cand)
    return eligible


def random_select(eligible: Sequence[SeedRecord], n_slots: int,
                  rng_seed: int) -> list[SeedRecord]:
    """Predeclared uniform random sampling without replacement.

    Deterministic: candidates sorted by candidate_id, then seeded shuffle.
    Returns fewer than n_slots when eligible is exhausted (gaps stay visible).
    """
    ordered = sorted(eligible, key=lambda c: c.candidate_id)
    rng = random.Random(rng_seed)
    idxs = list(range(len(ordered)))
    rng.shuffle(idxs)
    return [ordered[i] for i in idxs[:n_slots]]


def coverage_gain(counts: dict[str, dict[str, int]],
                  candidate_labels: dict[str, list[str]]) -> float:
    """Weighted mean of marginal label gains 1/(1+count) across axes.

    Within an axis, gains over that axis's labels are averaged (not summed).
    Axes with no candidate labels contribute nothing (excluded from the mean).
    """
    axis_gains: list[float] = []
    for axis in AXES:
        cand_labels = candidate_labels.get(axis, [])
        if not cand_labels:
            continue
        gains = [1.0 / (1.0 + counts.get(axis, {}).get(lbl, 0)) for lbl in cand_labels]
        axis_gains.append(sum(gains) / len(gains))
    if not axis_gains:
        return 0.0
    return sum(axis_gains) / len(axis_gains)


def quality_gated_select(
    candidates: Sequence[SeedRecord],
    n_slots: int,
    internal_gate_min: float,
    weights: dict[str, float],
    embeddings: dict[str, np.ndarray],
    candidate_labels: dict[str, dict[str, list[str]]],
    rng_seed: int,
) -> tuple[list[SeedRecord], list[dict[str, Any]]]:
    """E selection: gate, then greedy score with coverage/novelty updates.

    Returns (selected, per-candidate selection component audit).
    """
    qualified_pool = [
        c for c in candidates
        if c.status == "valid"
        and c.internal_scores
        and float(c.internal_scores.get("internal_score", 0.0)) >= internal_gate_min
    ]
    selected: list[SeedRecord] = []
    selected_embeddings: list[np.ndarray] = []
    counts: dict[str, dict[str, int]] = {axis: {} for axis in AXES}
    audit: list[dict[str, Any]] = []

    remaining = sorted(qualified_pool, key=lambda c: c.candidate_id)
    while remaining and len(selected) < n_slots:
        best: Optional[tuple[tuple[float, str], SeedRecord, dict]] = None
        for cand in remaining:
            q_raw = float(cand.internal_scores["internal_score"])  # type: ignore
            q_norm = q_raw  # critic already returns a normalized [0,1] score
            if not 0 <= q_norm <= 1:
                raise ValueError("internal_score must be normalized to [0,1]")
            cov = coverage_gain(counts, candidate_labels[cand.candidate_id])
            emb = embeddings.get(cand.candidate_id)
            if emb is not None and selected_embeddings:
                max_sim = float(max(emb @ s for s in selected_embeddings))
                nov = float(max(0.0, min(1.0, 1.0 - max_sim)))
            else:
                nov = 1.0
            score = (weights.get("quality_weight", 0.50) * q_norm
                     + weights.get("coverage_weight", 0.35) * cov
                     + weights.get("novelty_weight", 0.15) * nov)
            # deterministic tie-break: higher score wins, then candidate id
            key = (-score, cand.candidate_id)
            components = {"quality": q_norm, "coverage": cov, "novelty": nov,
                          "score": score}
            if best is None or key < best[0]:
                best = (key, cand, components)
        assert best is not None
        _, cand, components = best
        remaining.remove(cand)
        cand.status = "selected"
        cand.selection_rank = len(selected) + 1
        cand.selection_components = components
        selected.append(cand)
        emb = embeddings.get(cand.candidate_id)
        if emb is not None:
            selected_embeddings.append(emb)
        for axis in AXES:
            for lbl in candidate_labels[cand.candidate_id].get(axis, []):
                counts[axis][lbl] = counts.get(axis, {}).get(lbl, 0) + 1
        audit.append({"candidate_id": cand.candidate_id, **components})

    for cand in remaining:
        cand.status = "unselected"
    return selected, audit