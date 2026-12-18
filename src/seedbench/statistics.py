"""Paired replicate bootstrap, effect sizes, rarefaction and multiple
comparison correction. Reproducible RNG throughout.

Unit of analysis discipline (EXPERIMENT_1.md §6):
- The SEED is the observation; the REPLICATE is the cluster.
- Judge repeats are aggregated into one seed observation upstream; repeats
  are never counted as independent samples.
- Primary difference E-A uses a paired bootstrap over replicate IDs
  (10,000 deterministic resamples). With few replicates the cluster interval
  is EXPLORATORY; an exact paired randomization test reports attainable
  p-values.
"""
from __future__ import annotations

import itertools
import random
from typing import Any, Optional, Sequence

import numpy as np

N_BOOTSTRAP = 10_000


def paired_bootstrap(values_a: Sequence[float], values_b: Sequence[float],
                     n_resamples: int = N_BOOTSTRAP,
                     rng_seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap over replicate IDs for difference mean(B) - mean(A).

    Resamples the paired replicate indices with replacement; percentile CI.
    """
    if len(values_a) != len(values_b):
        raise ValueError("paired inputs must have equal length")
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    n = len(a)
    if n == 0:
        return {"difference": None, "ci95": [None, None], "n_replicates": 0,
                "note": "no replicates"}
    rng = np.random.default_rng(rng_seed)
    diffs = np.empty(n_resamples)
    idx = rng.integers(0, n, size=(n_resamples, n))
    for i in range(n_resamples):
        sample = idx[i]
        diffs[i] = b[sample].mean() - a[sample].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "difference": float(b.mean() - a.mean()),
        "ci95": [float(lo), float(hi)],
        "n_replicates": n,
        "per_replicate_diffs": [float(y - x) for x, y in zip(a, b)],
        "note": "cluster (replicate-level) interval; exploratory with few "
                "replicates" if n < 10 else "cluster (replicate-level) interval",
    }


def exact_permutation_test(values_a: Sequence[float],
                           values_b: Sequence[float]) -> dict[str, Any]:
    """Exact paired randomization test on replicate-level differences.

    With n replicates there are 2^n sign flips; reports the exact attainable
    two-sided p-value for the observed mean difference.
    """
    diffs = np.asarray(
        [y - x for x, y in zip(values_a, values_b)], dtype=float)
    n = len(diffs)
    if n == 0:
        return {"p_value": None, "note": "no replicates"}
    observed = abs(diffs.mean())
    count = 0
    total = 0
    for signs in itertools.product((1, -1), repeat=n):
        total += 1
        stat = abs(float(np.dot(signs, diffs)) / n)
        if stat >= observed - 1e-12:
            count += 1
    return {"p_value": count / total, "n_replicates": n,
            "attainable_min_p": 1.0 / total,
            "note": "exact paired randomization test; sign-flip null"}


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (clipped, monotone)."""
    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order):
        value = (n - rank) * p_values[i]
        running = max(running, value)
        adjusted[i] = min(1.0, running)
    return adjusted


def rarefaction(counts: dict[str, int], n: Optional[int] = None,
                rng_seed: int = 0) -> dict[str, Any]:
    """Equal-n sensitivity via seeded subsampling (no replacement).

    ``counts`` maps arm -> available seeds. The common n is the minimum
    non-zero arm count unless ``n`` is given (then arms with fewer seeds are
    reported as insufficient — missing seeds are never replaced or imputed).
    """
    rng = random.Random(rng_seed)
    non_zero = [c for c in counts.values() if c > 0]
    if not non_zero:
        return {"n_common": 0, "subsampled": {k: 0 for k in counts},
                "insufficient": list(counts)}
    n_common = min(non_zero) if n is None else n
    insufficient = sorted(k for k, c in counts.items() if c < n_common)
    subsampled: dict[str, int] = {}
    for arm, c in counts.items():
        if c == 0:
            subsampled[arm] = 0
            continue
        pool = list(range(c))
        rng.shuffle(pool)
        subsampled[arm] = min(c, n_common)
    return {"n_common": n_common, "subsampled": subsampled,
            "insufficient": insufficient,
            "note": "seeded subsampling; arms below n_common are flagged, "
                    "not backfilled"}


def qualified_yield_per_mtokens(qualified: int, tokens: int) -> Optional[float]:
    if not tokens:
        return None
    return qualified / (tokens / 1_000_000.0)


def primary_comparisons(yield_table: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """E-vs-baseline percentage-point differences with Holm correction.

    Yield differences are computed on planned-slot yields aggregated over
    replicates; uncertainty requires replicate-level yields (computed by the
    caller from replicate_metrics). Here we report point differences and
    exploratory flags.
    """
    if "E" not in yield_table:
        return {"note": "no arm E present"}
    e_yield = yield_table["E"]["qualified_yield"]
    diffs = {}
    pvals = {}
    for arm in ("A", "B", "C", "D"):
        if arm in yield_table:
            diffs[f"E_minus_{arm}_pp"] = (e_yield - yield_table[arm]
                                          ["qualified_yield"]) * 100.0
            # exploratory permutation p needs replicate-level values; the
            # runner supplies them via replicate_metrics. Placeholder None.
            pvals[f"E_minus_{arm}"] = None
    adjusted = None
    known = {k: v for k, v in pvals.items() if v is not None}
    if known:
        adj = holm_correction(list(known.values()))
        adjusted = dict(zip(known, adj))
    return {"differences_pp": diffs, "p_values": pvals,
            "holm_adjusted": adjusted,
            "note": "point estimates; replicate-level CIs/p-values are "
                    "attached by the reporting stage from replicate metrics"}