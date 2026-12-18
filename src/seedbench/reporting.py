"""Markdown + CSV/JSON tables, figures, interpretability, failure accounting
and caveats. The report always distinguishes pilot / mock / confirmatory
results and never claims a seed is empirically verified as inherently
multi-agent.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .schemas import CRITERIA


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build_report(run_dir: str | Path, analysis: dict[str, Any],
                 run_type: str = "pilot",
                 figures: bool = True) -> str:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = manifest.get("config", {})
    yield_table = analysis["yield"]
    comparisons = analysis["comparisons"]
    coverage = analysis["coverage"]
    clustering_info = analysis.get("clustering", {})

    lines: list[str] = []
    lines.append(f"# Experiment 1 — {run_type.upper()} report")
    lines.append("")
    lines.append(f"- Experiment: `{manifest.get('experiment_id')}`")
    lines.append(f"- Run type: **{run_type}**"
                 + (" (MOCK/synthetic transport — not genuine results)"
                    if run_type == "mock" else ""))
    lines.append(f"- Generator: {config.get('generator', {}).get('model')} "
                 f"@ {config.get('generator', {}).get('base_url')}")
    lines.append(f"- Judge (independent): "
                 f"{config.get('judge', {}).get('model')} "
                 f"@ {config.get('judge', {}).get('base_url')}")
    lines.append(f"- Replicates: {config.get('replicates')}, "
                 f"seeds/arm/replicate: "
                 f"{config.get('seeds_per_method_per_replicate')}, "
                 f"judge repeats: {config.get('judge_repeats')}")
    lines.append("")

    # ---- primary outcome
    lines.append("## Primary outcome: quality-qualified seed yield "
                 "(qualified / planned slots)")
    lines.append("")
    lines.append("| Arm | Planned | Filled | Qualified | Judge-missing | "
                 "Unfilled | Yield |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in sorted(yield_table):
        y = yield_table[arm]
        lines.append(f"| {arm} | {y['planned_slots']} | {y['filled']} | "
                     f"{y['qualified']} | {y['judge_missing']} | "
                     f"{y['unfilled']} | {_fmt(y['qualified_yield'])} |")
    lines.append("")
    diffs = comparisons.get("differences_pp", {})
    if diffs:
        lines.append("Point differences (percentage points): "
                     + ", ".join(f"{k}: {_fmt(v, 1)} pp"
                                 for k, v in diffs.items()))
    lines.append("")
    comp = comparisons.get("replicate_bootstrap", {})
    if comp:
        lines.append("### Paired replicate bootstrap (E − A, exploratory "
                     "with few replicates)")
        for pair, res in comp.items():
            ci = res.get("ci95", [None, None])
            lines.append(f"- {pair}: diff {_fmt(res.get('difference'))} pp, "
                         f"95% CI [{_fmt(ci[0])}, {_fmt(ci[1])}], "
                         f"permutation p={_fmt(res.get('permutation_p'))}")
        lines.append("")

    # ---- per-axis quality
    lines.append("## Per-axis judge scores (averaged over repeats, "
                 "evaluated valid seeds)")
    lines.append("")
    lines.append("| Arm | " + " | ".join(CRITERIA) + " | Mean |")
    lines.append("|---" * (len(CRITERIA) + 2) + "|")
    for arm_axis, means in analysis.get("axis_means", {}).items():
        row = [ _fmt(means.get(c)) for c in CRITERIA ]
        mean_q = np.mean([means[c] for c in CRITERIA if means.get(c) is not None]) \
            if any(means.get(c) is not None for c in CRITERIA) else None
        lines.append(f"| {arm_axis} | " + " | ".join(row)
                     + f" | {_fmt(mean_q)} |")
    lines.append("")

    # ---- diversity / coverage
    lines.append("## Independent-label coverage and diversity")
    lines.append("")
    for scope in ("all_valid", "qualified"):
        cov = coverage.get(scope, {})
        lines.append(f"### {scope} seeds (n={cov.get('n_seeds', 0)}, "
                     f"unmapped={cov.get('unmapped', 0)})")
        lines.append(f"- domains covered: {len(cov.get('domains', {}))}, "
                     f"occupations: {len(cov.get('occupations', {}))}, "
                     f"DWA types: {len(cov.get('dwas', {}))}, "
                     f"patterns: {len(cov.get('patterns', {}))}")
        lines.append("")
    lines.append(f"- Eval-side clustering (frozen TF-IDF, threshold "
                 f"{clustering_info.get('threshold')}): "
                 f"{clustering_info.get('unique_clusters')} unique clusters "
                 f"over {clustering_info.get('n_seeds')} seeds; "
                 f"near-duplicate rate "
                 f"{_fmt(clustering_info.get('near_duplicate_rate'))}")
    lines.append("")

    # ---- cost
    lines.append("## Computational cost")
    lines.append("")
    cost = analysis.get("cost", {})
    if cost:
        lines.append("| Arm | Generator calls | Generator tokens | "
                     "Qualified seeds | Seeds per M tokens |")
        lines.append("|---|---|---|---|---|")
        for arm, c in sorted(cost.items()):
            per_m = (c["qualified"] / (c["tokens"] / 1e6)
                     if c.get("tokens") else None)
            lines.append(f"| {arm} | {c.get('calls', 0)} | "
                         f"{c.get('tokens', 0)} | {c.get('qualified', 0)} | "
                         f"{_fmt(per_m, 2)} |")
    else:
        lines.append("Cost accounting not available for this run.")
    lines.append("")

    # ---- failures
    lines.append("## Failure accounting")
    lines.append("")
    for row in analysis.get("failures", []):
        bits = ", ".join(f"{k}={v}" for k, v in row.items()
                         if k not in ("arm", "candidates"))
        lines.append(f"- Arm {row['arm']}: {row['candidates']} candidates; "
                     + (bits or "no failures"))
    lines.append("")

    # ---- caveats
    lines.append("## Limitations and caveats")
    lines.append("")
    lines.append("- Seed-level experiment: estimates potential, not proof "
                 "that an environment truly requires multiple agents; no "
                 "terminal environments were constructed.")
    lines.append("- Judge scores are model-based; repeats are not independent "
                 "samples and are aggregated per seed.")
    lines.append("- Residual blinding limitations: method guesses from text "
                 "remain possible; documented in the blinding stage.")
    if run_type == "mock":
        lines.append("- **This report was produced with MOCK transport; all "
                     "numbers are synthetic fixtures, not experiment "
                     "results.**")
    if run_type == "smoke":
        lines.append("- Smoke run (2 seeds/arm): pipeline validation only; "
                     "not used for inference or calibration conclusions.")
    if run_type == "pilot":
        lines.append("- Pilot results are calibration material, not "
                     "confirmatory evidence; settings must be frozen and "
                     "researcher-approved before confirmatory runs.")
    lines.append("")
    return "\n".join(lines)


def make_figures(run_dir: str | Path, analysis: dict[str, Any]) -> list[str]:
    """Quality-diversity tradeoff, coverage and collapse figures (PNG)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    out_dir = Path(run_dir) / "analysis" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # Pareto-style: mean quality vs qualified unique clusters
    pq = analysis.get("pareto_points", [])
    if pq:
        fig, ax = plt.subplots(figsize=(5, 4))
        for point in pq:
            ax.scatter(point["mean_quality"], point["qualified_clusters"],
                       label=point["arm"])
            ax.annotate(point["arm"], (point["mean_quality"],
                                       point["qualified_clusters"]))
        ax.set_xlabel("mean blinded quality")
        ax.set_ylabel("quality-qualified unique clusters")
        ax.set_title("quality-diversity tradeoff")
        ax.legend(fontsize=7)
        p = out_dir / "quality_diversity.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(str(p))

    # collapse curve
    collapse = analysis.get("collapse", [])
    if collapse:
        fig, ax = plt.subplots(figsize=(5, 4))
        by_arm: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for row in collapse:
            by_arm[row["arm"]].append((row["selected"], row["unique_clusters"]))
        for arm, pts in sorted(by_arm.items()):
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=arm)
        ax.set_xlabel("successive selected seeds")
        ax.set_ylabel("unique clusters")
        ax.set_title("cluster collapse")
        ax.legend(fontsize=7)
        p = out_dir / "collapse.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(str(p))
    return paths