"""Merge blind mapping only AFTER evaluation; compute slot yield, quality
and coverage analyses, common evaluation-side clustering, collapse curves
and failure accounting.

Outputs (per docs/IMPLEMENTATION.md):
  analysis/seed_metrics.csv, arm_metrics.csv, replicate_metrics.csv,
  comparisons.json, coverage.csv, qualified_coverage.csv, collapse.csv,
  failure_counts.csv
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import clustering, statistics as stats_mod
from .schemas import (CRITERIA, CORE_DIMENSIONS, DEPENDENCY_PATTERNS,
                      aggregate_judge)

EVAL_CLUSTER_THRESHOLD = 0.85  # frozen eval-side near-duplicate threshold


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def load_run(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    data: dict[str, Any] = {"run_dir": run_dir}
    data["manifest"] = json.loads((run_dir / "manifest.json").read_text())
    data["mapping"] = {row["blind_id"]: row for row in
                       _read_jsonl(run_dir / "private" / "blind_mapping.jsonl")}
    data["blind_seeds"] = {row["blind_id"]: row for row in
                           _read_jsonl(run_dir / "blind" / "seeds.jsonl")}
    data["judge"] = _read_jsonl(run_dir / "judge" / "scores.jsonl")
    data["labels"] = _read_jsonl(run_dir / "judge" / "labels.jsonl")
    data["audits"] = _read_jsonl(run_dir / "judge" / "evidence_audit.jsonl")
    arms: dict[str, dict[int, dict]] = defaultdict(dict)
    for arm_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()
                          and p.name in "ABCDE"):
        for rep_dir in sorted(arm_dir.iterdir()):
            if not rep_dir.name.startswith("r"):
                continue
            rep = int(rep_dir.name[1:])
            arms[arm_dir.name][rep] = {
                "candidates": _read_jsonl(rep_dir / "candidates.jsonl"),
                "selection": _read_jsonl(rep_dir / "selection.jsonl"),
                "slots": _read_jsonl(rep_dir / "slots.jsonl"),
            }
    data["arms"] = arms
    return data


def aggregate_seed_observations(data: dict[str, Any],
                                gate: dict[str, Any]) -> list[dict[str, Any]]:
    """One observation per selected seed: judge repeats aggregated, mapping
    merged here (after evaluation), labels attached. Repeats are NOT treated
    as independent samples."""
    judge_by_blind: dict[str, list[dict]] = defaultdict(list)
    for rec in data["judge"]:
        judge_by_blind[rec["blind_id"]].append(rec)
    labels_by_blind = {r["blind_id"]: r for r in data["labels"]}
    audits_by_blind = {r["blind_id"]: r for r in data["audits"]}

    observations: list[dict[str, Any]] = []
    for arm, reps in data["arms"].items():
        for rep, payload in reps.items():
            for sel in payload["selection"]:
                obs_blind = data["mapping_rev"].get(sel["candidate_id"])
                repeats = []
                if obs_blind:
                    for jrec in judge_by_blind.get(obs_blind, []):
                        if jrec.get("status") == "parsed" and jrec.get("parsed"):
                            from .schemas import JudgeScores
                            parsed = dict(jrec["parsed"])
                            if "adjudicated_hard_flags" in jrec:
                                parsed["hard_flags"] = jrec["adjudicated_hard_flags"]
                            repeats.append(JudgeScores.model_validate(parsed))
                agg = aggregate_judge(repeats, gate) if repeats else None
                observations.append({
                    "arm": arm, "replicate": rep,
                    "candidate_id": sel["candidate_id"],
                    "blind_id": obs_blind,
                    "has_judge": bool(repeats),
                    "aggregate": agg,
                    "labels": labels_by_blind.get(obs_blind) if obs_blind else None,
                    "audit": audits_by_blind.get(obs_blind) if obs_blind else None,
                    "generator_tokens": int(
                        (sel.get("usage") or {}).get("total_tokens", 0)),
                })
    return observations


def compute_slot_yield(data: dict[str, Any],
                       observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary outcome: qualified seeds / PLANNED final target slots."""
    obs_by_cand = {(o["arm"], o["replicate"], o["candidate_id"]): o
                   for o in observations}
    yield_table: dict[str, dict[str, Any]] = {}
    for arm, reps in data["arms"].items():
        planned = filled = qualified = judge_missing = unfilled = 0
        for rep, payload in reps.items():
            for slot in payload["slots"]:
                planned += 1
                if slot["status"] == "filled" and slot.get("candidate_id"):
                    filled += 1
                    o = obs_by_cand.get((arm, rep, slot["candidate_id"]))
                    if o is None or not o["has_judge"]:
                        judge_missing += 1
                        slot["outcome"] = "judge_missing"
                    elif o["aggregate"] and o["aggregate"]["qualified"]:
                        qualified += 1
                        slot["outcome"] = "qualified"
                    else:
                        slot["outcome"] = "unqualified"
                else:
                    unfilled += 1
                    slot["outcome"] = "unfilled"
        yield_table[arm] = {
            "planned_slots": planned, "filled": filled,
            "qualified": qualified, "judge_missing": judge_missing,
            "unfilled": unfilled,
            "qualified_yield": qualified / planned if planned else 0.0,
            "fill_rate": filled / planned if planned else 0.0,
        }
    return yield_table


def coverage_tables(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Independent-label coverage on (a) all valid selected seeds and
    (b) quality-qualified seeds, with explicit denominators."""
    def table(subset: list[dict]) -> dict[str, Any]:
        domain_counts: Counter = Counter()
        occ_counts: Counter = Counter()
        dwa_counts: Counter = Counter()
        pattern_counts: Counter = Counter()
        unmapped = 0
        for o in subset:
            lab = o.get("labels") or {}
            if not lab.get("valid") or not lab.get("primary_domain"):
                unmapped += 1
            domains = set(lab.get("participant_domains", []) or [])
            if lab.get("primary_domain"):
                domains.add(lab["primary_domain"])
            for d in domains - {None}:
                domain_counts[d] += 1
            for occ in lab.get("occupations", []) or []:
                occ_counts[occ] += 1
            for d in lab.get("dwa_types", []) or []:
                dwa_counts[d] += 1
            if lab.get("primary_pattern"):
                pattern_counts[lab["primary_pattern"]] += 1
        return {"n_seeds": len(subset), "unmapped": unmapped,
                "domains": dict(domain_counts),
                "occupations": dict(occ_counts),
                "dwas": dict(dwa_counts),
                "patterns": dict(pattern_counts)}
    valid = [o for o in observations if o["has_judge"]]
    qualified = [o for o in valid
                 if o["aggregate"] and o["aggregate"]["qualified"]]
    return {"all_valid": table(valid), "qualified": table(qualified)}


def normalized_entropy(counts: dict[str, int], universe: int) -> float:
    """Fractional-weight normalized entropy over a fixed category universe."""
    if not counts or universe <= 1:
        return 0.0
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            h -= p * math.log(p)
    return h / math.log(min(universe, total)) if total > 1 else 0.0


def eval_side_clustering(data: dict[str, Any],
                         observations: list[dict[str, Any]]) -> dict[str, Any]:
    """One common frozen clustering metric for ALL arms (eval side)."""
    seeds = [data["blind_seeds"][o["blind_id"]]["seed"]
             for o in observations if o.get("blind_id")
             and o["blind_id"] in data["blind_seeds"]]
    valid_obs = [o for o in observations if o.get("blind_id")
                 and o["blind_id"] in data["blind_seeds"]]
    if not seeds:
        return {}
    vec = clustering.TfidfVectorizer()
    embs = vec.fit_transform([clustering.seed_text(s) for s in seeds])
    labels = clustering.greedy_cluster(embs, EVAL_CLUSTER_THRESHOLD)
    for o, lab in zip(valid_obs, labels):
        o["eval_cluster_id"] = f"C{lab:03d}"
    by_arm: dict[str, list[str]] = defaultdict(list)
    for o in valid_obs:
        by_arm[o["arm"]].append(o["eval_cluster_id"])
    # near-duplicate rate: fraction of seeds in clusters with >1 member
    cluster_sizes: Counter = Counter()
    for lab in labels:
        cluster_sizes[lab] += 1
    dup_rate = sum(n for n in cluster_sizes.values() if n > 1) / len(labels)
    return {
        "threshold": EVAL_CLUSTER_THRESHOLD,
        "tfidf_fingerprint": vec.fingerprint(),
        "n_seeds": len(labels),
        "unique_clusters": len(set(labels)),
        "near_duplicate_rate": dup_rate,
        "clusters_by_arm": {arm: {"seeds": len(ids),
                                  "unique_clusters": len(set(ids))}
                            for arm, ids in by_arm.items()},
    }


def collapse_curve(data: dict[str, Any],
                   observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Unique clusters vs successive selected seeds, per arm (pooled reps)."""
    rows: list[dict[str, Any]] = []
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for o in observations:
        if o.get("eval_cluster_id"):
            by_arm[o["arm"]].append(o)
    for arm, obs_list in sorted(by_arm.items()):
        seen_clusters: set[str] = set()
        for i, o in enumerate(sorted(obs_list,
                                     key=lambda x: (x["replicate"],
                                                    x["candidate_id"])), 1):
            seen_clusters.add(o["eval_cluster_id"])
            rows.append({"arm": arm, "selected": i,
                         "unique_clusters": len(seen_clusters)})
    return rows


def failure_counts(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict] = []
    for arm, reps in data["arms"].items():
        codes: Counter = Counter()
        n_candidates = 0
        for rep, payload in reps.items():
            for cand in payload["candidates"]:
                n_candidates += 1
                for code in cand.get("failure_codes", []) or []:
                    codes[code.split(":")[0]] += 1
        rows.append({"arm": arm, "candidates": n_candidates,
                     **{k: v for k, v in sorted(codes.items())}})
    return rows


def run_analysis(run_dir: str | Path, gate: dict[str, Any],
                 write: bool = True) -> dict[str, Any]:
    data = load_run(run_dir)
    # reverse mapping candidate_id -> blind_id (private, local only)
    data["mapping_rev"] = {row["candidate_id"]: row["blind_id"]
                           for row in data["mapping"].values()}
    observations = aggregate_seed_observations(data, gate)
    yield_table = compute_slot_yield(data, observations)
    coverage = coverage_tables(observations)
    clustering_info = eval_side_clustering(data, observations)
    collapse = collapse_curve(data, observations)
    failures = failure_counts(data)
    comparisons = stats_mod.primary_comparisons(yield_table)

    if write:
        analysis = Path(run_dir) / "analysis"
        analysis.mkdir(parents=True, exist_ok=True)
        # persist terminal slot outcomes so downstream stages (bootstrap,
        # reporting) never read stale outcomes
        for arm, reps in data["arms"].items():
            for rep, payload in reps.items():
                slots_path = Path(run_dir) / arm / f"r{rep}" / "slots.jsonl"
                if slots_path.exists():
                    with open(slots_path, "w", encoding="utf-8") as fh:
                        for slot in payload["slots"]:
                            fh.write(json.dumps(slot, ensure_ascii=False) + "\n")
        _write_csv(analysis / "seed_metrics.csv", observations)
        _write_csv(analysis / "arm_metrics.csv", [
            {"arm": arm, **metrics} for arm, metrics in yield_table.items()])
        _write_csv(analysis / "failure_counts.csv", failures)
        _write_csv(analysis / "collapse.csv", collapse)
        _write_json(analysis / "comparisons.json",
                    {"yield": yield_table, "comparisons": comparisons,
                     "clustering": clustering_info})
        for name, key in (("coverage.csv", "all_valid"),
                          ("qualified_coverage.csv", "qualified")):
            rows = []
            for arm in sorted(data["arms"]):
                arm_cov = {a: c for a, c in
                           _coverage_by_arm(observations, arm).items()}
                rows.append({"arm": arm, **arm_cov.get(key, {})})
            _write_csv(analysis / name, rows)
        (analysis / "figures").mkdir(exist_ok=True)
    return {"observations": observations, "yield": yield_table,
            "coverage": coverage, "clustering": clustering_info,
            "collapse": collapse, "failures": failures,
            "comparisons": comparisons}


def _coverage_by_arm(observations: list[dict], arm: str) -> dict:
    subset = [o for o in observations if o["arm"] == arm and o["has_judge"]]
    qualified = [o for o in subset if o["aggregate"] and o["aggregate"]["qualified"]]
    return {"all_valid": _single_coverage(subset),
            "qualified": _single_coverage(qualified)}


def _single_coverage(subset: list[dict]) -> dict:
    domain_counts: Counter = Counter()
    pattern_counts: Counter = Counter()
    unmapped = 0
    for o in subset:
        lab = o.get("labels") or {}
        if not lab.get("valid") or not lab.get("primary_domain"):
            unmapped += 1
        if lab.get("primary_domain"):
            domain_counts[lab["primary_domain"]] += 1
        if lab.get("primary_pattern"):
            pattern_counts[lab["primary_pattern"]] += 1
    return {"n": len(subset), "unmapped": unmapped,
            "domains": dict(domain_counts), "patterns": dict(pattern_counts)}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))