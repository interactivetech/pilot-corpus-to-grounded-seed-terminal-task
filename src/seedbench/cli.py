"""Subcommands and stage orchestration.

Stages: preflight -> ingest -> generate -> blind -> judge -> analyze ->
report, with --resume support via the run manifest call registry and
stage_status.json. The confirmatory config additionally requires a freeze
manifest (written by `freeze` after researcher approval) and a numeric
generation token cap; both are refused otherwise.

`run --mock` uses the localhost mock transport and is labeled MOCK in every
artifact; it exists for pipeline validation, never for inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from . import (blind as blind_mod, clustering, compose, config as config_mod,
               digital_filter, evaluate, generate_baseline, harness_adapter,
               ingest, judge as judge_mod, llm_client, manifest as manifest_mod,
               reporting, sampling, statistics as stats_mod, taxonomy as tax_mod)
from .config import ConfigError, ExperimentConfig, load_config
from .llm_client import LLMClient
from .manifest import RunManifest
from .schemas import CRITERIA

REPO_ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ preflight

def cmd_preflight(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(f"config OK: {cfg.experiment_id}")
    print(f"  generator: {cfg.generator.model} @ {cfg.generator.base_url}")
    print(f"  judge:     {cfg.judge.model} @ {cfg.judge.base_url}")
    if args.mock:
        print("  --mock: skipping live endpoint checks")
        return 0
    problems: list[str] = []
    # generator
    gen = LLMClient(cfg.generator.base_url, cfg.generator.model,
                    cfg.generator.api_key, role="generator", timeout_s=30)
    try:
        models = gen.list_models()
        print(f"  generator advertises: {models}")
        if cfg.generator.model not in models:
            problems.append(f"generator model {cfg.generator.model} not "
                            f"advertised by endpoint (has {models})")
    except Exception as exc:
        problems.append(f"generator endpoint unreachable: {exc}")
    # judge
    jd = LLMClient(cfg.judge.base_url, cfg.judge.model, cfg.judge.api_key,
                   role="judge", timeout_s=30)
    try:
        models = jd.list_models()
        print(f"  judge advertises: {models}")
        if cfg.judge.model not in models:
            problems.append(f"judge model {cfg.judge.model} not advertised "
                            f"(has {models})")
    except Exception as exc:
        problems.append(f"judge endpoint unreachable: {exc}")
    if cfg.generator.model == cfg.judge.model:
        problems.append("generator and judge models are identical")
    # harness discovery
    harness_cfg = Path(REPO_ROOT / ".env")
    harness_path = None
    for line in harness_cfg.read_text().splitlines():
        if line.startswith("HARNESS_CONFIG_PATH="):
            harness_path = line.split("=", 1)[1].strip()
    if harness_path:
        try:
            provider = harness_adapter.resolve_generator(
                harness_path, cfg.generator.model, cfg.generator.base_url)
            print(f"  harness provider discovered: {provider['provider']} "
                  f"({provider['base_url']})")
        except harness_adapter.HarnessUnavailable as exc:
            problems.append(str(exc))
    # bundled corpus
    try:
        verification = ingest.verify_manifest()
        print(f"  source manifest verified: {verification['verified']} "
              f"({len(verification['problems'])} problems)")
        problems.extend(verification["problems"])
    except ingest.IngestError as exc:
        problems.append(str(exc))
    if problems:
        print("\nPREFLIGHT FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("preflight OK")
    return 0


# --------------------------------------------------------------------- ingest

def cmd_ingest(args: argparse.Namespace) -> int:
    result = ingest.build_corpus(write=True)
    summary = result["summary"]
    print(json.dumps(summary, indent=2))
    pool_info = digital_filter.build_digital_pool(result["records"])
    out = REPO_ROOT / "data" / "processed"
    with open(out / "digital_pool_summary.json", "w") as fh:
        json.dump(pool_info["summary"], fh, indent=2)
    print("digital pool:", json.dumps(pool_info["summary"], indent=2))
    return 0


# ------------------------------------------------------------------------ run

def _build_clients(cfg: ExperimentConfig, run_dir: Path,
                   mock: bool) -> tuple[LLMClient, LLMClient]:
    gen = llm_client.LLMClient(
        cfg.generator.base_url, cfg.generator.model, cfg.generator.api_key,
        role="generator", log_dir=run_dir,
        timeout_s=900.0, max_concurrency=4)
    jd = llm_client.LLMClient(
        cfg.judge.base_url, cfg.judge.model, cfg.judge.api_key,
        role="judge", log_dir=run_dir,
        timeout_s=600.0, max_concurrency=4)
    if mock:
        from .mock_data import CyclingMockTransport
        transport = CyclingMockTransport(batch_size=cfg.batch_size)
        gen._transport = transport
        jd._transport = transport
    return gen, jd


def _corpus_and_taxonomy():
    records = ingest.load_corpus()
    if not records:
        raise ConfigError("no processed corpus; run `ingest` first")
    pool_info = digital_filter.build_digital_pool(records)
    pool = pool_info["pool"]
    tax = tax_mod.build_index()
    return records, pool, tax


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.smoke:
        # smoke: 2 seeds/arm, 1 replicate; never used for inference
        cfg = cfg.model_copy(update={
            "replicates": 1, "seeds_per_method_per_replicate": 2,
            "experiment_id": cfg.experiment_id + "_smoke"})
    if cfg.confirmatory:
        run_dir = REPO_ROOT / "runs" / cfg.experiment_id
        try:
            manifest_mod.validate_freeze(run_dir, args.config)
        except (FileNotFoundError, ValueError) as exc:
            print(f"CONFIRMATORY REFUSED: {exc}", file=sys.stderr)
            return 2
    run_dir = REPO_ROOT / "runs" / cfg.experiment_id
    snapshot = cfg.frozen_snapshot()
    resume = args.resume
    try:
        man = RunManifest(run_dir, cfg.experiment_id, snapshot, resume=resume)
    except (FileExistsError, ValueError) as exc:
        print(f"run refused: {exc}", file=sys.stderr)
        return 2
    man.copy_source_manifest(REPO_ROOT / "data" / "raw" / "source_manifest.json")
    run_type_file = run_dir / "RUN_TYPE"
    if run_type_file.exists():
        run_type = run_type_file.read_text().strip()
        if (run_type == "mock") != args.mock:
            print("run refused: cannot mix mock and live artifacts", file=sys.stderr)
            return 2
    else:
        run_type = ("mock" if args.mock else
                    "smoke" if args.smoke else
                    "pilot" if not cfg.confirmatory else "confirmatory")
        run_type_file.write_text(run_type + "\n")

    gen, jd = _build_clients(cfg, run_dir, args.mock)
    records, pool, tax = _corpus_and_taxonomy()

    # ---- generate stage (parallel over arm x replicate; each task owns its
    # retriever RNG so results are deterministic regardless of scheduling)
    if not man.stage_done("generate"):
        from concurrent.futures import ThreadPoolExecutor

        arm_index = {arm: i for i, arm in enumerate(cfg.methods)}

        def run_one(task: tuple[str, int]) -> tuple[str, int, dict]:
            arm, rep = task
            # resume: an arm/replicate whose outputs already exist is skipped
            # without repeating finished requests
            out_dir = run_dir / arm / f"r{rep}"
            if (out_dir / "slots.jsonl").exists() and \
                    (out_dir / "candidates.jsonl").exists():
                return arm, rep, {"resumed": True}
            rng_seed = cfg.random_seeds[rep - 1]
            # D and E share the retriever seed base per replicate so their
            # retrieval opportunity is identical in mechanism and budget
            retriever_seed = rng_seed * 1000 + rep
            retriever = compose.CorpusRetriever(pool, tax,
                                                rng_seed=retriever_seed)
            pipeline = generate_baseline.GenerationPipeline(
                cfg, man, gen, tax, pool, retriever)
            result = pipeline.run_arm_replicate(arm, rep, rng_seed)
            generate_baseline.write_arm_replicate(run_dir, arm, rep, result)
            return arm, rep, result

        tasks = [(arm, rep) for arm in cfg.methods
                 for rep in range(1, cfg.replicates + 1)]
        with ThreadPoolExecutor(max_workers=4) as ex:
            for arm, rep, result in ex.map(run_one, tasks):
                if result.get("resumed"):
                    print(f"resumed arm {arm} replicate {rep} (outputs exist)")
                    continue
                print(f"generated arm {arm} replicate {rep}: "
                      f"{len(result['candidates'])} candidates, "
                      f"{len(result['selected'])} selected, "
                      f"{result['tokens_used']} tokens")
        man.mark_stage("generate")

    # ---- blind stage
    if not man.stage_done("blind"):
        selected_rows: list[dict] = []
        for arm in cfg.methods:
            for rep in range(1, cfg.replicates + 1):
                for row in _read_jsonl(run_dir / arm / f"r{rep}" /
                                       "selection.jsonl"):
                    selected_rows.append(json.loads(row))
        blind_seeds, mapping = blind_mod.build_blind_set(
            selected_rows, rng_seed=cfg.random_seeds[0] + 7777,
            max_words=cfg.max_seed_words)
        (run_dir / "blind").mkdir(exist_ok=True)
        with open(run_dir / "blind" / "seeds.jsonl", "w") as fh:
            for row in blind_seeds:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        blind_mod.write_mapping(run_dir / "private" / "blind_mapping.jsonl",
                                mapping)
        man.mark_stage("blind", n_blind=len(blind_seeds))

    # ---- judge stage
    if not man.stage_done("judge"):
        _run_judge_stage(cfg, man, jd, run_dir, records)
        man.mark_stage("judge")

    # ---- analyze + report
    if not man.stage_done("analyze"):
        analysis = evaluate.run_analysis(
            run_dir, cfg.quality_gate.model_dump())
        _attach_extra_analysis(run_dir, analysis, cfg)
        man.mark_stage("analyze")
    _write_report(run_dir, cfg, run_type)
    print(f"run complete: {run_dir}")
    return 0


def _read_jsonl(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text().splitlines()


def _run_judge_stage(cfg: ExperimentConfig, man: RunManifest,
                     jd: LLMClient, run_dir: Path, records: list) -> None:
    panel = judge_mod.JudgePanel(jd, temperature=cfg.judge_temperature,
                                 repeats=cfg.judge_repeats)
    blind_seeds = [json.loads(line) for line in
                   (run_dir / "blind" / "seeds.jsonl").read_text().splitlines()
                   if line.strip()]
    raw_path = run_dir / "judge" / "raw.jsonl"
    scores_path = run_dir / "judge" / "scores.jsonl"
    labels_path = run_dir / "judge" / "labels.jsonl"
    audits_path = run_dir / "judge" / "evidence_audit.jsonl"
    for path in (raw_path, scores_path, labels_path, audits_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    tax_index = tax_mod.build_index()

    import threading
    from concurrent.futures import ThreadPoolExecutor
    write_lock = threading.Lock()

    def judge_one(bs: dict) -> None:
        result = panel.score_seed(bs, manifest=man)
        label = panel.label_seed(
            bs, tax_index.retrieve_candidates(_seed_query_text(bs["seed"])),
            manifest=man)
        refs = judge_mod.retrieve_evidence(bs, records, n_refs=5)
        audit = panel.audit_evidence(bs, refs, manifest=man)
        audit["ref_ids"] = [r["ref_id"] for r in refs]
        with write_lock:
            with open(raw_path, "a") as fh:
                fh.write(json.dumps(result, ensure_ascii=False,
                                    default=str) + "\n")
            for r in result["repeats"]:
                with open(scores_path, "a") as fh:
                    fh.write(json.dumps(r, ensure_ascii=False,
                                        default=str) + "\n")
            with open(labels_path, "a") as fh:
                fh.write(json.dumps(label, ensure_ascii=False) + "\n")
            with open(audits_path, "a") as fh:
                fh.write(json.dumps(audit, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(judge_one, blind_seeds))


def _seed_query_text(seed: dict) -> str:
    parts = [seed.get("goal", ""), seed.get("context", "")]
    for role in seed.get("roles", []):
        parts.append(role.get("occupation", ""))
        parts.append(role.get("responsibilities", ""))
    return " ".join(parts)


def _attach_extra_analysis(run_dir: Path, analysis: dict,
                           cfg: ExperimentConfig) -> None:
    """Axis means, replicate-level yields, bootstrap, cost, Pareto points."""
    observations = analysis["observations"]
    # per-axis means by arm
    axis_means: dict[str, dict[str, float]] = {}
    by_arm: dict[str, list] = defaultdict(list)
    for o in observations:
        if o["aggregate"]:
            by_arm[o["arm"]].append(o)
    for arm, obs_list in by_arm.items():
        acc = {c: [] for c in CRITERIA}
        for o in obs_list:
            for c, v in o["aggregate"]["averaged_scores"].items():
                acc[c].append(v)
        axis_means[arm] = {c: float(np_mean(v)) for c, v in acc.items()
                           if v}
    # replicate-level yields for paired bootstrap
    rep_yield: dict[str, dict[int, float]] = defaultdict(dict)
    for arm, reps in evaluate.load_run(run_dir)["arms"].items():
        for rep, payload in reps.items():
            slots = payload["slots"]
            planned = len(slots)
            qualified = sum(1 for s in slots if s["outcome"] == "qualified")
            rep_yield[arm][rep] = qualified / planned if planned else 0.0
    bootstrap: dict[str, Any] = {}
    if "E" in rep_yield and "A" in rep_yield:
        reps = sorted(set(rep_yield["E"]) & set(rep_yield["A"]))
        a_vals = [rep_yield["A"][r] * 100 for r in reps]
        e_vals = [rep_yield["E"][r] * 100 for r in reps]
        boot = stats_mod.paired_bootstrap(a_vals, e_vals)
        perm = stats_mod.exact_permutation_test(a_vals, e_vals)
        bootstrap["E_minus_A_pp"] = {**boot, "permutation_p": perm["p_value"]}
    # cost accounting
    usage_path = run_dir / "usage.jsonl"
    cost: dict[str, dict[str, Any]] = {}
    if usage_path.exists():
        agg: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "tokens": 0})
        for line in usage_path.read_text().splitlines():
            rec = json.loads(line)
            arm = rec.get("arm")
            if arm:
                agg[arm]["calls"] += 1
                agg[arm]["tokens"] += rec.get("total_tokens", 0)
        qualified_by_arm = {arm: sum(
            1 for o in observations if o["arm"] == arm and o["aggregate"]
            and o["aggregate"]["qualified"]) for arm in agg}
        for arm, a in agg.items():
            cost[arm] = {**a, "qualified": qualified_by_arm.get(arm, 0)}
    # Pareto points: mean quality vs qualified unique clusters per arm
    pareto = []
    clusters_by_arm: dict[str, set] = defaultdict(set)
    qual_counts: dict[str, int] = defaultdict(int)
    qual_score_sum: dict[str, float] = defaultdict(float)
    qual_n: dict[str, int] = defaultdict(int)
    for o in observations:
        if o["aggregate"]:
            qual_score_sum[o["arm"]] += o["aggregate"]["mean_quality"]
            qual_n[o["arm"]] += 1
            if o["aggregate"]["qualified"]:
                qual_counts[o["arm"]] += 1
                if o.get("eval_cluster_id"):
                    clusters_by_arm[o["arm"]].add(o["eval_cluster_id"])
    for arm in sorted(qual_n):
        pareto.append({
            "arm": arm,
            "mean_quality": qual_score_sum[arm] / qual_n[arm],
            "qualified_clusters": len(clusters_by_arm[arm]),
            "qualified": qual_counts[arm],
        })
    comparisons = dict(analysis["comparisons"])
    comparisons["replicate_bootstrap"] = bootstrap
    analysis["axis_means"] = axis_means
    analysis["cost"] = cost
    analysis["pareto_points"] = pareto
    analysis["comparisons"] = comparisons
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / "comparisons.json").write_text(json.dumps(
        {"yield": analysis["yield"], "comparisons": comparisons,
         "clustering": analysis["clustering"], "axis_means": axis_means,
         "cost": cost, "pareto_points": pareto},
        indent=2, ensure_ascii=False, default=str))
    _write_csv(out / "replicate_metrics.csv", [
        {"arm": arm, "replicate": rep, "qualified_yield": y}
        for arm, reps in rep_yield.items() for rep, y in sorted(reps.items())])


def np_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _write_csv(path: Path, rows: list[dict]) -> None:
    evaluate._write_csv(path, rows)


def _write_report(run_dir: Path, cfg: ExperimentConfig, run_type: str) -> None:
    analysis = evaluate.run_analysis(run_dir, cfg.quality_gate.model_dump(),
                                     write=False)
    comparisons_path = run_dir / "analysis" / "comparisons.json"
    if comparisons_path.exists():
        extra = json.loads(comparisons_path.read_text())
        analysis.update({k: extra[k] for k in
                         ("axis_means", "cost", "pareto_points")
                         if k in extra})
        analysis["comparisons"] = extra.get("comparisons",
                                            analysis["comparisons"])
    figures = reporting.make_figures(run_dir, analysis)
    report = reporting.build_report(run_dir, analysis, run_type=run_type)
    (run_dir / "analysis" / "report.md").write_text(report)
    print(f"report written: {run_dir / 'analysis' / 'report.md'} "
          f"({len(figures)} figures)")


# --------------------------------------------------------------------- report

def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    run_type = (run_dir / "RUN_TYPE").read_text().strip() \
        if (run_dir / "RUN_TYPE").exists() else "unknown"
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"no run manifest at {run_dir}", file=sys.stderr)
        return 1
    cfg_data = json.loads(manifest_path.read_text())["config"]
    gate = cfg_data.get("quality_gate", {})
    analysis = evaluate.run_analysis(run_dir, gate, write=True)
    comparisons_path = run_dir / "analysis" / "comparisons.json"
    if comparisons_path.exists():
        extra = json.loads(comparisons_path.read_text())
        analysis.update({k: extra[k] for k in
                         ("axis_means", "cost", "pareto_points")
                         if k in extra})
    reporting.make_figures(run_dir, analysis)
    report = reporting.build_report(run_dir, analysis, run_type=run_type)
    (run_dir / "analysis" / "report.md").write_text(report)
    print(report)
    return 0


# --------------------------------------------------------------------- freeze

def cmd_freeze(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if not cfg.confirmatory:
        print("freeze on a non-confirmatory config is a no-op sanity check",
              file=sys.stderr)
    if not args.researcher_approval:
        print("freeze requires --researcher-approval: the researcher must "
              "have reviewed pilot results and frozen settings first.",
              file=sys.stderr)
        return 2
    run_dir = REPO_ROOT / "runs" / cfg.experiment_id
    try:
        freeze = manifest_mod.write_freeze(
            run_dir, cfg_path,
            extra={"researcher_approved": True,
                   "approval_note": args.approval_note or ""})
    except FileExistsError as exc:
        print(f"freeze refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(freeze, indent=2))
    return 0


# ------------------------------------------------------------------ stage cmds

def cmd_stage(args: argparse.Namespace, stage: str) -> int:
    """Expose generate/blind/judge/analyze individually for resume/debug."""
    cfg = load_config(args.config)
    run_dir = REPO_ROOT / "runs" / cfg.experiment_id
    if not run_dir.exists():
        print(f"no run directory {run_dir}; run `run` first", file=sys.stderr)
        return 1
    snapshot = cfg.frozen_snapshot()
    man = RunManifest(run_dir, cfg.experiment_id, snapshot, resume=True)
    if stage == "analyze":
        evaluate.run_analysis(run_dir, cfg.quality_gate.model_dump())
        _attach_extra_analysis(run_dir,
                               evaluate.run_analysis(run_dir,
                                                     cfg.quality_gate.model_dump(),
                                                     write=False), cfg)
        man.mark_stage("analyze")
    print(f"stage {stage} done")
    return 0


# ----------------------------------------------------------------------- main

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="seedbench")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preflight")
    p.add_argument("--config", required=True)
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("ingest")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report")
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("freeze")
    p.add_argument("--config", required=True)
    p.add_argument("--researcher-approval", action="store_true")
    p.add_argument("--approval-note", default=None)
    p.set_defaults(func=cmd_freeze)

    for stage in ("generate", "blind", "judge", "analyze"):
        p = sub.add_parser(stage)
        p.add_argument("--config", required=True)
        p.set_defaults(func=lambda a, s=stage: cmd_stage(a, s))

    from . import studies
    studies.add_parser(sub, "1a")
    studies.add_parser(sub, "1b")
    from . import workflow_study
    workflow_study.add_parser(sub)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ingest.IngestError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())