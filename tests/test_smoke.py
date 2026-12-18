"""test_smoke: fixture-only E vs A-D end-to-end with fake predetermined
scores (explicit mock), all output files readable and report not mistaken
for genuine results."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from seedbench import cli, ingest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def processed_corpus():
    path = REPO_ROOT / "data" / "processed" / "corpus_tasks.jsonl"
    if not path.exists():
        ingest.build_corpus(write=True)
    assert path.exists()
    return path


@pytest.fixture
def mock_run(tmp_path, processed_corpus, monkeypatch):
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://gen.invalid/v1")
    monkeypatch.setenv("GENERATOR_MODEL", "mock-generator")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://judge.invalid/v1")
    monkeypatch.setenv("JUDGE_MODEL", "mock-judge")
    monkeypatch.delenv("GENERATOR_API_KEY", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    config_path = tmp_path / "mock_smoke.yaml"
    config_path.write_text(
        "experiment_id: exp1_mocksmoke\n"
        "methods: [A, B, C, D, E]\n"
        "replicates: 1\n"
        "seeds_per_method_per_replicate: 2\n"
        "batch_size: 5\n"
        "candidate_multiplier: 3\n"
        "random_seeds: [101]\n"
        "generator_temperature: 0.7\n"
        "judge_temperature: 0.0\n"
        "judge_repeats: 2\n"
        "max_seed_words: 300\n"
        "confirmatory: false\n"
    )
    run_dir = REPO_ROOT / "runs" / "exp1_mocksmoke_smoke"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    rc = cli.main(["run", "--config", str(config_path), "--mock", "--smoke"])
    yield rc, run_dir
    shutil.rmtree(run_dir, ignore_errors=True)


def test_smoke_runs_and_files_readable(mock_run):
    rc, run_dir = mock_run
    assert rc == 0, "mock smoke run failed"
    expected = [
        "manifest.json", "source_manifest.json", "frozen_config.yaml",
        "prompt_hashes.json", "stage_status.json", "usage.jsonl",
        "blind/seeds.jsonl", "private/blind_mapping.jsonl",
        "judge/raw.jsonl", "judge/scores.jsonl", "judge/labels.jsonl",
        "judge/evidence_audit.jsonl",
        "analysis/seed_metrics.csv", "analysis/arm_metrics.csv",
        "analysis/replicate_metrics.csv", "analysis/comparisons.json",
        "analysis/coverage.csv", "analysis/qualified_coverage.csv",
        "analysis/collapse.csv", "analysis/failure_counts.csv",
        "analysis/report.md",
    ]
    for rel in expected:
        path = run_dir / rel
        assert path.exists(), f"missing output file: {rel}"
        assert path.stat().st_size > 0 or rel.endswith(".gitkeep"), rel
    # every arm produced candidates and slots
    for arm in "ABCDE":
        cands = (run_dir / arm / "r1" / "candidates.jsonl").read_text()
        slots = (run_dir / arm / "r1" / "slots.jsonl").read_text()
        assert cands.strip(), f"arm {arm} produced no candidates"
        assert len(slots.strip().splitlines()) == 2


def test_report_is_explicitly_mock(mock_run):
    _, run_dir = mock_run
    report = (run_dir / "analysis" / "report.md").read_text()
    assert "MOCK" in report
    assert "not experiment results" in report or "synthetic" in report.lower()
    assert (run_dir / "RUN_TYPE").read_text().strip() == "mock"


def test_no_judge_feedback_into_generation(mock_run):
    _, run_dir = mock_run
    # generation artifacts contain no judge scores; judge records carry no
    # generation-arm decisions beyond the blind mapping
    for arm in "ABCDE":
        cands = [json.loads(line) for line in
                 (run_dir / arm / "r1" / "candidates.jsonl").read_text()
                 .splitlines() if line.strip()]
        for c in cands:
            assert "judge" not in json.dumps(c.get("failure_codes", []))
    mapping = [json.loads(line) for line in
               (run_dir / "private" / "blind_mapping.jsonl").read_text()
               .splitlines() if line.strip()]
    assert len({m["blind_id"] for m in mapping}) == len(mapping)

def test_paired_and_fixed_pool_studies(mock_run, tmp_path):
    rc, run_dir = mock_run
    assert rc == 0
    config = tmp_path / "mock_smoke.yaml"
    for study in ("1a", "1b"):
        out = tmp_path / study
        args = ["experiment-" + study, "--config", str(config),
                "--source-run", str(run_dir), "--output", str(out),
                "--limit-per-replicate", "2", "--slots", "1", "--mock"]
        assert cli.main(args) == 0
        frozen = json.loads((out / "selection_freeze.json").read_text())
        assert len(frozen["decisions"]) == (4 if study == "1a" else 6)
        assert (out / "judgments.json").exists()
        assert "MOCK" in (out / "report.html").read_text()
        assert (out / "seed_metrics.csv").exists()
        assert cli.main(args + ["--resume"]) == 0
        assert frozen == json.loads((out / "selection_freeze.json").read_text())
