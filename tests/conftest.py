"""Shared offline fixtures. No network is ever used in tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from seedbench.config import ExperimentConfig  # noqa: E402
from seedbench.mock_data import mock_seed  # noqa: E402


@pytest.fixture
def valid_seed_body() -> dict:
    return mock_seed(0)


@pytest.fixture
def seed_batch(n: int = 3) -> list[dict]:
    return [mock_seed(i) for i in range(n)]


def make_config(tmp_path: Path, **overrides) -> ExperimentConfig:
    import os
    os.environ.setdefault("GENERATOR_BASE_URL", "http://gen.invalid")
    os.environ.setdefault("GENERATOR_MODEL", "mock-generator")
    os.environ.setdefault("JUDGE_BASE_URL", "http://judge.invalid")
    os.environ.setdefault("JUDGE_MODEL", "mock-judge")
    data = {
        "experiment_id": "test_exp",
        "replicates": 1,
        "seeds_per_method_per_replicate": 2,
        "batch_size": 2,
        "candidate_multiplier": 2,
        "random_seeds": [11],
        "generator_temperature": 0.7,
        "judge_temperature": 0.0,
        "judge_repeats": 1,
        "max_seed_words": 300,
    }
    data.update(overrides)
    if len(data["random_seeds"]) < data["replicates"]:
        data["random_seeds"] = list(
            range(11, 11 + data["replicates"]))
    return ExperimentConfig.from_dict(data)


@pytest.fixture
def base_config(tmp_path):
    return make_config(tmp_path)