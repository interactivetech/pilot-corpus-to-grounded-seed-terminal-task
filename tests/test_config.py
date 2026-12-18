"""test_config: env override, refused unknown model / confirmatory null cap,
endpoint normalization and secret redaction."""
from __future__ import annotations

import pytest

from conftest import make_config
from seedbench.config import ConfigError, ExperimentConfig


def test_env_override_and_endpoint_normalization(monkeypatch):
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://gen.example:8001")
    monkeypatch.setenv("GENERATOR_MODEL", "qwen4")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://judge.example:8000/v1/")
    monkeypatch.setenv("JUDGE_MODEL", "judge-model")
    cfg = ExperimentConfig.from_dict({"experiment_id": "x", "replicates": 1,
                                      "seeds_per_method_per_replicate": 1,
                                      "batch_size": 1, "random_seeds": [1]})
    assert cfg.generator.base_url == "http://gen.example:8001/v1"
    assert cfg.judge.base_url == "http://judge.example:8000/v1"


def test_missing_model_refused(monkeypatch):
    monkeypatch.delenv("GENERATOR_MODEL", raising=False)
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://gen.invalid")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://judge.invalid")
    monkeypatch.setenv("JUDGE_MODEL", "j")
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict({"experiment_id": "x", "replicates": 1,
                                    "seeds_per_method_per_replicate": 1,
                                    "batch_size": 1, "random_seeds": [1]})


def test_confirmatory_null_cap_refused(monkeypatch):
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://gen.invalid")
    monkeypatch.setenv("GENERATOR_MODEL", "g1")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://judge.invalid")
    monkeypatch.setenv("JUDGE_MODEL", "j1")
    with pytest.raises(ConfigError, match="token cap"):
        ExperimentConfig.from_dict({
            "experiment_id": "x", "replicates": 1,
            "seeds_per_method_per_replicate": 1, "batch_size": 1,
            "random_seeds": [1], "confirmatory": True,
            "max_generation_tokens_per_method_per_replicate": None})


def test_identical_generator_judge_refused(monkeypatch):
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://same.invalid/v1")
    monkeypatch.setenv("GENERATOR_MODEL", "same-model")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://same.invalid/v1")
    monkeypatch.setenv("JUDGE_MODEL", "same-model")
    with pytest.raises(ConfigError, match="distinct"):
        ExperimentConfig.from_dict({"experiment_id": "x", "replicates": 1,
                                    "seeds_per_method_per_replicate": 1,
                                    "batch_size": 1, "random_seeds": [1]})


def test_secret_redaction(monkeypatch):
    monkeypatch.setenv("GENERATOR_BASE_URL", "http://gen.invalid")
    monkeypatch.setenv("GENERATOR_MODEL", "g")
    monkeypatch.setenv("GENERATOR_API_KEY", "supersecret")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://judge.invalid")
    monkeypatch.setenv("JUDGE_MODEL", "j")
    cfg = ExperimentConfig.from_dict({"experiment_id": "x", "replicates": 1,
                                      "seeds_per_method_per_replicate": 1,
                                      "batch_size": 1, "random_seeds": [1]})
    snap = cfg.frozen_snapshot()
    assert "supersecret" not in str(snap)
    assert snap["generator"]["api_key"] == "<redacted>"
    assert "supersecret" not in repr(cfg)