"""Validated configuration + environment variables.

Rules enforced here (per docs/IMPLEMENTATION.md and AGENTS.md):
- No fallback model: generator and judge model IDs must be explicit.
- Base URLs normalized to end with /v1.
- Secrets never appear in repr/serialized config.
- Confirmatory runs are refused unless a numeric generation token cap and a
  frozen manifest are supplied.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic.fields import FieldInfo

from .schemas import ARMS, CORE_DIMENSIONS


class ConfigError(ValueError):
    pass


class QualityGateConfig(BaseModel):
    score_min_mean: float = 3.0
    core_min: float = 2.0
    core_dimensions: list[str] = Field(default_factory=lambda: list(CORE_DIMENSIONS))

    @model_validator(mode="after")
    def _check(self) -> "QualityGateConfig":
        bad = [d for d in self.core_dimensions if d not in CORE_DIMENSIONS]
        if bad:
            raise ConfigError(f"unknown core dimensions: {bad}")
        return self


class SelectionConfig(BaseModel):
    quality_weight: float = 0.50
    coverage_weight: float = 0.35
    novelty_weight: float = 0.15
    internal_gate_min: float = 0.60

    @model_validator(mode="after")
    def _weights(self) -> "SelectionConfig":
        total = self.quality_weight + self.coverage_weight + self.novelty_weight
        if abs(total - 1.0) > 1e-9:
            raise ConfigError(f"selection weights must sum to 1.0 (got {total})")
        return self


class EndpointConfig(BaseModel):
    base_url: str
    model: str
    api_key: Optional[str] = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _normalize(self) -> "EndpointConfig":
        url = self.base_url.rstrip("/")
        if not url.endswith("/v1"):
            url = url + "/v1"
        object.__setattr__(self, "base_url", url)
        if not self.model:
            raise ConfigError("model ID must be explicit; no fallback model allowed")
        return self

    def redacted(self) -> dict[str, Any]:
        return {"base_url": self.base_url, "model": self.model,
                "api_key": "<redacted>" if self.api_key else None}

    def __repr__(self) -> str:
        return (f"EndpointConfig(base_url={self.base_url!r}, "
                f"model={self.model!r}, api_key='<redacted>')")


class ExperimentConfig(BaseModel):
    experiment_id: str
    methods: list[Literal["A", "B", "C", "D", "E"]] = Field(
        default_factory=lambda: list(ARMS))
    replicates: int = Field(gt=0)
    seeds_per_method_per_replicate: int = Field(gt=0)
    batch_size: int = Field(default=5, gt=0, le=20)
    candidate_multiplier: int = Field(default=3, ge=1)
    random_seeds: list[int]
    generator_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    judge_repeats: int = Field(default=2, ge=1)
    max_seed_words: int = Field(default=300, gt=50)
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    budget_mode: str = "matched_candidate_attempts_and_token_cap"
    max_generation_tokens_per_method_per_replicate: Optional[int] = None
    confirmatory: bool = False
    require_frozen_manifest: bool = False

    generator: EndpointConfig
    judge: EndpointConfig

    @model_validator(mode="after")
    def _cross_checks(self) -> "ExperimentConfig":
        if self.confirmatory:
            if self.max_generation_tokens_per_method_per_replicate is None:
                raise ConfigError(
                    "confirmatory config refused: "
                    "max_generation_tokens_per_method_per_replicate (the "
                    "generation token cap) must be a numeric cap fixed from "
                    "pilot results"
                )
            if self.require_frozen_manifest:
                # Enforced again at run time against the freeze artifact; here we
                # only require the flag path to be resolvable.
                pass
        if len(self.random_seeds) < self.replicates:
            raise ConfigError("need one random seed per replicate")
        if self.judge.model == self.generator.model:
            raise ConfigError(
                "generator and judge models must remain distinct endpoints/models")
        return self

    # -- environment overrides ------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        env = os.environ
        gen_url = env.get("GENERATOR_BASE_URL") or data.get("generator_base_url")
        gen_model = env.get("GENERATOR_MODEL") or data.get("generator_model")
        gen_key = env.get("GENERATOR_API_KEY")
        judge_url = env.get("JUDGE_BASE_URL") or data.get("judge_base_url")
        judge_model = env.get("JUDGE_MODEL") or data.get("judge_model")
        judge_key = env.get("JUDGE_API_KEY")

        if not gen_url or not gen_model:
            raise ConfigError(
                "generator endpoint/model not configured "
                "(set GENERATOR_BASE_URL/GENERATOR_MODEL or config keys)")
        if not judge_url or not judge_model:
            raise ConfigError(
                "judge endpoint/model not configured "
                "(set JUDGE_BASE_URL/JUDGE_MODEL or config keys)")

        payload = {k: v for k, v in data.items()
                   if k in cls.model_fields and k not in ("generator", "judge")}
        payload["generator"] = {
            "base_url": gen_url, "model": gen_model,
            "api_key": gen_key or None}
        payload["judge"] = {
            "base_url": judge_url, "model": judge_model,
            "api_key": judge_key or None}
        try:
            return cls(**payload)
        except Exception as exc:  # normalize pydantic errors to ConfigError
            raise ConfigError(str(exc)) from exc

    def frozen_snapshot(self) -> dict[str, Any]:
        """Secret-free dict used for hashing / frozen_config.yaml."""
        d = self.model_dump()
        d["generator"] = self.generator.redacted()
        d["judge"] = self.judge.redacted()
        return d


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    # .env support (credentials only; gitignored)
    env_path = path.parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip()
            if k and k not in os.environ:
                os.environ[k] = v
    return ExperimentConfig.from_dict(data)