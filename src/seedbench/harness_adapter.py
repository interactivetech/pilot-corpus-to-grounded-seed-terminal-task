"""Adapter for the already-installed local DeepSeek harness.

The harness (DSH profile at ~/.dsh/profiles/web/cordis.patch.yml) declares the
generator endpoint as an OpenAI-compatible provider (``qwen-local`` -> model
``qwen4`` at http://100.36.106.121:8001/v1). We DISCOVER providers from that
config rather than assuming CLI flags, and use the OpenAI-compatible transport
for actual calls (docs/IMPLEMENTATION.md explicitly allows this).

If a JSONL batch integration is ever required (harness exposes no callable
API), :class:`HarnessBatchAdapter` writes jobs and collects results; it fails
explicitly when the harness path is unavailable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import yaml


class HarnessUnavailable(RuntimeError):
    pass


def discover_providers(config_path: str | Path) -> list[dict[str, Any]]:
    """Parse the DSH patch layer and return declared LLM providers."""
    path = Path(config_path)
    if not path.exists():
        raise HarnessUnavailable(f"harness config not found: {path}")
    doc = yaml.safe_load(path.read_text())
    providers: list[dict[str, Any]] = []
    for entry in doc or []:
        if not isinstance(entry, dict):
            continue
        cfg = entry.get("config") or {}
        prov = cfg.get("providers")
        if isinstance(prov, dict):
            for pid, pcfg in prov.items():
                providers.append({
                    "provider": pid,
                    "display_name": pcfg.get("displayName"),
                    "api": pcfg.get("api"),
                    "base_url": pcfg.get("baseURL"),
                    "api_key_env": pcfg.get("apiKeyEnv"),
                    "models": [m.get("id") for m in pcfg.get("models", [])],
                })
        elif "models" in cfg and "baseURL" in cfg:
            providers.append({
                "provider": entry.get("id"),
                "display_name": None,
                "api": "openai-completions",
                "base_url": cfg.get("baseURL"),
                "api_key_env": None,
                "models": [m.get("id") for m in cfg.get("models", [])],
            })
    return providers


def resolve_generator(config_path: str | Path, model: str,
                      base_url: Optional[str] = None) -> dict[str, Any]:
    """Find the harness provider serving ``model``; fail explicitly otherwise."""
    providers = discover_providers(config_path)
    matches = [p for p in providers if model in (p["models"] or [])]
    if not matches:
        raise HarnessUnavailable(
            f"no harness provider serves model {model!r}; discovered: "
            + json.dumps([{k: p[k] for k in ('provider', 'base_url', 'models')}
                          for p in providers]))
    if len(matches) > 1 and base_url:
        matches = [p for p in matches if (p["base_url"] or "").rstrip("/")
                   == base_url.rstrip("/")]
    if not matches:
        raise HarnessUnavailable(f"ambiguous harness providers for {model!r}")
    return matches[0]


class HarnessBatchAdapter:
    """Optional JSONL batch transport: jobs.jsonl in, results.jsonl out.

    Not used by the default OpenAI-compatible path; kept explicit and
    fail-fast per the implementation contract.
    """

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_path = self.work_dir / "harness_jobs.jsonl"
        self.results_path = self.work_dir / "harness_results.jsonl"

    def submit(self, call_key: str, messages: list[dict[str, str]],
               **params: Any) -> None:
        with open(self.jobs_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"call_key": call_key, "messages": messages,
                                 **params}, ensure_ascii=False) + "\n")

    def collect(self) -> dict[str, str]:
        if not self.results_path.exists():
            raise HarnessUnavailable(
                f"no harness results at {self.results_path}; the batch adapter "
                "requires an external harness runner to consume jobs")
        out: dict[str, str] = {}
        for line in self.results_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            out[rec["call_key"]] = rec["text"]
        return out