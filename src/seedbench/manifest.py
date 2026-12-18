"""Immutable run manifest: source/config/prompt/model/version/seed hashes,
usage counters, stage completion and resumable per-call IDs.

Also hosts the prompt template registry: templates live in prompts/templates/
and are hashed at freeze time (and recorded at run creation).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

import yaml

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts" / "templates"

PROMPT_NAMES = (
    "shared_generator_system",
    "arm_a_user",
    "arm_b_planner_system",
    "arm_b_user",
    "arm_c_user",
    "arm_de_user",
    "internal_critic_system",
    "judge_system",
    "judge_user",
    "labeler_system",
    "labeler_user",
    "evidence_audit_system",
    "evidence_audit_user",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"prompt template missing: {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(name: str, **kwargs: Any) -> str:
    """Safe placeholder substitution: templates contain JSON braces, so
    str.format() must not be used. Only known {placeholder} tokens are
    replaced; unknown braces are left untouched."""
    text = load_prompt(name)
    for key, value in kwargs.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def prompt_hashes() -> dict[str, str]:
    return {name: sha256_text(load_prompt(name)) for name in PROMPT_NAMES}


class RunManifest:
    """Owns runs/<id>/ layout, stage status and the call registry."""

    STAGES = ("ingest", "generate", "blind", "judge", "analyze", "report")

    def __init__(self, run_dir: str | Path, experiment_id: str,
                 config_snapshot: dict[str, Any], resume: bool = False):
        self.run_dir = Path(run_dir)
        self.experiment_id = experiment_id
        self.config_snapshot = config_snapshot
        self.manifest_path = self.run_dir / "manifest.json"
        self.stage_path = self.run_dir / "stage_status.json"
        self.calls_path = self.run_dir / "call_registry.jsonl"
        self.frozen_config_path = self.run_dir / "frozen_config.yaml"
        self.prompt_hashes_path = self.run_dir / "prompt_hashes.json"
        if self.run_dir.exists() and self.manifest_path.exists():
            if not resume:
                raise FileExistsError(
                    f"run {self.run_dir} already exists; use --resume to continue")
            self._load_existing()
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._stage_status: dict[str, Any] = {}
            self._calls: dict[str, dict[str, Any]] = {}
            self._lock = threading.Lock()
            self._create()

    # ------------------------------------------------------------- setup

    def _create(self) -> None:
        self._write_json(self.manifest_path, {
            "experiment_id": self.experiment_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": self.config_snapshot,
            "seedbench_version": "0.1.0",
        })
        self.frozen_config_path.write_text(
            yaml.safe_dump(self.config_snapshot, sort_keys=False))
        self.prompt_hashes_path.write_text(
            json.dumps(prompt_hashes(), indent=2, sort_keys=True))
        self._save_stage_status()

    def _load_existing(self) -> None:
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get("experiment_id") != self.experiment_id:
            raise ValueError("run directory belongs to a different experiment_id")
        if manifest.get("config") != self.config_snapshot:
            raise ValueError(
                "config differs from frozen run config; start a new run or "
                "resume the existing one without a config change")
        self._stage_status = self._read_json(self.stage_path, default={})
        self._calls = {}
        self._lock = threading.Lock()
        if self.calls_path.exists():
            for line in self.calls_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._calls[rec["call_key"]] = rec

    # ------------------------------------------------------------ stages

    def _read_json(self, path: Path, default: Any = None) -> Any:
        if path.exists():
            return json.loads(path.read_text())
        return default

    def _write_json(self, path: Path, obj: Any) -> None:
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))

    def _save_stage_status(self) -> None:
        self._write_json(self.stage_path, self._stage_status)

    def stage_done(self, stage: str) -> bool:
        return bool(self._stage_status.get(stage, {}).get("completed"))

    def mark_stage(self, stage: str, **extra: Any) -> None:
        if stage not in self.STAGES:
            raise ValueError(f"unknown stage {stage}")
        with self._lock:
            self._stage_status[stage] = {
                "completed": True,
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                               time.gmtime()),
                **extra,
            }
            self._save_stage_status()

    # -------------------------------------------------------- call registry

    def call_done(self, call_key: str) -> bool:
        rec = self._calls.get(call_key)
        return bool(rec and rec.get("status") == "done")

    def register_call(self, call_key: str, kind: str, meta: Optional[dict] = None,
                      status: str = "done") -> None:
        rec = {"call_key": call_key, "kind": kind, "status": status,
               "meta": meta or {},
               "registered_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                               time.gmtime())}
        with self._lock:
            self._calls[call_key] = rec
            with open(self.calls_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def copy_source_manifest(self, src: str | Path) -> dict[str, Any]:
        dst = self.run_dir / "source_manifest.json"
        content = Path(src).read_bytes()
        dst.write_bytes(content)
        return {"sha256": hashlib.sha256(content).hexdigest(),
                "path": str(dst)}


# ------------------------------------------------------------------ freeze

def write_freeze(run_dir: str | Path, config_path: str | Path,
                 extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Freeze config + prompts + source manifest into a signed-hash manifest."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = run_dir / "FREEZE.json"
    if freeze_path.exists():
        raise FileExistsError(f"freeze already exists: {freeze_path}")
    config_text = Path(config_path).read_text(encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[2]
    source_manifest = repo_root / "data" / "raw" / "source_manifest.json"
    freeze: dict[str, Any] = {
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_path": str(config_path),
        "config_sha256": sha256_text(config_text),
        "prompt_hashes": prompt_hashes(),
        "source_manifest_sha256": sha256_file(source_manifest),
        "researcher_approved": False,
    }
    if extra:
        freeze.update(extra)
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True))
    return freeze


def validate_freeze(run_dir: str | Path, config_path: str | Path) -> dict[str, Any]:
    """Confirmatory gate: refuse when freeze/required artifacts are missing."""
    freeze_path = Path(run_dir) / "FREEZE.json"
    if not freeze_path.exists():
        raise FileNotFoundError(
            f"confirmatory run refused: no freeze manifest at {freeze_path}. "
            "Run `seedbench freeze` and obtain researcher approval first.")
    freeze = json.loads(freeze_path.read_text())
    config_text = Path(config_path).read_text(encoding="utf-8")
    if freeze.get("config_sha256") != sha256_text(config_text):
        raise ValueError("confirmatory run refused: config changed since freeze")
    if freeze.get("prompt_hashes") != prompt_hashes():
        raise ValueError("confirmatory run refused: prompts changed since freeze")
    if not freeze.get("researcher_approved"):
        raise ValueError("confirmatory run refused: researcher approval missing")
    source = Path(__file__).resolve().parents[2] / "data/raw/source_manifest.json"
    if freeze.get("source_manifest_sha256") != sha256_file(source):
        raise ValueError("confirmatory run refused: source manifest changed since freeze")
    return freeze