"""test_resume: interrupted call handling, no duplicate slot or overwritten
run, freeze locks manifest and prompt hashes."""
from __future__ import annotations

import json

import pytest

from conftest import make_config
from seedbench import manifest as manifest_mod
from seedbench.manifest import RunManifest, prompt_hashes, write_freeze


def test_run_directory_not_overwritten(tmp_path):
    cfg = make_config(tmp_path)
    RunManifest(tmp_path / "run", cfg.experiment_id, cfg.frozen_snapshot())
    with pytest.raises(FileExistsError):
        RunManifest(tmp_path / "run", cfg.experiment_id,
                    cfg.frozen_snapshot(), resume=False)
    # resume with identical config is allowed
    RunManifest(tmp_path / "run", cfg.experiment_id, cfg.frozen_snapshot(),
                resume=True)
    # resume with a DIFFERENT config is refused
    other = make_config(tmp_path, replicates=2)
    with pytest.raises(ValueError):
        RunManifest(tmp_path / "run", cfg.experiment_id,
                    other.frozen_snapshot(), resume=True)


def test_call_registry_idempotent(tmp_path):
    cfg = make_config(tmp_path)
    man = RunManifest(tmp_path / "run", cfg.experiment_id,
                      cfg.frozen_snapshot())
    assert not man.call_done("k1")
    man.register_call("k1", "generation")
    assert man.call_done("k1")
    # appending again does not duplicate the logical state
    man.register_call("k1", "generation")
    assert man.call_done("k1")


def test_stage_status_resumable(tmp_path):
    cfg = make_config(tmp_path)
    man = RunManifest(tmp_path / "run", cfg.experiment_id,
                      cfg.frozen_snapshot())
    assert not man.stage_done("generate")
    man.mark_stage("generate")
    man2 = RunManifest(tmp_path / "run", cfg.experiment_id,
                       cfg.frozen_snapshot(), resume=True)
    assert man2.stage_done("generate")


def test_freeze_locks_config_and_prompts(tmp_path, monkeypatch):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("experiment_id: t\nreplicates: 1\n")
    run_dir = tmp_path / "run"
    freeze = write_freeze(run_dir, cfg_path)
    assert freeze["prompt_hashes"] == prompt_hashes()
    # second freeze refused (immutable)
    with pytest.raises(FileExistsError):
        write_freeze(run_dir, cfg_path)
    with pytest.raises(ValueError, match="researcher approval"):
        manifest_mod.validate_freeze(run_dir, cfg_path)
    # Test explicit simulated approval, not a real run.
    freeze["researcher_approved"] = True
    (run_dir / "FREEZE.json").write_text(json.dumps(freeze))
    manifest_mod.validate_freeze(run_dir, cfg_path)
    # config change after freeze -> refused
    cfg_path.write_text("experiment_id: t\nreplicates: 2\n")
    with pytest.raises(ValueError, match="config changed"):
        manifest_mod.validate_freeze(run_dir, cfg_path)


def test_missing_freeze_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="confirmatory run refused"):
        manifest_mod.validate_freeze(tmp_path / "no_run", tmp_path / "c.yaml")