"""test_generation: same candidate ceiling, hard total budget, deterministic
replay with mock; no judge called in generation; A has no source/taxonomy
data; C has no corpus statements; D/E share source/composition contracts."""
from __future__ import annotations

import json

import pytest

from conftest import make_config
from seedbench import compose, generate_baseline
from seedbench.llm_client import LLMClient
from seedbench.manifest import RunManifest
from seedbench.mock_data import CyclingMockTransport
from seedbench.schemas import CorpusTask
from seedbench.taxonomy import TaxonomyIndex


class RecordingTransport(CyclingMockTransport):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.records: list[tuple[str, list[dict]]] = []

    def __call__(self, request, headers, call_key):
        self.records.append((call_key, request.get("messages", [])))
        return super().__call__(request, headers, call_key)


@pytest.fixture
def small_taxonomy():
    return TaxonomyIndex(
        {"Business and Financial Operations": ["Chief Executives"],
         "Healthcare": ["Counselors"]},
        {"4.A.4.b.4.I09.D02": {"DWA ID": "4.A.4.b.4.I09.D02",
                               "DWA Title": "Analyze data."}},
        {"skills": []})


@pytest.fixture
def small_pool():
    return [CorpusTask(
        source_task_id=f"30.0:11-1011.00:{i}",
        domain_id="Business and Financial Operations",
        occupation_id="11-1011.00", occupation_label="Chief Executives",
        statement=f"Direct financial activity number {i} using spreadsheets.",
        dwa_ids=["4.A.4.b.4.I09.D02"], digital_label="DIGITAL",
        label_provenance="official") for i in range(1, 5)]


_tax = TaxonomyIndex(
    {"Business and Financial Operations": ["Chief Executives"],
     "Healthcare": ["Counselors"]},
    {"4.A.4.b.4.I09.D02": {"DWA ID": "4.A.4.b.4.I09.D02",
                           "DWA Title": "Analyze data."}},
    {"skills": []})


def config_replica_pool(config):
    return [CorpusTask(
        source_task_id=f"30.0:11-1011.00:{i}",
        domain_id="Business and Financial Operations",
        occupation_id="11-1011.00", occupation_label="Chief Executives",
        statement=f"Direct financial activity number {i} using spreadsheets.",
        dwa_ids=["4.A.4.b.4.I09.D02"], digital_label="DIGITAL",
        label_provenance="official") for i in range(1, 5)]


def make_pipeline(tmp_path, arm_config):
    transport = RecordingTransport(batch_size=arm_config.batch_size)
    gen = LLMClient("http://gen.invalid/v1", "mock-gen", role="generator",
                    transport=transport)
    man = RunManifest(tmp_path / "run", arm_config.experiment_id,
                      arm_config.frozen_snapshot())
    pool = config_replica_pool(arm_config)
    retriever = compose.CorpusRetriever(pool, _tax,
                                        rng_seed=arm_config.random_seeds[0])
    pipeline = generate_baseline.GenerationPipeline(
        arm_config, man, gen, _tax, pool, retriever)
    return pipeline, transport


def test_same_candidate_ceiling(tmp_path):
    cfg = make_config(tmp_path)
    pipeline, _ = make_pipeline(tmp_path, cfg)
    result = pipeline.run_arm_replicate("A", 1, cfg.random_seeds[0])
    expected = cfg.seeds_per_method_per_replicate * cfg.candidate_multiplier
    assert len(result["candidates"]) == expected
    assert len(result["slots"]) == cfg.seeds_per_method_per_replicate


def test_hard_total_budget(tmp_path):
    cfg = make_config(tmp_path, seeds_per_method_per_replicate=4,
                      candidate_multiplier=1,
                      max_generation_tokens_per_method_per_replicate=250)
    pipeline, _ = make_pipeline(tmp_path, cfg)
    result = pipeline.run_arm_replicate("A", 1, cfg.random_seeds[0])
    # mock usage is 300 tokens/call: batch 0 admitted (0<250), batch 1 must
    # be refused because 300 >= 250; unfilled slots stay visible
    assert result["budget_exhausted"] is True
    assert result["tokens_used"] == 300
    filled = sum(1 for s in result["slots"] if s["status"] == "filled")
    assert filled == 2  # only the first batch's candidates exist
    assert any(s["outcome"] == "unfilled" for s in result["slots"])


def test_deterministic_replay(tmp_path):
    cfg = make_config(tmp_path)
    p1, t1 = make_pipeline(tmp_path / "a", cfg)
    r1 = p1.run_arm_replicate("D", 1, cfg.random_seeds[0])
    p2, t2 = make_pipeline(tmp_path / "b", cfg)
    r2 = p2.run_arm_replicate("D", 1, cfg.random_seeds[0])
    h1 = [c.content_hash for c in r1["candidates"]]
    h2 = [c.content_hash for c in r2["candidates"]]
    assert h1 == h2
    assert [c.candidate_id for c in r1["selected"]] == \
        [c.candidate_id for c in r2["selected"]]


def test_no_judge_in_generation(tmp_path):
    cfg = make_config(tmp_path)
    pipeline, transport = make_pipeline(tmp_path, cfg)
    pipeline.run_arm_replicate("E", 1, cfg.random_seeds[0])
    for call_key, messages in transport.records:
        blob = json.dumps(messages)
        assert "evaluating professional multi-agent task seeds" not in blob
        assert not call_key.startswith("judge:")


def test_arm_a_has_no_source_or_taxonomy(tmp_path):
    cfg = make_config(tmp_path)
    pipeline, transport = make_pipeline(tmp_path, cfg)
    pipeline.run_arm_replicate("A", 1, cfg.random_seeds[0])
    gen_records = [(k, m) for k, m in transport.records if ":gen" in k]
    assert gen_records
    for _, messages in gen_records:
        blob = json.dumps(messages)
        assert "statement:" not in blob            # no corpus statements
        assert "Business and Financial" not in blob  # no taxonomy labels


def test_arm_c_has_taxonomy_but_no_corpus(tmp_path):
    cfg = make_config(tmp_path)
    pipeline, transport = make_pipeline(tmp_path, cfg)
    pipeline.run_arm_replicate("C", 1, cfg.random_seeds[0])
    gen_records = [(k, m) for k, m in transport.records if ":gen" in k]
    assert gen_records
    saw_taxonomy = False
    for _, messages in gen_records:
        blob = json.dumps(messages)
        assert "statement:" not in blob  # no occupational task statements
        if "Domain families" in blob:
            saw_taxonomy = True
    assert saw_taxonomy


def test_de_shared_retrieval_contract(tmp_path):
    cfg = make_config(tmp_path)
    # first batch: both D and E retrieve with empty selection state and the
    # same retriever seed base -> identical retrieval opportunity
    d_retriever = compose.CorpusRetriever(config_replica_pool(cfg), _tax,
                                          rng_seed=cfg.random_seeds[0] * 1000 + 1)
    e_retriever = compose.CorpusRetriever(config_replica_pool(cfg), _tax,
                                          rng_seed=cfg.random_seeds[0] * 1000 + 1)
    rd = d_retriever.retrieve_batch([])
    re = e_retriever.retrieve_batch([])
    assert rd["task_ids"] == re["task_ids"]
    assert rd["task_ids"], "retrieval must return tasks"
    assert len(rd["task_ids"]) <= compose.MAX_TASKS_PER_BATCH