"""test_judge: retries bounded, malformed response becomes missing, hard
flag adjudication deterministic/vote rule, labels validated, no evaluation
feedback to generator."""
from __future__ import annotations

import json

import pytest

from seedbench import judge as judge_mod
from seedbench.llm_client import LLMClient, LLMError, MockTransport
from seedbench.mock_data import mock_judge, mock_seed


def judge_client(responses: dict, **kw) -> LLMClient:
    return LLMClient("http://judge.invalid/v1", "mock-judge", role="judge",
                     transport=MockTransport(responses), max_retries=2,
                     **kw)


def generator_client() -> LLMClient:
    return LLMClient("http://gen.invalid/v1", "mock-gen", role="generator",
                     transport=MockTransport({}))


BLIND_SEED = {"blind_id": "B0001", "seed": mock_seed(0)}


def test_judge_panel_rejects_generator_client():
    with pytest.raises(judge_mod.JudgeSetupError):
        judge_mod.JudgePanel(generator_client())


def test_retries_bounded_then_missing():
    class FlakyTransport(MockTransport):
        def __call__(self, request, headers, call_key):
            self.calls.append((call_key, request))
            raise LLMError("503 unavailable", transient=True, status=503)

    transport = FlakyTransport({})
    client = LLMClient("http://judge.invalid/v1", "mock-judge", role="judge",
                       transport=transport, max_retries=2)
    panel = judge_mod.JudgePanel(client, repeats=1)
    result = panel.score_seed(BLIND_SEED)
    rep = result["repeats"][0]
    assert rep["status"] == "missing"  # explicit missing, never score zero
    # bounded: exactly max_retries+1 attempts, then give up
    assert len(transport.calls) == 3


def test_malformed_response_becomes_missing_after_repair():
    responses = {
        "judge:B0001:rep0": "not json at all",
        "judge:B0001:rep0:repair": "still not json",
    }
    client = judge_client(responses)
    panel = judge_mod.JudgePanel(client, repeats=1, max_repair=1)
    result = panel.score_seed(BLIND_SEED)
    assert result["repeats"][0]["status"] == "missing"


def test_successful_parse():
    client = judge_client({"judge:B0001:rep0": mock_judge("B0001", score=4)})
    panel = judge_mod.JudgePanel(client, repeats=1)
    result = panel.score_seed(BLIND_SEED)
    rep = result["repeats"][0]
    assert rep["status"] == "parsed"
    assert rep["parsed"]["scores"]["authenticity"] == 4


def test_hard_flag_adjudication_majority():
    # two repeats disagree on flags -> third adjudication pass, majority vote
    responses = {
        "judge:B0001:rep0": mock_judge("B0001", flags=["disjoint_independent_subtasks"]),
        "judge:B0001:rep1": mock_judge("B0001", flags=[]),
        "judge:B0001:adjudicate": mock_judge("B0001", flags=[]),
    }
    client = judge_client(responses)
    panel = judge_mod.JudgePanel(client, repeats=2)
    result = panel.score_seed(BLIND_SEED)
    adjudicated = [r.get("adjudicated_hard_flags") for r in result["repeats"]
                   if r["status"] == "parsed"]
    assert adjudicated and all(a == [] for a in adjudicated)


def test_labels_validated_against_taxonomy():
    candidates = {"domains": ["Healthcare"], "occupations": ["Counselors"],
                  "dwa_ids": ["4.A.4.b.4.I09.D02"]}
    label_response = json.dumps({
        "primary_domain": "Healthcare",
        "participant_domains": ["Healthcare", "Education"],  # Education invalid
        "occupations": ["Counselors", "NotAnOccupation"],   # second invalid
        "dwa_types": ["4.A.4.b.4.I09.D02"],
        "primary_pattern": "producer_consumer",
        "secondary_patterns": ["invented_pattern"],
        "confidence": "high", "unknown_reason": None, "evidence": "x"})
    client = judge_client({"label:B0001": label_response})
    panel = judge_mod.JudgePanel(client)
    labels = panel.label_seed(BLIND_SEED, candidates)
    assert labels["participant_domains"] == ["Healthcare"]
    assert labels["occupations"] == ["Counselors"]
    assert labels["secondary_patterns"] == []  # invalid dropped
    assert labels["valid"] is False  # dropped values mark it invalid->unknown


def test_no_feedback_to_generator():
    """The judge panel holds no generator client; generation clients never
    see judge outputs (architectural check)."""
    panel = judge_mod.JudgePanel(
        judge_client({"judge:B0001:rep0": mock_judge("B0001")}))
    assert panel.client.role == "judge"
    assert not hasattr(panel, "generator")