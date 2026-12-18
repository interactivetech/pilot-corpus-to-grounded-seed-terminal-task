"""test_blinding: no source refs, method, score, private map or IDs in judge
payload; substantive role evidence preserved; randomized order; reverse map
unique."""
from __future__ import annotations

import json

import pytest

from seedbench import blind
from seedbench.mock_data import mock_seed


def selected_rows(n=6):
    rows = []
    for i in range(n):
        rows.append({
            "arm": "ABCDE"[i % 5], "replicate": 1,
            "candidate_id": f"cand-{i}",
            "seed": mock_seed(i),
            "internal_scores": {"internal_score": 0.9},
            "source_evidence_ids": ["30.0:11-1011.00:1"],
            "generator_labels": {"domains": ["Business"]},
        })
    return rows


def test_payload_clean_and_evidence_preserved():
    blind_seeds, mapping = blind.build_blind_set(selected_rows(), rng_seed=42,
                                                 max_words=300)
    for bs in blind_seeds:
        blind.assert_payload_clean(bs)
        payload = json.dumps(bs)
        for leak in ("arm", "candidate_id", "internal_scores",
                     "source_evidence_ids", "30.0:11-1011.00"):
            assert leak not in payload or f'"{leak}"' not in payload
        # substantive content preserved: roles + evidence + dependencies
        seed = bs["seed"]
        assert len(seed["roles"]) >= 2
        assert seed["roles"][0]["private_evidence"]
        assert seed["dependencies"]
        assert seed["success_criteria"]


def test_order_randomized_and_mapping_unique():
    rows = selected_rows(6)
    b1, m1 = blind.build_blind_set(rows, rng_seed=1, max_words=300)
    b2, m2 = blind.build_blind_set(rows, rng_seed=2, max_words=300)
    # same input set, different seeds -> different blind assignment
    assign1 = {m["candidate_id"]: m["blind_id"] for m in m1}
    assign2 = {m["candidate_id"]: m["blind_id"] for m in m2}
    assert assign1 != assign2
    assert set(assign1) == {f"cand-{i}" for i in range(6)}
    # reverse map unique
    rev1: dict[str, str] = {}
    for m in m1:
        assert m["candidate_id"] not in rev1
        rev1[m["candidate_id"]] = m["blind_id"]
    assert len(rev1) == 6
    assert {m["blind_id"] for m in m1} == {f"B{i:04d}" for i in range(1, 7)}


def test_mapping_roundtrip(tmp_path):
    _, mapping = blind.build_blind_set(selected_rows(), rng_seed=5,
                                       max_words=300)
    path = tmp_path / "private" / "blind_mapping.jsonl"
    blind.write_mapping(path, mapping)
    loaded = blind.load_mapping(path)
    assert len(loaded) == 6
    with pytest.raises(ValueError):
        # duplicate blind_id must be rejected
        blind.write_mapping(path, mapping + [mapping[0]])
        blind.load_mapping(path)


def test_normalization_strips_leaks_and_preserves_content():
    from seedbench.normalize import normalize_for_judge
    body = mock_seed(0)
    body["title"] = "Task citing [TS-11-1011.00-8823] from O*NET"
    out = normalize_for_judge(body, 300)
    # source citations stripped deterministically ...
    assert "TS-11" not in json.dumps(out)
    # ... substantive content preserved
    assert out["title"].startswith("Task citing")
    assert out["roles"] == body["roles"]
    clean = mock_seed(1)
    out2 = normalize_for_judge(clean, 300)
    assert out2["roles"] == clean["roles"]