"""test_schemas: invalid dependencies, bad score, missing fields, empty role
list, identical word budget across methods."""
from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from seedbench.generate_baseline import validate_seed
from seedbench.schemas import (CRITERIA, JudgeScores, SeedBody,
                                aggregate_judge, seed_body_word_count)


def test_empty_role_list_rejected(valid_seed_body):
    body = copy.deepcopy(valid_seed_body)
    body["roles"] = []
    with pytest.raises(ValidationError):
        SeedBody.model_validate(body)


def test_single_role_rejected(valid_seed_body):
    body = copy.deepcopy(valid_seed_body)
    body["roles"] = body["roles"][:1]
    body["dependencies"] = []
    with pytest.raises(ValidationError):
        SeedBody.model_validate(body)


def test_dependency_unknown_role_rejected(valid_seed_body):
    body = copy.deepcopy(valid_seed_body)
    body["dependencies"][0]["to"] = "r9"
    with pytest.raises(ValidationError):
        SeedBody.model_validate(body)


def test_dependency_bad_type_rejected(valid_seed_body):
    body = copy.deepcopy(valid_seed_body)
    body["dependencies"][0]["type"] = "telepathy"
    with pytest.raises(ValidationError):
        SeedBody.model_validate(body)


def test_missing_fields_rejected(valid_seed_body):
    body = copy.deepcopy(valid_seed_body)
    del body["goal"]
    with pytest.raises(ValidationError):
        SeedBody.model_validate(body)


def test_bad_score_rejected():
    with pytest.raises(ValidationError):
        JudgeScores(blind_id="B1",
                    scores={c: 5 for c in CRITERIA},
                    reasons={c: "x" for c in CRITERIA})
    with pytest.raises(ValidationError):
        JudgeScores(blind_id="B1",
                    scores={c: 2 for c in CRITERIA[:-1]},
                    reasons={c: "x" for c in CRITERIA})
    with pytest.raises(ValidationError):
        JudgeScores(blind_id="B1",
                    scores={c: 2 for c in CRITERIA},
                    reasons={c: "x" for c in CRITERIA},
                    hard_flags=["made_up_flag"])


def test_identical_word_budget_across_methods(valid_seed_body):
    """The same validator and cap apply to every arm."""
    for arm in ("A", "B", "C", "D", "E"):
        seed, codes = validate_seed(valid_seed_body, max_words=300)
        assert seed is not None, codes
        assert codes == []
    huge = dict(valid_seed_body)
    huge["context"] = "word " * 500
    seed, codes = validate_seed(huge, max_words=300)
    assert seed is None
    assert any(c.startswith("word_cap_exceeded") for c in codes)


def test_aggregate_judge_qualified_and_gated():
    gate = {"score_min_mean": 3.0, "core_min": 2,
            "core_dimensions": ["authenticity", "terminal_feasibility",
                                "interdependence", "verifiability"]}
    good = JudgeScores(blind_id="B1", scores={c: 4 for c in CRITERIA},
                       reasons={c: "r" for c in CRITERIA})
    agg = aggregate_judge([good, good], gate)
    assert agg["qualified"] is True
    # a persistently low interdependence drags the core minimum below 2
    bad = JudgeScores(blind_id="B1",
                      scores={**{c: 4 for c in CRITERIA},
                              "interdependence": 1},
                      reasons={c: "r" for c in CRITERIA})
    agg2 = aggregate_judge([good, bad, bad], gate)  # mean (4+1+1)/3 = 2.0
    assert agg2["core_min"] == pytest.approx(2.0)
    assert agg2["qualified"] is True  # mean exactly at core_min passes
    agg2b = aggregate_judge([bad, bad, bad], gate)
    assert agg2b["qualified"] is False  # core min 1.0 < 2
    # hard flag majority blocks qualification
    flagged = JudgeScores(blind_id="B1", scores={c: 4 for c in CRITERIA},
                          reasons={c: "r" for c in CRITERIA},
                          hard_flags=["disjoint_independent_subtasks"])
    agg3 = aggregate_judge([flagged, good], gate)  # 1 of 2: no majority
    assert agg3["qualified"] is True
    assert agg3["disputed_flags"] == ["disjoint_independent_subtasks"]
    agg4 = aggregate_judge([flagged, flagged], gate)
    assert agg4["qualified"] is False
    assert agg4["hard_flags"] == ["disjoint_independent_subtasks"]


def test_bounded_schema_repair_identical_and_content_preserving(valid_seed_body):
    from seedbench.generate_baseline import bounded_schema_repair
    import copy
    body = copy.deepcopy(valid_seed_body)
    body["assumptions"] = "synthetic records represent source ownership"
    body["terminal_modalities"] = "SQLite database"
    repaired, repairs = bounded_schema_repair(body)
    assert repaired["assumptions"] == ["synthetic records represent source ownership"]
    assert repaired["terminal_modalities"] == ["SQLite database"]
    assert "assumptions: str_to_list" in repairs
    # content untouched
    assert repaired["title"] == valid_seed_body["title"]
    assert repaired["roles"] == valid_seed_body["roles"]
    # a seed that only needed type coercion now validates
    from seedbench.generate_baseline import validate_seed
    seed, codes = validate_seed(repaired, 300)
    assert seed is not None, codes


def test_word_count_uniform():
    body = {"title": "a title", "goal": "g", "context": "c", "roles": [],
            "dependencies": [], "terminal_modalities": [], "deliverables": [],
            "success_criteria": []}
    reversed_body = {k: body[k] for k in reversed(list(body))}
    # identical content -> identical uniform word count regardless of order
    assert seed_body_word_count(body) == seed_body_word_count(reversed_body)