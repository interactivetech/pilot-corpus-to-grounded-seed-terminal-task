"""Typed source records, seeds, provenance, scores, labels and slot status.

All validation here is deterministic and identical across experimental arms.
Raw corpus content and model output are treated as untrusted data.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal, Optional

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------- constants

CRITERIA: tuple[str, ...] = (
    "authenticity",
    "digital_executability",
    "terminal_feasibility",
    "role_specialization",
    "information_asymmetry",
    "action_asymmetry",
    "interdependence",
    "coordination_depth",
    "verifiability",
)
CORE_DIMENSIONS: tuple[str, ...] = (
    "authenticity",
    "terminal_feasibility",
    "interdependence",
    "verifiability",
)
DEPENDENCY_TYPES: tuple[str, ...] = (
    "information",
    "action",
    "approval",
    "resource",
    "feedback",
)
DEPENDENCY_PATTERNS: tuple[str, ...] = (
    "distributed_evidence_reconciliation",
    "producer_consumer",
    "shared_resource_allocation",
    "independent_approval",
    "negotiation",
    "iterative_co_design",
    "distributed_diagnosis",
    "joint_planning",
    "other_uncertain",
)
ARMS: tuple[str, ...] = ("A", "B", "C", "D", "E")
DIGITAL_LABELS: tuple[str, ...] = ("DIGITAL", "PHYSICAL", "UNKNOWN")

_HARD_FLAG_CODES = {
    "no_terminal_representation",
    "fundamentally_physical",
    "fabricated_role_boundary",
    "no_shared_goal_or_testable_output",
    "disjoint_independent_subtasks",
    "unsafe_unusable_workflow",
    "missing_material_fields",
}


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_strings(v)


def seed_body_word_count(body: dict[str, Any]) -> int:
    """Uniform word count over the substantive string content of a seed
    (JSON keys and structural tokens are not content words)."""
    return sum(len(s.split()) for s in _iter_strings(body))


def content_hash(obj: Any) -> str:
    """Stable sha256 over canonical JSON of an object."""
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ corpus

class CorpusTask(BaseModel):
    """One O*NET task statement joined with AI4Work digital annotation."""

    source_task_id: str  # "30.0:<onet-soc>:<task_id>"
    domain_id: Optional[str] = None       # AI4Work job family name (canonical)
    occupation_id: Optional[str] = None   # O*NET-SOC code
    occupation_label: Optional[str] = None
    statement: str
    dwa_ids: list[str] = Field(default_factory=list)
    digital_label: Literal["DIGITAL", "PHYSICAL", "UNKNOWN"] = "UNKNOWN"
    label_provenance: Literal["official", "proxy", "unknown"] = "unknown"
    annotation_rationale: Optional[str] = None
    source_refs: list[str] = Field(default_factory=list)
    ratings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source_task_id")
    @classmethod
    def _valid_task_id(cls, v: str) -> str:
        if not re.match(r"^30\.0:\d{2}-\d{4}\.\d{2}:\d+$", v):
            raise ValueError(f"invalid source_task_id {v!r}")
        return v

    @field_validator("digital_label")
    @classmethod
    def _valid_label(cls, v: str) -> str:
        if v not in DIGITAL_LABELS:
            raise ValueError(f"invalid digital_label {v!r}")
        return v


# --------------------------------------------------------------------- seed

class Role(BaseModel):
    id: str = Field(min_length=1, max_length=16)
    occupation: str = Field(min_length=1)
    responsibilities: str = Field(min_length=1)
    private_evidence: list[str] = Field(default_factory=list)
    controlled_actions: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _role_id(cls, v: str) -> str:
        if not re.match(r"^r[0-9]+$", v):
            raise ValueError(f"role id must match ^r[0-9]+$: {v!r}")
        return v


class Dependency(BaseModel):
    from_role: str = Field(validation_alias=AliasChoices("from", "from_role"))
    to_role: str = Field(validation_alias=AliasChoices("to", "to_role"))
    type: str
    handoff: str = Field(min_length=1)
    why_required: str = Field(min_length=1)

    model_config = {"populate_by_name": True}

    @field_validator("type")
    @classmethod
    def _dep_type(cls, v: str) -> str:
        if v not in DEPENDENCY_TYPES:
            raise ValueError(f"dependency type must be one of {DEPENDENCY_TYPES}: {v!r}")
        return v


class SeedBody(BaseModel):
    """Substantive seed content; identical fields for every arm."""

    title: str = Field(min_length=3)
    goal: str = Field(min_length=3)
    context: str = Field(min_length=3)
    roles: list[Role]
    dependencies: list[Dependency]
    terminal_modalities: list[str]
    deliverables: list[str]
    success_criteria: list[str]
    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _structural(self) -> "SeedBody":
        if len(self.roles) < 2:
            raise ValueError("seed requires at least two distinct roles")
        if len(self.roles) > 4:
            raise ValueError("seed requires at most four roles")
        ids = [r.id for r in self.roles]
        if len(set(ids)) != len(ids):
            raise ValueError("role ids must be unique")
        for d in self.dependencies:
            if d.from_role not in ids or d.to_role not in ids:
                raise ValueError(
                    f"dependency references unknown role: {d.from_role}->{d.to_role}"
                )
            if d.from_role == d.to_role:
                raise ValueError("self-loop dependency is invalid")
        involved = {d.from_role for d in self.dependencies} | {
            d.to_role for d in self.dependencies
        }
        # Each role must participate in the shared objective via some edge.
        if involved != set(ids):
            raise ValueError("every role must participate in at least one dependency")
        for field in ("terminal_modalities", "deliverables", "success_criteria"):
            if not getattr(self, field):
                raise ValueError(f"{field} must not be empty")
        return self

    def to_plain(self) -> dict[str, Any]:
        return self.model_dump()


class SeedRecord(BaseModel):
    """Candidate seed with its (private) metadata envelope.

    ``seed`` is None for candidates that failed schema validation; their
    raw model output is preserved in ``raw_body`` for the audit trail.
    """

    experiment_id: str
    arm: Literal["A", "B", "C", "D", "E"]
    replicate: int
    batch: int
    candidate_id: str
    seed: Optional[SeedBody] = None
    raw_body: Optional[dict[str, Any]] = None
    content_hash: str
    status: Literal["valid", "schema_failure", "duplicate", "rejected_quality",
                    "unselected", "selected", "unfilled"] = "valid"
    failure_codes: list[str] = Field(default_factory=list)
    repairs: list[str] = Field(default_factory=list)
    # provenance / generation metadata (never sent to the judge)
    generator_model: Optional[str] = None
    prompt_hash: Optional[str] = None
    call_id: Optional[str] = None
    rng_seed: Optional[int] = None
    usage: dict[str, Any] = Field(default_factory=dict)
    latency_ms: Optional[float] = None
    source_evidence_ids: list[str] = Field(default_factory=list)
    source_records: list[dict[str, Any]] = Field(default_factory=list)
    grounding_trace: dict[str, Any] = Field(default_factory=dict)
    generator_labels: dict[str, Any] = Field(default_factory=dict)
    internal_scores: Optional[dict[str, Any]] = None
    cluster_id: Optional[str] = None
    duplicate_status: Optional[str] = None
    # selection metadata
    selection_rank: Optional[int] = None
    target_slot: Optional[int] = None
    selection_components: Optional[dict[str, float]] = None

    def metadata(self) -> dict[str, Any]:
        return self.model_dump(exclude={"seed"})


# ------------------------------------------------------------------ judge

class JudgeScores(BaseModel):
    """One judge repetition; integers 0-4 on all nine criteria."""

    blind_id: str
    scores: dict[str, int]
    reasons: dict[str, str]
    hard_flags: list[str] = Field(default_factory=list)
    uncertainty: Literal["low", "medium", "high"] = "medium"

    @field_validator("scores")
    @classmethod
    def _scores(cls, v: dict[str, int]) -> dict[str, int]:
        if set(v) != set(CRITERIA):
            raise ValueError(f"scores must cover exactly {CRITERIA}")
        for k, val in v.items():
            if not isinstance(val, int) or not (0 <= val <= 4):
                raise ValueError(f"score for {k} must be an int in 0..4, got {val!r}")
        return v

    @field_validator("hard_flags")
    @classmethod
    def _flags(cls, v: list[str]) -> list[str]:
        unknown = [f for f in v if f not in _HARD_FLAG_CODES]
        if unknown:
            raise ValueError(f"unknown hard flags: {unknown}")
        return v

    @field_validator("reasons")
    @classmethod
    def _reasons(cls, v: dict[str, str]) -> dict[str, str]:
        if set(v) != set(CRITERIA):
            raise ValueError(f"reasons must cover exactly {CRITERIA}")
        return v

    def mean(self) -> float:
        return sum(self.scores[c] for c in CRITERIA) / len(CRITERIA)


def aggregate_judge(repeats: list[JudgeScores], gate: dict[str, Any]) -> dict[str, Any]:
    """Aggregate judge repeats into ONE seed observation.

    Repeats are not independent samples; we average per criterion, adjudicate
    hard flags by majority vote across repeats (caller performs a third blind
    adjudication pass on disagreement), and report variability honestly.
    """
    per_crit: dict[str, list[int]] = {c: [] for c in CRITERIA}
    all_flags: dict[str, int] = {}
    for r in repeats:
        for c in CRITERIA:
            per_crit[c].append(r.scores[c])
        for f in r.hard_flags:
            all_flags[f] = all_flags.get(f, 0) + 1
    averaged = {c: sum(v) / len(v) for c, v in per_crit.items()}
    mean_quality = sum(averaged.values()) / len(CRITERIA)
    core_min = min(averaged[c] for c in gate.get("core_dimensions", CORE_DIMENSIONS))
    hard_flags = sorted(f for f, n in all_flags.items() if n * 2 > len(repeats))
    disputed = sorted(f for f, n in all_flags.items() if n * 2 == len(repeats))
    qualified = (
        mean_quality >= float(gate.get("score_min_mean", 3.0))
        and core_min >= float(gate.get("core_min", 2.0))
        and not hard_flags
    )
    return {
        "averaged_scores": averaged,
        "mean_quality": mean_quality,
        "core_min": core_min,
        "hard_flags": hard_flags,
        "disputed_flags": disputed,
        "qualified": qualified,
        "n_repeats": len(repeats),
        "per_repeat_means": [r.mean() for r in repeats],
        "uncertainty": max((r.uncertainty for r in repeats), key=lambda u: {"low": 0, "medium": 1, "high": 2}[u]),
    }


class IndependentLabels(BaseModel):
    """Blinded taxonomy labeling, separate from generation labels."""

    blind_id: str
    primary_domain: Optional[str] = None
    participant_domains: list[str] = Field(default_factory=list)
    occupations: list[str] = Field(default_factory=list)
    dwa_types: list[str] = Field(default_factory=list)
    primary_pattern: Optional[str] = None
    secondary_patterns: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "medium"
    unknown_reason: Optional[str] = None
    valid: bool = True  # False => values did not validate; kept as unknown


class SlotRecord(BaseModel):
    """Terminal outcome of one planned final target slot."""

    experiment_id: str
    arm: str
    replicate: int
    slot_index: int
    status: Literal["filled", "unfilled"] = "unfilled"
    candidate_id: Optional[str] = None
    outcome: Literal["qualified", "unqualified", "judge_missing",
                     "unfilled", "duplicate_exhausted", "schema_exhausted"] = "unfilled"


# ------------------------------------------------------------- usage meter

class UsageRecord(BaseModel):
    call_key: str
    role: Literal["generator", "judge", "labeler", "auditor"]
    arm: Optional[str] = None
    replicate: Optional[int] = None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    usage_source: Literal["api", "estimated"] = "api"
    latency_ms: float = 0.0
    call_id: str = ""
    call_kind: str = ""
    timestamp: str = ""