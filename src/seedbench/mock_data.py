"""Fixture factories for offline mock tests and the mock smoke run.

These produce SYNTHETIC, explicitly-labeled fixtures; they are never used
for genuine experiment results. The mock report header marks every number
as synthetic.
"""
from __future__ import annotations

import json
from typing import Any

from .llm_client import MockTransport
from .schemas import CRITERIA

_MOCK_OCCUPATIONS = [
    ("Clinical research coordinator", "Verify site source records",
     ["site event ledger"], ["certify source corrections"]),
    ("Clinical data manager", "Reconcile database discrepancies",
     ["query log", "validation report"], ["apply verified corrections"]),
    ("Municipal permit analyst", "Check zoning constraints",
     ["zoning map", "permit history"], ["flag zoning violations"]),
    ("Building inspector", "Approve or reject permit plans",
     ["inspection checklist"], ["issue permit decisions"]),
    ("Warehouse logistics planner", "Optimize pick routes",
     ["inventory feed"], ["replan pick waves"]),
    ("Fleet maintenance scheduler", "Schedule equipment servicing",
     ["telemetry logs"], ["assign service windows"]),
    ("Grants compliance officer", "Verify reporting requirements",
     ["funder guidelines"], ["certify compliance filings"]),
    ("Program evaluator", "Assess outcomes against plan",
     ["monitoring data"], ["recommend program changes"]),
]


def mock_seed(i: int) -> dict[str, Any]:
    occ_a = _MOCK_OCCUPATIONS[i % len(_MOCK_OCCUPATIONS)]
    occ_b = _MOCK_OCCUPATIONS[(i + 1) % len(_MOCK_OCCUPATIONS)]
    return {
        "title": f"Mock collaborative workflow {i}",
        "goal": f"Resolve a shared operational objective #{i} with verifiable "
                f"outputs and a documented audit trail.",
        "context": f"Two independent record systems disagree about the state "
                   f"relevant to objective #{i}, and neither team can see the "
                   f"other's evidence.",
        "roles": [
            {"id": "r1", "occupation": occ_a[0],
             "responsibilities": occ_a[1],
             "private_evidence": occ_a[2], "controlled_actions": occ_a[3]},
            {"id": "r2", "occupation": occ_b[0],
             "responsibilities": occ_b[1],
             "private_evidence": occ_b[2], "controlled_actions": occ_b[3]},
        ],
        "dependencies": [
            {"from": "r1", "to": "r2", "type": "information",
             "handoff": f"verified source records for objective #{i}",
             "why_required": "r2 cannot act until source records are certified"},
            {"from": "r2", "to": "r1", "type": "feedback",
             "handoff": "applied corrections or documented inconsistency",
             "why_required": "r1 must re-certify when corrections change source facts"},
        ],
        "terminal_modalities": ["SQLite database", "CSV files",
                                "CLI validation scripts"],
        "deliverables": ["reconciled dataset", "audit log"],
        "success_criteria": [
            "every discrepancy has an evidence-backed disposition",
            "independent validation script exits zero",
        ],
        "assumptions": ["synthetic records represent source ownership"],
    }


def mock_seed_batch(n: int, offset: int = 0) -> str:
    return json.dumps([mock_seed(offset + i) for i in range(n)])


def mock_planner() -> str:
    return json.dumps({
        "inferred_categories": [],
        "gaps": [{"suggested_domain": "health care administration",
                  "suggested_role_types": ["coordinator", "manager"],
                  "suggested_collaboration_pattern": "reconciliation",
                  "rationale": "no health-domain seeds yet"}],
        "notes": "mock planner output"})


def mock_critic(score: int = 3) -> str:
    scores = {c: score for c in
              ("authenticity_proxy", "terminal_feasibility", "interdependence",
               "role_boundaries", "verifiability")}
    reasons = {c: "mock reason" for c in scores}
    return json.dumps({"scores": scores, "reasons": reasons,
                       "feasibility_flags": [], "reject": False,
                       "reject_reason": None, "uncertainty": "low"})


def mock_judge(blind_id: str, score: int = 3,
               flags: list[str] | None = None) -> str:
    return json.dumps({
        "blind_id": blind_id,
        "scores": {c: score for c in CRITERIA},
        "reasons": {c: f"mock justification for {c}" for c in CRITERIA},
        "hard_flags": flags or [],
        "uncertainty": "low",
    })


def mock_labels(domains: list[str], occupations: list[str],
                dwa_ids: list[str]) -> str:
    return json.dumps({
        "primary_domain": domains[0] if domains else None,
        "participant_domains": domains[:1],
        "occupations": occupations[:2],
        "dwa_types": dwa_ids[:3],
        "primary_pattern": "distributed_evidence_reconciliation",
        "secondary_patterns": ["producer_consumer"],
        "confidence": "medium",
        "unknown_reason": None,
        "evidence": "mock labeler",
    })


def mock_audit() -> str:
    return json.dumps({
        "roles_assessment": [],
        "boundary_assessment": "insufficient evidence either way",
        "dependency_assessment": "proposed composition, unverified",
        "terminal_feasibility_assessment": "plausible",
        "overall": "insufficient",
        "confidence": "low",
        "limitations": "mock audit",
    })


class CyclingMockTransport(MockTransport):
    """Generation batches cycle through distinct mock seeds; judge/label/audit
    calls get fixed responses. Used by offline tests and the mock smoke run.
    """

    def __init__(self, batch_size: int = 5, judge_score: int = 3,
                 critic_score: int = 3):
        self.batch_size = batch_size
        self.judge_score = judge_score
        self.critic_score = critic_score
        self._gen_offset = 0
        super().__init__({}, default="{}")

    def __call__(self, request, headers, call_key):  # type: ignore[override]
        self.calls.append((call_key, request))
        if ":gen" in call_key and "repair" not in call_key:
            body = mock_seed_batch(self.batch_size, self._gen_offset)
            if ":D:" in call_key or ":E:" in call_key:
                import re
                refs = re.findall(r"\[(TS-[\d.\-]+)\] occupation=(.*?) domain=", request["messages"][-1]["content"])
                if refs:
                    seeds = json.loads(body)
                    for seed in seeds:
                        for i, role in enumerate(seed["roles"]):
                            cite, occ = refs[i % len(refs)]
                            role["occupation"] = occ
                            role["responsibilities"] += f" [{cite}]"
                    body = json.dumps(seeds)
            self._gen_offset += self.batch_size
        elif ":planner" in call_key:
            body = mock_planner()
        elif ":critic" in call_key:
            body = mock_critic(self.critic_score)
        elif call_key.startswith("judge:"):
            blind_id = call_key.split(":")[1]
            body = mock_judge(blind_id, self.judge_score)
        elif call_key.startswith("label:"):
            body = mock_labels(
                ["Business and Financial Operations", "Healthcare"],
                ["Chief Executives", "Medical and Health Services Managers"],
                ["4.A.4.b.4.I09.D02"])
        elif call_key.startswith("audit:"):
            body = mock_audit()
        else:
            body = "{}"
        return {
            "id": f"mock-{call_key}",
            "choices": [{"message": {"content": body}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 200,
                      "total_tokens": 300},
        }