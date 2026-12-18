"""Trace source use, not mere exposure. Occupational statements support activities,
not evidence of collaboration edges: every proposed edge remains a hypothesis."""
from __future__ import annotations

import re
from typing import Any

from .schemas import CorpusTask

CITATION = re.compile(r"TS-\d{2}-\d{4}\.\d{2}-\d+")


def citation_id(source_id: str) -> str:
    _, soc, task = source_id.split(":")
    return f"TS-{soc}-{task}"


def canonical_title(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", title.casefold()))


def trace_seed(seed: dict, sources: list[CorpusTask], taxonomy: Any) -> dict:
    """Return role-specific source records; exact citation+occupation checks are
    structural, not semantic entailment. Do not claim evidence for dependencies."""
    lookup = {citation_id(s.source_task_id): s for s in sources}
    canon = {canonical_title(t): t for t in taxonomy.all_occupations()}
    roles, errors, used = [], [], set()
    domains, occupations, dwas = set(), set(), set()
    for role in seed.get("roles", []):
        rid = role["id"]
        occ = canon.get(canonical_title(role["occupation"]))
        if occ:
            occupations.add(occ)
            if taxonomy.family_of.get(occ):
                domains.add(taxonomy.family_of[occ])
        cites = sorted(set(CITATION.findall(role["responsibilities"])))
        linked = []
        for cite in cites:
            rec = lookup.get(cite)
            if rec is None:
                errors.append(f"{rid}:citation_not_retrieved:{cite}")
            elif canonical_title(rec.occupation_label or "") != canonical_title(role["occupation"]):
                errors.append(f"{rid}:occupation_mismatch:{cite}")
            else:
                used.add(rec.source_task_id)
                linked.append(rec.model_dump())
                dwas.update(rec.dwa_ids)
                if rec.domain_id:
                    domains.add(rec.domain_id)
        if not linked:
            errors.append(f"{rid}:no_matching_source")
        roles.append({"role_id": rid, "occupation": role["occupation"], "canonical_occupation": occ,
                      "citations": cites, "matched_sources": linked})
    edges = [{"from": d.get("from_role", d.get("from")), "to": d.get("to_role", d.get("to")),
              "type": d["type"], "handoff": d["handoff"], "why_required": d["why_required"],
              "evidence_status": "hypothesis_not_independently_substantiated"}
             for d in seed.get("dependencies", [])]
    return {"roles": roles, "dependency_hypotheses": edges, "errors": errors,
            "valid_citations": bool(roles) and not errors, "used_source_ids": sorted(used),
            "labels": {"domains": sorted(domains), "occupations": sorted(occupations), "dwas": sorted(dwas)}}
