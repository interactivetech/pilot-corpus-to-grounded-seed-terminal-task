"""Digitally feasible pool construction with an inclusion audit.

Primary pool = strictly DIGITAL official labels (5,661 tasks at time of
writing). PHYSICAL and unlabeled records are EXCLUDED from the primary pool
but preserved with explicit reasons; UNKNOWN is never treated as PHYSICAL.
Proxy (inferred) labels would be explicitly tagged and are not used here.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from .schemas import CorpusTask


def build_digital_pool(records: Iterable[CorpusTask]) -> dict[str, Any]:
    pool: list[CorpusTask] = []
    audit: Counter = Counter()
    excluded_examples: dict[str, list[str]] = {"PHYSICAL": [], "UNKNOWN": []}
    for rec in records:
        if rec.digital_label == "DIGITAL" and rec.label_provenance == "official":
            pool.append(rec)
            audit["included_digital_official"] += 1
        elif rec.digital_label == "PHYSICAL":
            audit["excluded_physical"] += 1
            if len(excluded_examples["PHYSICAL"]) < 3:
                excluded_examples["PHYSICAL"].append(rec.source_task_id)
        elif rec.digital_label == "UNKNOWN":
            audit["excluded_unknown_label"] += 1
            if len(excluded_examples["UNKNOWN"]) < 3:
                excluded_examples["UNKNOWN"].append(rec.source_task_id)
        else:  # proxy labels are not part of the primary pool by design
            audit["excluded_proxy_label"] += 1

    occupations = {r.occupation_id for r in pool}
    dwa_links = sum(len(r.dwa_ids) for r in pool)
    distinct_dwas = {d for r in pool for d in r.dwa_ids}
    pairs = {(r.occupation_id, d) for r in pool for d in r.dwa_ids}
    summary = {
        "included": len(pool),
        "excluded_counts": dict(audit),
        "exclusion_reasons": {
            "PHYSICAL": "official PHYSICAL label; excluded from primary pool",
            "UNKNOWN": "blank annotation label preserved as UNKNOWN; not "
                       "imputed to PHYSICAL; excluded from primary pool",
            "proxy": "inferred labels require a predeclared sensitivity study",
        },
        "distinct_occupations": len(occupations),
        "dwa_links": dwa_links,
        "distinct_dwas": len(distinct_dwas),
        "distinct_occupation_dwa_pairs": len(pairs),
        "tasks_missing_dwa": sum(1 for r in pool if not r.dwa_ids),
        "excluded_examples": excluded_examples,
        "note": "Pre-filter counts; not GraphForge replication counts.",
    }
    return {"pool": pool, "summary": summary}


def digital_pool_summary(pool: list[CorpusTask]) -> dict[str, Any]:
    return build_digital_pool(pool)["summary"]