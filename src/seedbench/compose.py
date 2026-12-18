"""D/E shared occupational retrieval and workflow composition inputs.

D and E use the SAME retrieval and composition contract (identical prompts,
identical source pool, identical taxonomy-based batch allocation); only
internal scoring and diversity-aware selection differ (EXPERIMENT_1.md §2).

Retrieval is deterministic: the digital pool is bucketed by occupation;
strata (undercovered domains/occupations from selection so far, initially
seeded-RNG-sampled underrepresented occupations) drive which occupations are
retrieved per batch. Retrieved statements carry stable IDs
("TS-<soc>-<task_id>") used as provenance citations.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Optional

from .schemas import CorpusTask
from .taxonomy import TaxonomyIndex

MAX_TASKS_PER_BATCH = 6  # bounded retrieval: small complementary set


class CorpusRetriever:
    def __init__(self, pool: list[CorpusTask], taxonomy: TaxonomyIndex,
                 rng_seed: int):
        self.pool = pool
        self.taxonomy = taxonomy
        self.rng = random.Random(rng_seed)
        self.by_occupation: dict[str, list[CorpusTask]] = defaultdict(list)
        for rec in pool:
            if rec.occupation_id:
                self.by_occupation[rec.occupation_id].append(rec)
        self.occupations = sorted(self.by_occupation)
        self._domain_cache: dict[str, str] = {}

    def _sample_target_occupations(self, n: int,
                                   avoid: set[str]) -> list[str]:
        candidates = [o for o in self.occupations if o not in avoid]
        if not candidates:
            candidates = self.occupations
        # underrepresented: prefer occupations with fewer prior retrievals
        pick = self.rng.sample(candidates, min(n, len(candidates)))
        return sorted(pick)

    def retrieve_batch(self, selected_labels: list[dict[str, Any]],
                       avoid_occupations: Optional[set[str]] = None,
                       ) -> dict[str, Any]:
        """Deterministic bounded retrieval for one composition batch."""
        strata = self.taxonomy.undercovered_strata(selected_labels, top_k=3)
        target_domains = [s["label"] for s in strata
                          if s["stratum"] == "domain" and s["label"]]
        # occupations: sample within target domains when possible
        n_occ = 2
        if target_domains:
            domain_occs = [
                o for o in self.occupations
                if self.pool_by_occ_domain(o) in target_domains]
            rng = random.Random(self.rng.random())
            occs = rng.sample(
                domain_occs or self.occupations,
                min(n_occ, len(domain_occs or self.occupations)))
        else:
            occs = self._sample_target_occupations(n_occ, avoid_occupations or set())
        tasks: list[CorpusTask] = []
        for occ in sorted(occs):
            bucket = sorted(self.by_occupation.get(occ, []),
                            key=lambda r: r.source_task_id)
            if not bucket:
                continue
            rng = random.Random(f"{self.rng.random()}:{occ}")
            take = bucket if len(bucket) <= 2 else rng.sample(bucket, 2)
            tasks.extend(sorted(take, key=lambda r: r.source_task_id))
        # top up to the bounded maximum with complementary same-family tasks
        if len(tasks) < MAX_TASKS_PER_BATCH:
            families = {self.pool_by_occ_domain(t.occupation_id or "")
                        for t in tasks}
            extra = [t for t in sorted(self.pool, key=lambda r: r.source_task_id)
                     if t not in tasks
                     and self.pool_by_occ_domain(t.occupation_id or "") in families]
            rng = random.Random(self.rng.random())
            tasks.extend(rng.sample(extra, min(MAX_TASKS_PER_BATCH - len(tasks),
                                               len(extra))))
        tasks = tasks[:MAX_TASKS_PER_BATCH]
        return {
            "strata": strata,
            "target_domains": target_domains,
            "tasks": tasks,
            "task_ids": [t.source_task_id for t in tasks],
        }

    def pool_by_occ_domain(self, occupation_id: str) -> str:
        if occupation_id not in self._domain_cache:
            rec = next((r for r in self.pool
                        if r.occupation_id == occupation_id), None)
            self._domain_cache[occupation_id] = (
                rec.domain_id if rec and rec.domain_id else "unknown")
        return self._domain_cache[occupation_id]


def format_corpus_records(tasks: list[CorpusTask]) -> str:
    """Render retrieved statements with stable citation IDs and labels."""
    lines = []
    for t in tasks:
        cite = f"TS-{t.occupation_id}-{t.source_task_id.rsplit(':', 1)[-1]}"
        lines.append(
            f"[{cite}] occupation={t.occupation_label} "
            f"domain={t.domain_id} dwa={','.join(t.dwa_ids[:4])}\n"
            f"  statement: {t.statement}")
    return "\n".join(lines)


def citation_to_task_id(citation: str) -> Optional[str]:
    """Map a prompt citation back to a corpus source_task_id (validated)."""
    parts = citation.split("-")
    if len(parts) < 3 or parts[0] != "TS":
        return None
    task_id = parts[-1]
    soc = "-".join(parts[1:-1])
    return f"30.0:{soc}:{task_id}"