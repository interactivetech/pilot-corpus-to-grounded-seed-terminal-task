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
        # Scheduler uses eligible domains, randomizes ties, and tracks source
        # coverage independently of generated candidates.
        from collections import Counter
        counts = Counter(d for row in selected_labels for d in
                         (row.get("domains") or [row.get("domain")]) if d)
        eligible = sorted({self.pool_by_occ_domain(o) for o in self.occupations})
        if not eligible:
            return {"strata": [], "target_domains": [], "tasks": [], "task_ids": []}
        min_count = min(counts[d] for d in eligible)
        target = self.rng.choice([d for d in eligible if counts[d] == min_count])
        anchor_occ = self.rng.choice([o for o in self.occupations
                                       if self.pool_by_occ_domain(o) == target])
        anchor = self.rng.choice(sorted(self.by_occupation[anchor_occ],
                                        key=lambda r: r.source_task_id))
        # Lexical/DWA affinity is a retrieval heuristic, not a proven workflow.
        tokens = self.taxonomy._normalize(anchor.statement)
        dwas = set(anchor.dwa_ids)
        ranked = []
        for rec in self.pool:
            if rec.source_task_id == anchor.source_task_id:
                continue
            rt = self.taxonomy._normalize(rec.statement)
            overlap = len(tokens & rt) / max(1, (len(tokens)*len(rt))**0.5)
            shared_dwa = bool(dwas & set(rec.dwa_ids))
            score = overlap + 0.25 * shared_dwa
            if score > 0:
                ranked.append((score, self.rng.random(), rec))
        ranked.sort(key=lambda x: (-x[0], x[1], x[2].source_task_id))
        tasks = [anchor]
        represented = {anchor.occupation_id}
        for _, _, rec in ranked:
            if rec.occupation_id not in represented:
                tasks.append(rec)
                represented.add(rec.occupation_id)
            if len(tasks) >= min(3, MAX_TASKS_PER_BATCH):
                break
        for _, _, rec in ranked:
            if len(tasks) >= MAX_TASKS_PER_BATCH:
                break
            if rec not in tasks:
                tasks.append(rec)
        # A tiny fixture may have no affinity; don't invent supporting links.
        return {"strata": [{"stratum":"domain","label":target,"count":counts[target]}],
                "target_domains": [target], "tasks": tasks,
                "task_ids": [t.source_task_id for t in tasks],
                "anchor_id": anchor.source_task_id,
                "retrieval_method": "shared_task_terms_and_dwa_affinity"}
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