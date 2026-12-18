"""Canonical taxonomy index: family/occupation/DWA/skill, multi-label mapping,
normalized labels, and deterministic bounded retrieval used by both the
generator arms (C/D/E targets) and the blinded independent labeler.

The index is frozen at ingest time; labeler outputs are validated against it
programmatically (invalid values remain unknown after bounded repair).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

from . import ingest
from .schemas import CorpusTask, DEPENDENCY_PATTERNS


class TaxonomyIndex:
    def __init__(self, families: dict[str, list[str]],
                 dwa_reference: dict[str, dict[str, str]],
                 skills: Any):
        self.families = families                      # family -> [titles]
        self.family_of: dict[str, str] = {
            title: fam for fam, titles in families.items() for title in titles}
        self.dwa_reference = dwa_reference            # dwa id -> row
        self.skills = skills
        self._validate_ids()

    def _validate_ids(self) -> None:
        dwa_re = re.compile(r"^\d\.[A-Z]\.\d(?:\.[a-z0-9]+)*\.I\d+\.D\d+$")
        for dwa_id in self.dwa_reference:
            if not dwa_re.match(dwa_id):
                raise ValueError(f"unexpected DWA id format: {dwa_id}")

    # ------------------------------------------------------------ queries

    def all_families(self) -> list[str]:
        return sorted(self.families)

    def all_occupations(self) -> list[str]:
        return sorted(self.family_of)

    def dwa_titles(self) -> dict[str, str]:
        return {k: v.get("DWA Title", "") for k, v in self.dwa_reference.items()}

    def label_task(self, task: CorpusTask) -> dict[str, Any]:
        """Multi-label mapping of a corpus task (generator-side provenance)."""
        labels: dict[str, Any] = {"domain": task.domain_id,
                                  "occupation": task.occupation_label,
                                  "dwa_ids": list(task.dwa_ids)}
        labels["valid"] = bool(task.domain_id)
        return labels

    # -------------------------------------------------- bounded retrieval

    @staticmethod
    def _normalize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower())) - {
            "the", "and", "for", "with", "from", "that", "this", "are", "was",
            "will", "have", "has", "their", "into", "using", "used", "other",
        }

    def retrieve_candidates(self, query_text: str, n_domains: int = 8,
                            n_occupations: int = 12, n_dwas: int = 12,
                            ) -> dict[str, list[str]]:
        """Deterministic token-overlap retrieval of canonical candidate lists.

        Used for the blinded labeler's bounded candidate lists and for E's
        undercovered-stratum targeting. Ties broken lexicographically.
        """
        q = self._normalize(query_text)

        def score(label: str) -> tuple[float, str]:
            lt = self._normalize(label)
            overlap = len(q & lt)
            return (overlap / max(1, len(lt) ** 0.5), label)

        fam_scores = sorted(
            ((score(f)[0], f) for f in self.all_families()), reverse=True)
        occ_scores = sorted(
            ((score(o)[0], o) for o in self.all_occupations()), reverse=True)
        dwa_scores = sorted(
            ((score(t)[0], did) for did, t in self.dwa_titles().items() if t),
            reverse=True)
        return {
            "domains": [f for _, f in fam_scores[:n_domains]],
            "occupations": [o for _, o in occ_scores[:n_occupations]],
            "dwa_ids": [d for _, d in dwa_scores[:n_dwas]],
            "dwa_titles": {d: self.dwa_titles()[d] for _, d in dwa_scores[:n_dwas]},
        }

    def undercovered_strata(self, selected_labels: Iterable[dict[str, Any]],
                            top_k: int = 5) -> list[dict[str, Any]]:
        """Domain/occupation strata with the lowest selection counts."""
        fam_counts: Counter = Counter()
        occ_counts: Counter = Counter()
        for lab in selected_labels:
            if lab.get("domain"):
                fam_counts[lab["domain"]] += 1
            if lab.get("occupation"):
                occ_counts[lab["occupation"]] += 1
        fam_gaps = sorted(
            ((fam_counts.get(f, 0), f) for f in self.all_families()))
        return [
            {"stratum": "domain", "label": f, "count": c}
            for c, f in fam_gaps[:top_k]
        ] + [
            {"stratum": "occupation", "label": o, "count": c}
            for c, o in sorted((occ_counts.get(o, 0), o)
                               for o in self.all_occupations())[:top_k]
        ]


def build_index() -> TaxonomyIndex:
    taxonomy = ingest.load_domain_taxonomy()
    return TaxonomyIndex(taxonomy, ingest.parse_dwa_reference(),
                         json.loads(ingest.CORE_FILES["taxonomy_skill.json"]
                                     .read_text()))