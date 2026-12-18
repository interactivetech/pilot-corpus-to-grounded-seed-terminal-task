"""Random blind IDs, reproducible evaluation shuffle, and a secure separate
mapping. The mapping file stays local (private/) and is never sent to the
judge; blind payloads are asserted free of metadata leakage.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .normalize import normalize_for_judge


def build_blind_set(selected_records: list[dict[str, Any]],
                    rng_seed: int, max_words: int) -> tuple[list[dict], list[dict]]:
    """Assign blind IDs and shuffle evaluation order.

    Returns (blind_seeds, mapping_rows). blind_seeds contain ONLY blind_id
    and normalized substantive seed content. mapping_rows map blind_id ->
    (arm, replicate, candidate_id) and are written to the private mapping.
    """
    rng = random.Random(rng_seed)
    items = list(selected_records)
    rng.shuffle(items)
    blind_seeds: list[dict] = []
    mapping: list[dict] = []
    for i, rec in enumerate(items):
        blind_id = f"B{i+1:04d}"
        body = normalize_for_judge(rec["seed"], max_words)
        blind_seeds.append({"blind_id": blind_id, "seed": body})
        mapping.append({
            "blind_id": blind_id,
            "arm": rec["arm"],
            "replicate": rec["replicate"],
            "candidate_id": rec["candidate_id"],
        })
    return blind_seeds, mapping


def assert_payload_clean(payload: dict) -> None:
    """Hard assertion: judge payload carries no metadata leakage."""
    text = json.dumps(payload, ensure_ascii=False)
    for forbidden in ("arm", "replicate", "candidate_id", "internal_scores",
                      "generator_labels", "source_evidence_ids", "source_records", "grounding_trace", "prompt_hash",
                      "experiment_id", "call_id", "content_hash"):
        # keys, not substrings inside prose
        if f'"{forbidden}"' in text:
            raise ValueError(f"judge payload leaks metadata key: {forbidden}")


def write_mapping(path: Path, mapping: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in mapping:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_mapping(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["blind_id"] in out:
                raise ValueError(f"duplicate blind_id in mapping: {row['blind_id']}")
            out[row["blind_id"]] = row
    return out