"""Uniform schema/word-count normalization and deterministic content-only
preparation for blinded evaluation.

Removes method metadata, source URLs, generated scores, source IDs, run IDs
and obvious method-revealing prose. Substantive task content is preserved
(including occupations even though they imply taxonomic labels); no
paraphrasing or quality enhancement.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .schemas import seed_body_word_count

# strings that would reveal the generating method or leak pipeline internals
_LEAK_PATTERNS = (
    re.compile(r"\[TS-[^\]]*\]"),
    re.compile(r"\bTS-\d{2}-\d{4}\.\d{2}-\d+\b"),          # corpus citations
    re.compile(r"O\*NET[- ]SOC", re.IGNORECASE),
    re.compile(r"\b\d{2}-\d{4}\.\d{2}\b"),                  # raw SOC codes
    re.compile(r"\barm\s*[A-E]\b"),
    re.compile(r"source_task_id", re.IGNORECASE),
    re.compile(r"prompt_hash|call_id|content_hash", re.IGNORECASE),
    re.compile(r"https?://\S+"),
)


class NormalizationError(ValueError):
    pass


def _strip_leaks(obj: Any) -> Any:
    """Deterministically strip method-revealing substrings from content.

    Per EXPERIMENT_1.md §4 normalization strips source IDs and obvious
    method-revealing prose while preserving substantive task content; it
    never paraphrases or enhances quality.
    """
    if isinstance(obj, str):
        text = obj
        for pattern in _LEAK_PATTERNS:
            text = pattern.sub(" ", text)
        return re.sub(r"\s{2,}", " ", text).strip()
    if isinstance(obj, list):
        return [_strip_leaks(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _strip_leaks(v) for k, v in obj.items()}
    return obj


def normalize_for_judge(seed_body: dict[str, Any], max_words: int) -> dict:
    """Content-only deterministic normalization; raises on residual leaks."""
    body = json.loads(json.dumps(seed_body))  # deep copy via JSON
    # strip any metadata-like keys that must never reach the judge
    for key in ("arm", "replicate", "candidate_id", "internal_scores",
                "generator_labels", "source_evidence_ids", "source_records", "grounding_trace", "cluster_id",
                "selection_rank", "target_slot", "content_hash", "status",
                "failure_codes", "repairs", "usage", "latency_ms", "rng_seed",
                "experiment_id", "batch", "raw_body"):
        body.pop(key, None)
    body = _strip_leaks(body)
    text = json.dumps(body, ensure_ascii=False)
    for pattern in _LEAK_PATTERNS:
        if pattern.search(text):
            raise NormalizationError(
                f"residual method-leaking content: {pattern.pattern}")
    words = seed_body_word_count(body)
    if words > max_words:
        raise NormalizationError(
            f"seed exceeds uniform word cap: {words} > {max_words}")
    return body


def seeds_equal_content(a: dict, b: dict) -> bool:
    """Near-exact content equality used for duplicate checks at eval time."""
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == \
        json.dumps(b, sort_keys=True, ensure_ascii=False)