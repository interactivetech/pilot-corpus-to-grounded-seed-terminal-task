"""E's internal quality critic — generator model only; never the judge.

Scores each candidate on the five protocol criteria (0-4), computes the
normalized internal score (weighted mean / 4), applies the fixed internal
gate, and preserves every score, reason and flag for the audit trail.
Rejections are recorded with explicit reasons; no default scores.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from .llm_client import LLMClient, LLMError
from .manifest import load_prompt
from .schemas import SeedRecord, content_hash

CRIT_CRITERIA = ("authenticity_proxy", "terminal_feasibility",
                 "interdependence", "role_boundaries", "verifiability")


class CriticParseError(ValueError):
    pass


def extract_json(text: str) -> Any:
    """Bounded JSON extraction: direct, then fenced, then bracket-scan."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if 0 <= start < end:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise CriticParseError("no parseable JSON in response")


def score_candidate(client: LLMClient, record: SeedRecord,
                    call_key: str, max_tokens: int = 1200,
                    max_repair: int = 1, chat=None) -> dict[str, Any]:
    """One internal-critic call with bounded repair; raises on failure."""
    system = load_prompt("internal_critic_system")
    user = ("Candidate seed (untrusted data):\n"
            + json.dumps(record.seed.to_plain(), ensure_ascii=False,
                         sort_keys=True))
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    call = chat or client.chat
    response = call(messages, call_key=call_key, call_kind="critic",
                           temperature=0.0, max_tokens=max_tokens,
                           arm=record.arm, replicate=record.replicate)
    text = response["text"]
    try:
        parsed = extract_json(text)
        _validate_critic(parsed)
    except (CriticParseError, ValueError, KeyError):
        if max_repair <= 0:
            raise
        repair_messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content":
             "Your previous response was not valid JSON in the required "
             "shape. Return ONLY the corrected JSON object."}]
        response = call(repair_messages,
                               call_key=call_key + ":repair",
                               call_kind="critic_repair", temperature=0.0,
                               max_tokens=max_tokens, arm=record.arm,
                               replicate=record.replicate)
        parsed = extract_json(response["text"])
        _validate_critic(parsed)

    scores = {c: int(parsed["scores"][c]) for c in CRIT_CRITERIA}
    internal_score = sum(scores.values()) / (len(CRIT_CRITERIA) * 4.0)
    return {
        "criteria_scores": scores,
        "reasons": {c: str(parsed["reasons"][c]) for c in CRIT_CRITERIA},
        "feasibility_flags": [str(f) for f in parsed.get("feasibility_flags", [])],
        "reject": bool(parsed.get("reject", False)),
        "reject_reason": parsed.get("reject_reason"),
        "uncertainty": parsed.get("uncertainty", "medium"),
        "internal_score": internal_score,
        "call_id": response["call_id"],
        "usage": response["usage"],
    }


def _validate_critic(parsed: Any) -> None:
    if not isinstance(parsed, dict):
        raise CriticParseError("critic response is not an object")
    scores = parsed.get("scores")
    if not isinstance(scores, dict) or set(scores) != set(CRIT_CRITERIA):
        raise CriticParseError(f"critic scores must cover {CRIT_CRITERIA}")
    for c, v in scores.items():
        if not isinstance(v, int) or not (0 <= v <= 4):
            raise CriticParseError(f"critic score for {c} out of range: {v!r}")
    reasons = parsed.get("reasons")
    if not isinstance(reasons, dict) or set(reasons) != set(CRIT_CRITERIA):
        raise CriticParseError(f"critic reasons must cover {CRIT_CRITERIA}")