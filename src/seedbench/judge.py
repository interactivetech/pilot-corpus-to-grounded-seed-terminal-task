"""Stateless independent evaluation: blinded judging with repetitions,
bounded parse repair, hard-flag adjudication, independent labeling and the
evidence audit.

Hard constraints:
- This module receives ONLY the judge client (role="judge"); construction
  fails if given a generator client. No evaluation output ever flows back
  into any generation arm.
- Every raw judge response and parsed score is stored; malformed responses
  become explicit missing (never score zero) after bounded repair.
- Repetitions are aggregated into ONE seed observation (repeats are not
  independent samples); disagreement on hard flags triggers a third blind
  adjudication pass with majority vote.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from . import clustering
from .candidate_quality import CriticParseError, extract_json
from .llm_client import LLMClient, LLMError
from .manifest import RunManifest, load_prompt, render_prompt
from .schemas import (CRITERIA, DEPENDENCY_PATTERNS, IndependentLabels,
                      JudgeScores)


class JudgeSetupError(RuntimeError):
    pass


class JudgePanel:
    def __init__(self, client: LLMClient, temperature: float = 0.0,
                 repeats: int = 2, max_repair: int = 1):
        if client.role != "judge":
            raise JudgeSetupError(
                "judge panel must use a judge-role client only; generator "
                "access is forbidden to prevent evaluation leakage")
        self.client = client
        self.temperature = temperature
        self.repeats = repeats
        self.max_repair = max_repair

    # ------------------------------------------------------------- scoring

    def score_seed(self, blind_seed: dict, *, manifest: Optional[RunManifest] = None,
                   ) -> dict[str, Any]:
        """Run `repeats` independent judge calls; returns parsed records."""
        blind_id = blind_seed["blind_id"]
        system = render_prompt("judge_system", blind_id=blind_id)
        user = render_prompt("judge_user",
            blind_id=blind_id,
            seed_json=json.dumps(blind_seed["seed"], ensure_ascii=False,
                                 sort_keys=True))
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        repeats_out: list[dict[str, Any]] = []
        for rep in range(self.repeats):
            call_key = f"judge:{blind_id}:rep{rep}"
            if manifest and manifest.call_done(call_key):
                repeats_out.append({"blind_id": blind_id, "repeat": rep,
                                    "status": "missing_resume_gap",
                                    "raw_text": None})
                continue
            try:
                response = self.client.chat(
                    messages, call_key=call_key, call_kind="judge",
                    temperature=self.temperature, max_tokens=2048)
            except LLMError as exc:
                repeats_out.append({"blind_id": blind_id, "repeat": rep,
                                    "status": "missing",
                                    "error": str(exc)[:200], "raw_text": None})
                continue
            raw_text = response["text"]
            parsed = self._parse_with_repair(
                blind_id, rep, messages, raw_text, call_key, manifest)
            repeats_out.append({
                "blind_id": blind_id, "repeat": rep,
                "status": "parsed" if parsed else "missing",
                "raw_text": raw_text, "parsed": parsed,
                "call_id": response.get("call_id"),
                "usage": response.get("usage"),
            })
            if manifest:
                manifest.register_call(call_key, "judge")
        # hard-flag adjudication on disagreement
        repeats_out = self._adjudicate(blind_id, messages, repeats_out, manifest)
        return {"blind_id": blind_id, "repeats": repeats_out}

    def _parse_with_repair(self, blind_id: str, rep: int,
                           messages: list[dict], raw_text: str,
                           call_key: str,
                           manifest: Optional[RunManifest]) -> Optional[dict]:
        try:
            return self._validate(extract_json(raw_text), blind_id)
        except (CriticParseError, ValueError, KeyError):
            if self.max_repair <= 0:
                return None
            repair_key = call_key + ":repair"
            repair_messages = messages + [
                {"role": "assistant", "content": raw_text},
                {"role": "user", "content":
                 "Your previous response was not valid JSON in the required "
                 "shape. Return ONLY the corrected JSON object."}]
            try:
                if manifest and manifest.call_done(repair_key):
                    return None
                response = self.client.chat(
                    repair_messages, call_key=repair_key,
                    call_kind="judge_repair", temperature=self.temperature,
                    max_tokens=2048)
                if manifest:
                    manifest.register_call(repair_key, "judge_repair")
                return self._validate(extract_json(response["text"]), blind_id)
            except (LLMError, CriticParseError, ValueError, KeyError):
                return None  # explicit missing after bounded repair

    @staticmethod
    def _validate(parsed: Any, blind_id: str) -> dict:
        if not isinstance(parsed, dict):
            raise CriticParseError("judge response is not an object")
        scores = JudgeScores(blind_id=blind_id,
                             scores=parsed.get("scores") or {},
                             reasons=parsed.get("reasons") or {},
                             hard_flags=parsed.get("hard_flags") or [],
                             uncertainty=parsed.get("uncertainty", "medium"))
        return scores.model_dump()

    def _adjudicate(self, blind_id: str, messages: list[dict],
                    repeats_out: list[dict],
                    manifest: Optional[RunManifest]) -> list[dict]:
        parsed = [r for r in repeats_out if r["status"] == "parsed"]
        if len(parsed) < 2:
            return repeats_out
        flag_sets = [tuple(sorted((r["parsed"] or {}).get("hard_flags", [])))
                     for r in parsed]
        if len(set(flag_sets)) <= 1:
            return repeats_out
        # disagreement: third blind adjudication pass, majority vote
        adj_key = f"judge:{blind_id}:adjudicate"
        if manifest and manifest.call_done(adj_key):
            return repeats_out
        adj_messages = messages + [
            {"role": "user", "content":
             "Two previous evaluations disagreed on hard-failure flags. "
             "Re-evaluate the same seed from scratch and report the hard "
             "flags you can defend from the seed text. Return ONLY the JSON."}]
        try:
            response = self.client.chat(adj_messages, call_key=adj_key,
                                        call_kind="judge_adjudication",
                                        temperature=0.0, max_tokens=2048)
            if manifest:
                manifest.register_call(adj_key, "judge_adjudication")
            adj = self._validate(extract_json(response["text"]), blind_id)
            adj_flags = set(adj.get("hard_flags", []))
            votes = [set(fs) for fs in flag_sets] + [adj_flags]
            counts: Counter = Counter()
            for v in votes:
                for f in v:
                    counts[f] += 1
            threshold = (len(votes) + 1) // 2  # majority
            resolved = sorted(f for f, n in counts.items() if n >= threshold)
            for r in repeats_out:
                if r["status"] == "parsed":
                    r["adjudicated_hard_flags"] = resolved
            return repeats_out
        except (LLMError, CriticParseError, ValueError, KeyError):
            return repeats_out

    # ------------------------------------------------------------ labeling

    def label_seed(self, blind_seed: dict, candidates: dict[str, list[str]],
                   *, manifest: Optional[RunManifest] = None
                   ) -> dict[str, Any]:
        """Independent blinded taxonomy labeling with validated candidates."""
        blind_id = blind_seed["blind_id"]
        call_key = f"label:{blind_id}"
        if manifest and manifest.call_done(call_key):
            return {"blind_id": blind_id, "valid": False,
                    "unknown_reason": "resume_gap"}
        user = render_prompt("labeler_user",
            blind_id=blind_id,
            seed_json=json.dumps(blind_seed["seed"], ensure_ascii=False,
                                 sort_keys=True),
            domains="\n".join(candidates["domains"]),
            occupations="\n".join(candidates["occupations"]),
            dwas="\n".join(f"{i}: {candidates.get('dwa_titles', {}).get(i, '')}" for i in candidates["dwa_ids"]))
        messages = [{"role": "system",
               "content": render_prompt("labeler_system", blind_id=blind_id)},
                    {"role": "user", "content": user}]
        try:
            response = self.client.chat(messages, call_key=call_key,
                                        call_kind="labeler",
                                        temperature=0.0, max_tokens=1200)
            if manifest:
                manifest.register_call(call_key, "labeler")
        except LLMError as exc:
            return {"blind_id": blind_id, "valid": False,
                    "unknown_reason": f"judge_unavailable: {str(exc)[:100]}"}
        try:
            parsed = extract_json(response["text"])
        except CriticParseError:
            return {"blind_id": blind_id, "valid": False,
                    "unknown_reason": "parse_failure"}
        # programmatic validation against frozen taxonomy IDs; invalid values
        # remain unknown after bounded (zero) retries beyond this validation
        valid_domains = set(candidates["domains"]) | {None}
        valid_occs = set(candidates["occupations"])
        valid_dwas = set(candidates["dwa_ids"])
        labels = IndependentLabels(
            blind_id=blind_id,
            primary_domain=parsed.get("primary_domain") if parsed.get("primary_domain") in valid_domains else None,
            participant_domains=[d for d in parsed.get("participant_domains", [])
                                 if d in valid_domains],
            occupations=[o for o in parsed.get("occupations", [])
                         if o in valid_occs],
            dwa_types=[d for d in parsed.get("dwa_types", [])
                       if d in valid_dwas],
            primary_pattern=parsed.get("primary_pattern")
            if parsed.get("primary_pattern") in DEPENDENCY_PATTERNS else None,
            secondary_patterns=[p for p in parsed.get("secondary_patterns", [])
                                if p in DEPENDENCY_PATTERNS],
            confidence=parsed.get("confidence", "medium"),
            unknown_reason=parsed.get("unknown_reason"),
        )
        dropped = (
            (labels.primary_domain not in valid_domains and
             labels.primary_domain is not None) or
            any(o not in valid_occs for o in parsed.get("occupations", [])) or
            any(d not in valid_dwas for d in parsed.get("dwa_types", []))
        )
        out = labels.model_dump()
        out["valid"] = not dropped and bool(out.get("primary_domain"))
        out["evidence"] = parsed.get("evidence")
        if dropped:
            out["unknown_reason"] = (out.get("unknown_reason") or "") + \
                " invalid taxonomy values dropped"
        return out

    # -------------------------------------------------------- evidence audit

    def audit_evidence(self, blind_seed: dict,
                       references: list[dict[str, str]], *,
                       manifest: Optional[RunManifest] = None) -> dict[str, Any]:
        """Separate blinded evidence audit with stable reference IDs only."""
        blind_id = blind_seed["blind_id"]
        call_key = f"audit:{blind_id}"
        if manifest and manifest.call_done(call_key):
            return {"blind_id": blind_id, "valid": False,
                    "unknown_reason": "resume_gap"}
        refs_text = "\n".join(
            f"[{r['ref_id']}] {r['text']}" for r in references)
        user = render_prompt("evidence_audit_user",
            blind_id=blind_id,
            seed_json=json.dumps(blind_seed["seed"], ensure_ascii=False,
                                 sort_keys=True),
            references=refs_text)
        messages = [
            {"role": "system",
             "content": render_prompt("evidence_audit_system",
                                        blind_id=blind_id)},
            {"role": "user", "content": user}]
        try:
            response = self.client.chat(messages, call_key=call_key,
                                        call_kind="evidence_audit",
                                        temperature=0.0, max_tokens=1500)
            if manifest:
                manifest.register_call(call_key, "evidence_audit")
        except LLMError as exc:
            return {"blind_id": blind_id, "valid": False,
                    "unknown_reason": f"judge_unavailable: {str(exc)[:100]}"}
        try:
            parsed = extract_json(response["text"])
        except CriticParseError:
            return {"blind_id": blind_id, "valid": False,
                    "unknown_reason": "parse_failure"}
        # citations must reference supplied IDs only
        supplied = {r["ref_id"] for r in references}
        cited = set()
        for role_assessment in parsed.get("roles_assessment", []) or []:
            cited.update(role_assessment.get("cited_refs", []) or [])
        out = {"blind_id": blind_id, "valid": True, **parsed}
        out["hallucinated_refs"] = sorted(cited - supplied)
        return out


# Cache one immutable sparse corpus index. Avoid rebuilding a dense
# document-by-vocabulary matrix for every seed.
_EVIDENCE_INDEX = {}
_EVIDENCE_LOCK = __import__("threading").Lock()


def retrieve_evidence(blind_seed: dict, corpus: list, n_refs: int = 5) -> list[dict[str, str]]:
    """Frozen corpus TF-IDF sparse cosine; identical for all methods."""
    import math
    from collections import Counter, defaultdict
    key = id(corpus)
    with _EVIDENCE_LOCK:
        stored = _EVIDENCE_INDEX.get(key)
        if stored is None or stored[0] is not corpus:
            counts = [Counter(clustering.tokenize(t.statement)) for t in corpus]
            df = Counter(term for c in counts for term in c)
            idf = {term:math.log((1+len(corpus))/(1+n))+1 for term,n in df.items()}
            inverted = defaultdict(list)
            for i,c in enumerate(counts):
                weights={t:(1+math.log(n))*idf[t] for t,n in c.items()}
                norm=math.sqrt(sum(v*v for v in weights.values())) or 1
                for term,v in weights.items():
                    inverted[term].append((i,v/norm))
            _EVIDENCE_INDEX.clear()
            _EVIDENCE_INDEX[key]=(corpus,idf,inverted)
        _,idf,inverted=_EVIDENCE_INDEX[key]
    seed=blind_seed["seed"]
    q=Counter(clustering.tokenize(clustering.seed_text(seed)))
    weights={t:(1+math.log(n))*idf[t] for t,n in q.items() if t in idf}
    norm=math.sqrt(sum(v*v for v in weights.values())) or 1
    scores=defaultdict(float)
    for term,v in weights.items():
        for i,w in inverted[term]:
            scores[i]+=v/norm*w
    order=sorted(scores,key=lambda i:(-scores[i],i))[:n_refs]
    return [{"ref_id":f"REF-{corpus[i].source_task_id}","text":corpus[i].statement}
            for i in order if scores[i]>0]
