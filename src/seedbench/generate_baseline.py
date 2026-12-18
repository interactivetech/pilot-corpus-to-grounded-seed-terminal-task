"""Arm generation orchestration for A-E with identical budgets and schemas.

Shared across arms (EXPERIMENT_1.md §2):
- same generator model, objective, output schema, token limit, requested count
- same candidate attempt ceiling: seeds_per_replicate * candidate_multiplier
- identical schema validation, exact-duplicate filtering and word cap
- identical truncation/retry rules (one bounded repair per call)
- no arm ever receives judge output; A gets no taxonomy/corpus data; C gets
  taxonomy labels but no occupational statements; D/E share retrieval and
  composition contract, differing only in internal scoring/selection.

Failure accounting: every batch/candidate failure gets an explicit code;
unfilled slots are recorded, never silently replenished.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import candidate_quality, clustering, compose, sampling, grounding
from .config import ExperimentConfig
from .llm_client import LLMClient, LLMError
from .manifest import RunManifest, load_prompt, render_prompt
from .schemas import (CRITERIA, SeedBody, SeedRecord, content_hash,
                      seed_body_word_count)
from .taxonomy import TaxonomyIndex

PATTERN_RULES = (
    # deterministic dependency-type -> pattern mapping (generator label, not
    # official taxonomy); documented for the report.
    (("approval",), "independent_approval"),
    (("resource",), "shared_resource_allocation"),
    (("feedback",), "iterative_co_design"),
    (("information",), "distributed_evidence_reconciliation"),
    (("action",), "producer_consumer"),
)


class GenerationError(RuntimeError):
    pass


def parse_seed_batch(text: str) -> list[dict[str, Any]]:
    """Extract a list of seed objects from a generation response."""
    from .candidate_quality import CriticParseError, extract_json
    try:
        parsed = extract_json(text)
    except CriticParseError as exc:
        raise GenerationError(f"unparseable batch response: {exc}") from exc
    if isinstance(parsed, dict):
        for key in ("seeds", "candidates", "results"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
    if not isinstance(parsed, list):
        raise GenerationError("batch response is not a list of seeds")
    return [p for p in parsed if isinstance(p, dict)]


LIST_FIELDS = ("private_evidence", "controlled_actions",
               "terminal_modalities", "deliverables", "success_criteria",
               "assumptions")


def bounded_schema_repair(body: Any) -> tuple[Any, list[str]]:
    """Identical bounded schema repair for every arm: coerce obvious type
    deviations (string where a list is required, object where a list of
    objects is required). NEVER rewrites task content; every applied repair
    is recorded. Anything else remains a schema failure."""
    repairs: list[str] = []
    if not isinstance(body, dict):
        return body, ["repair: not an object"]
    for field in LIST_FIELDS:
        if isinstance(body.get(field), str):
            body[field] = [body[field]]
            repairs.append(f"{field}: str_to_list")
    for field in ("roles", "dependencies"):
        if isinstance(body.get(field), dict):
            body[field] = [body[field]]
            repairs.append(f"{field}: dict_to_list")
    for role in body.get("roles") or []:
        if isinstance(role, dict):
            for field in ("private_evidence", "controlled_actions"):
                if isinstance(role.get(field), str):
                    role[field] = [role[field]]
                    repairs.append(f"role.{field}: str_to_list")
    return body, repairs


def validate_seed(body: dict[str, Any], max_words: int) -> tuple[Optional[SeedBody], list[str]]:
    """Deterministic schema validation; identical for all arms.

    The word cap is applied to the STRIPPED content (what the blinded judge
    would see), so passing seeds never fail downstream normalization.
    """
    from .normalize import _strip_leaks
    codes: list[str] = []
    try:
        seed = SeedBody.model_validate(body)
    except Exception as exc:
        return None, [f"schema_failure: {str(exc)[:200]}"]
    words = seed_body_word_count(_strip_leaks(seed.to_plain()))
    if words > max_words:
        codes.append(f"word_cap_exceeded:{words}>{max_words}")
    if codes:
        return None, codes
    return seed, []


def derive_pattern_labels(seed: SeedBody) -> list[str]:
    types = {d.type for d in seed.dependencies}
    labels: list[str] = []
    for needed, pattern in PATTERN_RULES:
        if all(t in types for t in needed) and pattern not in labels:
            labels.append(pattern)
    return labels or ["other_uncertain"]


class GenerationPipeline:
    def __init__(self, config: ExperimentConfig, manifest: RunManifest,
                 generator: LLMClient, taxonomy: TaxonomyIndex,
                 digital_pool: list, retriever: compose.CorpusRetriever,
                 max_tokens_per_call: int = 8192):
        self.config = config
        self.manifest = manifest
        self.gen = generator
        self.taxonomy = taxonomy
        self.pool = digital_pool
        self.retriever = retriever
        self.max_tokens_per_call = max_tokens_per_call
        self.tokens_used: dict[tuple[str, int], int] = defaultdict(int)
        self.calls_used: dict[tuple[str, int], int] = defaultdict(int)

    # ------------------------------------------------------------ helpers

    def _budget_ok(self, arm: str, replicate: int) -> bool:
        cap = self.config.max_generation_tokens_per_method_per_replicate
        if cap is None:
            return True
        return self.tokens_used[(arm, replicate)] < cap

    def _charge(self, arm: str, replicate: int, response: dict) -> None:
        usage = response.get("usage", {})
        self.tokens_used[(arm, replicate)] += int(usage.get("total_tokens", 0))
        self.calls_used[(arm, replicate)] += 1

    def _call(self, arm: str, replicate: int, call_key: str, kind: str,
              messages: list[dict[str, str]], temperature: float,
              max_tokens: int) -> dict[str, Any]:
        if not self._budget_ok(arm, replicate):
            raise GenerationError("budget_exhausted")
        cap = self.config.max_generation_tokens_per_method_per_replicate
        if cap is not None:
            remaining = cap - self.tokens_used[(arm, replicate)]
            reserve = sum(len(m["content"].encode("utf-8")) + 24 for m in messages) + 128
            max_tokens = min(max_tokens, remaining - reserve)
            if max_tokens <= 0:
                raise GenerationError("budget_exhausted: insufficient token reservation")
        import hashlib
        key = call_key.replace(":D:", ":DE:").replace(":E:", ":DE:")
        seed = int(hashlib.sha256(f"{self.run_seed}:{key}".encode()).hexdigest()[:8],16)
        response = self.gen.chat(messages, call_key=call_key, call_kind=kind,
                                  temperature=temperature, max_tokens=max_tokens,
                                  arm=arm, replicate=replicate, seed=seed)
        self._charge(arm, replicate, response)
        if cap is not None and not response.get("usage", {}).get("total_tokens"):
            self.tokens_used[(arm, replicate)] = cap
            raise GenerationError("budget_exhausted: server supplied no token usage")
        if cap is not None and self.tokens_used[(arm, replicate)] > cap:
            raise GenerationError("budget_exhausted: server exceeded reservation")
        return response

    def _taxonomy_target_text(self, selected_labels: list[dict]) -> str:
        strata = self.taxonomy.undercovered_strata(selected_labels, top_k=4)
        lines = [f"- {s['stratum']}: {s['label']} (selected so far: {s['count']})"
                 for s in strata]
        families = self.taxonomy.all_families()[:12]
        lines.append("Known domain families: " + "; ".join(families))
        return "\n".join(lines)

    # -------------------------------------------------------------- arms

    def run_arm_replicate(self, arm: str, replicate: int,
                          rng_seed: int) -> dict[str, Any]:
        cfg = self.config
        self.run_seed = rng_seed
        n_slots = cfg.seeds_per_method_per_replicate
        total_attempts = n_slots * cfg.candidate_multiplier
        n_batches = (total_attempts + cfg.batch_size - 1) // cfg.batch_size
        candidates: list[SeedRecord] = []
        dup_hashes: set[str] = set()
        eligible_pool: list[SeedRecord] = []
        selected: list[SeedRecord] = []
        selected_labels: list[dict[str, Any]] = []
        planner_gaps: Optional[str] = None
        budget_exhausted = False
        counter = 0
        generated_history: list[SeedRecord] = []
        source_history: list[dict] = []

        for batch in range(n_batches):
            if not self._budget_ok(arm, replicate):
                budget_exhausted = True
                break
            need = min(cfg.batch_size, total_attempts - counter)
            if need <= 0:
                break
            try:
                messages, provenance = self._build_batch_prompt(
                    arm, replicate, batch, need,
                    generated_history if arm not in ("D", "E") else [],
                    source_history if arm in ("D", "E") else selected_labels,
                    planner_gaps)
                if arm in ("D", "E"):
                    source_history.append({"domains": sorted({r["domain_id"] for r in
                        provenance.get("source_records", []) if r.get("domain_id")})})
                call_key = (f"{cfg.experiment_id}:{arm}:r{replicate}:"
                            f"b{batch}:gen")
                if self.manifest.call_done(call_key):
                    # model output cannot be recomputed identically on resume;
                    # record the gap explicitly instead of duplicating calls
                    self._record_batch_failure(
                        candidates, arm, replicate, batch, counter, need,
                        "resume_gap: call registered in a previous attempt "
                        "without stored output", dup_hashes)
                    counter += need
                    continue
                response = self._call(arm, replicate, call_key, "generation",
                                      messages, cfg.generator_temperature,
                                      self.max_tokens_per_call)
                self.manifest.register_call(call_key, "generation")
                try:
                    bodies = parse_seed_batch(response["text"])
                except GenerationError:
                    repair = messages + [
                        {"role": "assistant", "content": response["text"]},
                        {"role": "user", "content":
                         "Your previous response was not valid JSON. Return "
                         "ONLY the corrected JSON array of seed objects."}]
                    call_key += ":repair"
                    if not self.manifest.call_done(call_key):
                        response = self._call(arm, replicate, call_key,
                                              "generation_repair", repair,
                                              cfg.generator_temperature,
                                              self.max_tokens_per_call)
                        self.manifest.register_call(call_key, "generation_repair")
                        bodies = parse_seed_batch(response["text"])
                    else:
                        bodies = []
            except (GenerationError, LLMError) as exc:
                if "budget_exhausted" in str(exc):
                    budget_exhausted = True
                self._record_batch_failure(
                    candidates, arm, replicate, batch, counter, need,
                    str(exc), dup_hashes)
                counter += need
                continue

            for body in bodies[:need]:
                counter += 1
                body, repairs = bounded_schema_repair(body)
                seed, codes = validate_seed(body, cfg.max_seed_words)
                cand_id = (f"{arm}-r{replicate}-b{batch}-c{counter:03d}")
                duplicate = False
                if seed:
                    h = content_hash(seed.to_plain())
                    duplicate = h in dup_hashes
                    if duplicate:
                        codes = ["exact_duplicate"]
                else:
                    h = content_hash(body)
                rec = SeedRecord(
                    experiment_id=cfg.experiment_id, arm=arm,  # type: ignore
                    replicate=replicate, batch=batch, candidate_id=cand_id,
                    seed=seed, raw_body=None if seed else body,
                    content_hash=h,
                    status=("duplicate" if duplicate else
                            "valid" if seed else "schema_failure"),
                    failure_codes=codes,
                    repairs=repairs,
                    duplicate_status="exact" if duplicate else None,
                    generator_model=self.gen.model,
                    prompt_hash=None, call_id=response.get("call_id"),
                    rng_seed=rng_seed,
                    usage=response.get("usage", {}),
                    latency_ms=response.get("latency_ms"),
                    **provenance,
                )
                if seed and not duplicate:
                    sources = [compose.CorpusTask.model_validate(t) for t in rec.source_records]
                    trace = grounding.trace_seed(seed.to_plain(), sources, self.taxonomy)
                    rec.grounding_trace = trace
                    if arm in ("D", "E") and not trace["valid_citations"]:
                        rec.status = "schema_failure"
                        rec.failure_codes.extend("grounding:" + e for e in trace["errors"])
                        candidates.append(rec)
                        continue
                    rec.seed = seed
                    rec.content_hash = content_hash(seed.to_plain())
                    dup_hashes.add(rec.content_hash)
                    rec.generator_labels = {
                        **trace["labels"],
                        "pattern": derive_pattern_labels(seed),
                    }
                    eligible_pool.append(rec)
                    generated_history.append(rec)
                    selected_labels.extend({"domain": d} for d in rec.generator_labels.get("domains", []))
                    selected_labels.extend({"occupation": o} for o in rec.generator_labels.get("occupations", []))
                candidates.append(rec)
            # Account for short or malformed lists as attempted slots.
            missing = need - min(need, len(bodies))
            if missing:
                self._record_batch_failure(candidates, arm, replicate, batch, counter,
                                           missing, "short_batch", dup_hashes)
                counter += missing

        # A-D and E select only after the whole pool is frozen.
        if arm == "E":
            candidates, selected = self._e_select(candidates, replicate, rng_seed, n_slots)
        else:
            selected = sampling.random_select(eligible_pool, n_slots, rng_seed)
            for i, cand in enumerate(selected):
                cand.status = "selected"
                cand.target_slot = i
                cand.selection_rank = i + 1
        # ---- slots: every planned slot gets a terminal outcome
        slots = []
        for i in range(n_slots):
            filled = selected[i] if i < len(selected) else None
            slots.append({
                "experiment_id": cfg.experiment_id, "arm": arm,
                "replicate": replicate, "slot_index": i,
                "status": "filled" if filled else "unfilled",
                "candidate_id": filled.candidate_id if filled else None,
                "outcome": "unfilled" if not filled else "unjudged_pending",
            })
        return {
            "candidates": candidates, "selected": selected, "slots": slots,
            "budget_exhausted": budget_exhausted,
            "tokens_used": self.tokens_used[(arm, replicate)],
            "calls_used": self.calls_used[(arm, replicate)],
        }

    # ------------------------------------------------------ prompt building

    def _build_batch_prompt(self, arm, replicate, batch, need, selected,
                            selected_labels, planner_gaps):
        cfg = self.config
        system = render_prompt("shared_generator_system",
                           max_words=cfg.max_seed_words)
        history = self._history_text(selected)
        provenance: dict[str, Any] = {}
        if arm == "A":
            user = render_prompt("arm_a_user", n=need, history=history)
        elif arm == "B":
            if planner_gaps is None and batch > 0:
                planner_gaps = self._plan_gaps(arm, replicate, batch, selected)
            user = render_prompt("arm_b_user",
                n=need, history=history,
                gaps=planner_gaps or "(none yet; this is the first batch)")
        elif arm == "C":
            if batch > 0:
                planner_gaps = self._plan_gaps(arm, replicate, batch, selected)
            user = render_prompt("arm_c_user",
                n=need, history=history,
                gaps=planner_gaps or "(none)",
                taxonomy_targets=self._taxonomy_target_text(selected_labels),
                taxonomy_labels=self._taxonomy_label_reference())
        elif arm in ("D", "E"):
            retrieval = self.retriever.retrieve_batch(selected_labels)
            user = render_prompt("arm_de_user",
                n=need, history=history,
                gaps="Source schedule is fixed across D/E; use only the current grounded evidence.",
                taxonomy_targets="Target domains: " + "; ".join(retrieval["target_domains"]),
                corpus_records=compose.format_corpus_records(retrieval["tasks"]))
            provenance = {
                "source_evidence_ids": retrieval["task_ids"],
                "source_records": [t.model_dump() for t in retrieval["tasks"]],
            }
        else:
            raise GenerationError(f"unknown arm {arm}")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        return messages, provenance

    def _plan_gaps(self, arm: str, replicate: int, batch: int,
                   selected: list[SeedRecord]) -> str:
        call_key = (f"{self.config.experiment_id}:{arm}:r{replicate}:"
                    f"b{batch}:planner")
        if self.manifest.call_done(call_key):
            return "(planner result from resumed run; see call registry)"
        system = load_prompt("arm_b_planner_system")
        user = "Seeds selected so far:\n" + json.dumps(
            [c.seed.to_plain() for c in selected], ensure_ascii=False,
            indent=1)[:12000]
        response = self._call(arm, replicate, call_key, "planner",
                              [{"role": "system", "content": system},
                               {"role": "user", "content": user}],
                              self.config.generator_temperature, 2048)
        self.manifest.register_call(call_key, "planner")
        return response["text"][:6000]

    @staticmethod
    def _history_text(selected: list[SeedRecord], limit: int = 8) -> str:
        if not selected:
            return "(none — this is the first batch)"
        return "\n".join(
            f"{i+1}. {c.seed.title}: {c.seed.goal}"
            for i, c in enumerate(selected[-limit:]))

    def _taxonomy_label_reference(self) -> str:
        fams = self.taxonomy.all_families()
        occs = self.taxonomy.all_occupations()[:40]
        return ("Domain families: " + "; ".join(fams)
                + "\nExample occupations: " + "; ".join(occs))

    def _labels_for(self, cand: SeedRecord) -> dict[str, Any]:
        return {
            "domain": (cand.generator_labels.get("domains") or [None])[0],
            "occupation": (cand.generator_labels.get("occupations") or [None])[0],
            "pattern": (cand.generator_labels.get("pattern") or [None])[0],
        }

    def _record_batch_failure(self, candidates, arm, replicate, batch, counter,
                              need, reason, seen_hashes) -> None:
        for i in range(need):
            counter += 1
            candidates.append(SeedRecord(
                experiment_id=self.config.experiment_id, arm=arm,  # type: ignore
                replicate=replicate, batch=batch,
                candidate_id=f"{arm}-r{replicate}-b{batch}-c{counter:03d}",
                seed=None, raw_body=None,
                content_hash="", status="schema_failure",
                failure_codes=[f"batch_failure: {reason[:200]}"],
                generator_model=self.gen.model, rng_seed=None,
            ))

    # ---------------------------------------------------------------- E path

    def _e_select(self, candidates: list[SeedRecord],
                  replicate: int, rng_seed: int, n_slots: int
                  ) -> tuple[list[SeedRecord], list[SeedRecord]]:
        cfg = self.config
        valid = [c for c in candidates if c.status == "valid"]
        # internal critic scoring (generator only; never the judge)
        for cand in valid:
            call_key = (f"{cfg.experiment_id}:E:r{replicate}:"
                        f"{cand.candidate_id}:critic")
            if self.manifest.call_done(call_key):
                # critic output from a previous attempt is not stored; record
                # the gap rather than fabricating a score
                cand.status = "schema_failure"
                cand.failure_codes.append("resume_gap: critic call already made")
                continue
            try:
                scores = candidate_quality.score_candidate(
                    self.gen, cand, call_key, max_tokens=1500,
                    chat=lambda messages, **kw: self._call("E", replicate, kw["call_key"], kw["call_kind"], messages, kw["temperature"], kw["max_tokens"]))
            except Exception as exc:  # bounded: any client/parse failure
                cand.status = "schema_failure"
                cand.failure_codes.append(f"critic_failure: {str(exc)[:150]}")
                continue
            self.manifest.register_call(call_key, "critic")
            cand.internal_scores = scores
            if scores["reject"]:
                cand.status = "rejected_quality"
                cand.failure_codes.append(
                    f"critic_reject: {scores.get('reject_reason')}")
            elif scores["internal_score"] < cfg.selection.internal_gate_min:
                cand.status = "rejected_quality"
                cand.failure_codes.append(
                    f"below_internal_gate: {scores['internal_score']:.3f}"
                    f" < {cfg.selection.internal_gate_min}")
        # embeddings for novelty (frozen TF-IDF over this replicate's valid seeds)
        texts = {c.candidate_id: clustering.seed_text(c.seed.to_plain())
                 for c in valid}
        vec = clustering.TfidfVectorizer().fit(list(texts.values()))
        embs = vec.transform(list(texts.values()))
        embeddings = {cid: embs[i] for i, cid in enumerate(texts)}
        candidate_labels = {
            c.candidate_id: {
                "domain": c.generator_labels.get("domains", []),
                "occupation": c.generator_labels.get("occupations", []),
                "dwa": c.generator_labels.get("dwas", []),
                "pattern": c.generator_labels.get("pattern", []),
            } for c in valid}
        # the gate is applied inside quality_gated_select; duplicates were
        # already filtered identically during candidate creation
        selected, _audit = sampling.quality_gated_select(
            valid, n_slots, cfg.selection.internal_gate_min,
            {"quality_weight": cfg.selection.quality_weight,
             "coverage_weight": cfg.selection.coverage_weight,
             "novelty_weight": cfg.selection.novelty_weight},
            embeddings, candidate_labels, rng_seed)
        for i, c in enumerate(selected):
            c.target_slot = i
        return candidates, selected


# ---------------------------------------------------------------- persistence

def write_arm_replicate(run_dir: Path, arm: str, replicate: int,
                        result: dict[str, Any]) -> None:
    d = run_dir / arm / f"r{replicate}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "candidates.jsonl", "w", encoding="utf-8") as fh:
        for c in result["candidates"]:
            fh.write(c.model_dump_json() + "\n")
    with open(d / "selection.jsonl", "w", encoding="utf-8") as fh:
        for c in result["selected"]:
            fh.write(c.model_dump_json() + "\n")
    with open(d / "slots.jsonl", "w", encoding="utf-8") as fh:
        for s in result["slots"]:
            fh.write(json.dumps(s) + "\n")