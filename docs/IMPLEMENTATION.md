# Coding-agent implementation contract

All Python files are intentionally zero bytes. This document describes what to implement, not a claim that a runnable project exists.

## Architecture and interfaces
Use Python 3.11+; create pyproject.toml with pinned compatible dependencies, console entry point and pytest. Suggested packages: pydantic, httpx, PyYAML, numpy, scikit-learn, scipy, pandas, matplotlib, openpyxl, pytest. Keep optional embedding dependencies optional. Prefer JSONL for append-only records and parquet/CSV for derived tables.

| Module | Responsibility |
|---|---|
| config.py | Validated config + env vars; no fallback model; reject confirmatory if freeze/required cap missing. |
| llm_client.py | OpenAI-compatible client for judge and optional generator; base URL normalized to /v1; GET models, POST chat/completions; bounded retry for transient failures, timeouts, concurrency limits; usage and response logs; no secrets in artifacts. |
| harness_adapter.py | Adapter for already-installed local DeepSeek harness. Inspect actual local invocation. Wrap input/output and usage into common client protocol; support a JSONL job/result batch integration if no callable API. Fail explicitly if unavailable; do not assume CLI flags. |
| schemas.py | Typed source records, seed, provenance, scores, labels, slot status; validate IDs, role/dependency references, caps and score range. |
| ingest.py | Parse bundled O*NET 30.0/AI4Work sources offline, verify manifest, stable IDs, deterministic joins, missing data reports; fetch only if explicitly requested. |
| taxonomy.py | Canonical family/occupation/DWA/skill index, multi-label mapping, normalized labels, retrieval. |
| digital_filter.py | Official labels where available, explicitly tagged proxy fallback, inclusion audit. |
| compose.py | D/E shared occupational retrieval and workflow composition using generator; structured provenance. |
| generate_baseline.py | A/B/C generation and planner state; generic schema validation and no judge access. |
| candidate_quality.py | E generator-based internal critic only; gate; preserve scores and reasons. |
| clustering.py | Deterministic embedding/TF-IDF and similarity/cluster functions; hashed fit artifacts, no arm-dependent eval preprocessing. |
| sampling.py | A–D random eligible selection; E quality-gated greedy marginal coverage/novelty; fixed budget and reproducible tie-break; slots. |
| normalize.py | Uniform schema/word count checks; deterministic content-only normalization, no quality enhancement. |
| blind.py | Random blind IDs and reproducible shuffle; secure separate mapping; assert no metadata leakage in payload. |
| manifest.py | Immutable source/config/prompt/model/version/seed hashes, usage counters, freeze validation and stage completion; resumable per-call IDs. |
| judge.py | Separate stateless evaluation, bounded parse repair, repetitions, hard flag adjudication, independent labeling/evidence audit. No generation client access. |
| evaluate.py | Merge blind mapping only after evaluation, slot yield, quality and coverage analysis, common evaluation clustering, audit. |
| statistics.py | Paired replicate bootstrap, effect sizes, sample-size sensitivity/rarefaction, multiple comparison correction; reproducible RNG. |
| reporting.py | Markdown plus CSV/JSON tables, figures, interpretability/failure accounting and caveats. |
| cli.py, __main__.py | Subcommands and stage orchestration; human approval step for confirmatory. |

### Intended CLI contract (implement)
```bash
python -m venv .venv
# activate the venv; install dependencies with packaging metadata the coding agent creates
pip install -e '.[dev]'
pytest -q
python -m seedbench preflight --config configs/pilot.yaml --mock
python -m seedbench ingest --config configs/pilot.yaml
python -m seedbench preflight --config configs/pilot.yaml
python -m seedbench run --config configs/pilot.yaml --smoke
python -m seedbench run --config configs/pilot.yaml
python -m seedbench report --run runs/exp1_pilot
# researcher reviews pilot, approves settings, sets numeric budgets
python -m seedbench freeze --config configs/confirmatory.yaml
# run only after researcher approval
python -m seedbench run --config configs/confirmatory.yaml
python -m seedbench report --run runs/exp1_confirmatory
```
Expose individual generate, blind, judge and analyze stage commands for resume/debug; use --resume without repeating finished requests. CLI should use explicit named runs and refuse to overwrite. Validate CLI after implementation; exact flags may change with documented reason.

## Bundled corpus preflight
Read data/raw/README.md and verify source_manifest.json. All 18,797 annotation/task keys and texts match exactly; all 1,016 occupation titles match the domain taxonomy. The first primary pool is 5,661 DIGITAL tasks (not the 844 populated taxonomy jobs); do not include PHYSICAL or unlabeled records in the primary pool. Use the original workbook or verified TSV export; retain empty labels as unknown. Do not overwrite the original manifest.

## Data contracts
One record per corpus task, preserving multiple activity IDs:
```json
{"source_task_id":"version:occupation:task","domain_id":"...","occupation_id":"...","occupation_label":"...","statement":"...","dwa_ids":["..."],"digital_label":"DIGITAL|PHYSICAL|UNKNOWN","label_provenance":"official|proxy|unknown","source_refs":["..."],"ratings":{}}
```

One seed object (identical substantive fields for every arm):
```json
{
  "title":"Reconcile a clinical trial dataset",
  "goal":"Resolve discrepancies and produce a validated dataset eligible for release.",
  "context":"Multiple independent records disagree about study events.",
  "roles":[
    {"id":"r1","occupation":"Clinical research coordinator","responsibilities":"Verify site source records","private_evidence":["site event ledger"],"controlled_actions":["certify source corrections"]},
    {"id":"r2","occupation":"Clinical data manager","responsibilities":"Reconcile database discrepancies","private_evidence":["query log","validation report"],"controlled_actions":["apply verified data corrections"]}
  ],
  "dependencies":[
    {"from":"r2","to":"r1","type":"information","handoff":"patient-event discrepancy query","why_required":"site records are authoritative for event identity"},
    {"from":"r1","to":"r2","type":"feedback","handoff":"verified correction or documented inconsistency","why_required":"database change depends on source resolution"}
  ],
  "terminal_modalities":["SQLite database","CSV files","CLI validation scripts"],
  "deliverables":["reconciled dataset","audit log"],
  "success_criteria":["every discrepancy has an evidence-backed disposition","independent checks pass"],
  "assumptions":["synthetic records represent source ownership"]
}
```
Example is illustrative, not a gold seed or provided as a generation example. Validate minimum two distinct roles, edges reference existing nodes, and each role participates in the shared objective. Role dependencies must describe effects, not just messages. Do not automatically reject a one-way dependency but evaluate its actual depth. Use capped field lengths/total words uniformly, reject or apply identical bounded schema repair without rewriting task content.

Metadata envelope (never in primary judge payload):
- experiment_id, arm, replicate, batch, candidate_id, selection rank, target_slot or null, content hash
- generator model ID, prompt hash, call ID, RNG seed, status, usage, latency
- source evidence IDs and quote/summary references (D/E), inferred activity/role links with confidence, generator labels
- internal scores and selection components (E), cluster ID, duplicate status
- failure codes and retry metadata

Blind records contain blind_id and substantive seed only. Mapping file is local and not sent to judge. Judge record shape in prompts/SPEC.md. Store every raw judge response and parsed score; malformed responses are explicitly missing after bounded repair.

## Output layout per run
```text
runs/<id>/
  manifest.json
  source_manifest.json
  frozen_config.yaml
  prompt_hashes.json
  stage_status.json
  <arm>/<replicate>/candidates.jsonl
  <arm>/<replicate>/selection.jsonl
  <arm>/<replicate>/slots.jsonl
  usage.jsonl
  blind/seeds.jsonl
  private/blind_mapping.jsonl
  judge/raw.jsonl
  judge/scores.jsonl
  judge/labels.jsonl
  judge/evidence_audit.jsonl
  analysis/seed_metrics.csv
  analysis/arm_metrics.csv
  analysis/replicate_metrics.csv
  analysis/comparisons.json
  analysis/coverage.csv
  analysis/qualified_coverage.csv
  analysis/collapse.csv
  analysis/failure_counts.csv
  analysis/report.md
  analysis/figures/
```
Separate pilot/confirmatory IDs; report every planned slot, with candidate ID if filled, and terminal outcome (qualified, unqualified, judge missing, unfilled, etc.). Do not hide unselected candidates or failures. Include costs only if known; do not fabricate price. Raw requests log prompt hash, sanitized seed content, metadata and model output—not auth headers. If token usage missing, distinguish estimated and actual, document tokenizer and fallback. Resume with idempotent stage/call keys; if a response is lost after server processing, log uncertain billing and avoid duplicate counted seed.

## Acceptance tests (implement before live calls)
- test_config: env override and refused unknown model/confirmatory null cap; endpoint normalization and secret redaction.
- test_ingest: fixture-only multi-join, empty taxonomy node, stable IDs, source hashes, missing DIGITAL vs inferred preserved.
- test_taxonomy: multi-label mapping, unknown retained and confidence, IDs validated; no reliance on exact text joins without audit.
- test_schemas: invalid dependencies, bad score, missing fields, empty role list, identical word budget across methods.
- test_generation: same candidate ceiling, hard total budget, deterministic replay with mock; no judge called in generation; A has no source/taxonomy data; C no corpus statements; D/E same source/composition contracts.
- test_sampling: given toy candidates, E rejects low quality, favors undercovered labels when comparable, averages multi-label gains, no duplicates, deterministic tie resolution, no forced filling under gate.
- test_blinding: no source refs, method, score, private map or IDs in judge payload; substantive role evidence preserved; randomized order; reverse map unique.
- test_judge: retries bounded, malformed response becomes missing, hard flag adjudication deterministic/vote rule, labels validated, no evaluation feedback to generator.
- test_statistics: hand-calculated yield with unfilled slots, cluster-level bootstrap deterministic, rarefaction same n, judge repeats not independent samples; unknown labels explicit.
- test_resume: interrupted call handling, no duplicate slot or overwritten run, freeze locks manifest and prompt hashes.
- test_smoke: fixture-only E vs A–D end-to-end with fake predetermined scores (explicit mock), all output files readable and report not mistaken for genuine results.

## Required analysis tables
1. Per-arm candidate attempts, valid candidate rates, selected/planned, scored/planned, qualified/planned, failure reasons, total generator tokens and elapsed time.
2. Nine per-axis means/distributions, mean overall quality and pass rates with denominators; judge-repeat and human-audit agreement.
3. Primary E–A improvement (percentage points and paired cluster uncertainty); secondary differences, cost-normalized yield.
4. Independent domain/occupation/DWA/pattern coverage, entropy, unmapped rate, semantic cluster counts, duplicate rate, both all-valid and qualified subsets; equal-n sensitivity.
5. Cumulative unique cluster plot, qualified cluster plot and quality-diversity tradeoff.
6. Source audit and documented dependency vs proposed/unconfirmed; limitations and actual model identifiers.

The report must distinguish pilot, hypothetical/mock and confirmatory results. Never claim a seed has been empirically verified as inherently multi-agent; no environment is constructed here.
