# Experiment 1C — workflow-first grounding (exploratory)
## Research question
Can documented professional workflows produce more authentic, consequentially interdependent, terminal-feasible seeds than a strong LLM brainstorm-and-refine baseline? This is a source/representation experiment, not a sampling experiment. Defer 1B until a viable pool exists. The earlier 1A/1B commands remain available.

## Setup and commands
Keep the existing raw O*NET/AI4Work files and .env; use the existing Qwen generator and DeepSeek independent judge. Never send secrets or real workplace data. Check source URLs in data/workflows/pilot_workflows.jsonl before running. The five curated paraphrased evidence packets are a deliberately selected small feasibility corpus, not a representative raw web corpus.
```bash
pip install -e '.[dev]'
pytest -q
python -m seedbench ingest --config configs/pilot_v2.yaml
python -m seedbench preflight --config configs/pilot_v2.yaml
python -m seedbench experiment-1c --config configs/pilot_v2.yaml --output runs/exp1c_mock --limit-documents 1 --mock
python -m seedbench experiment-1c --config configs/pilot_v2.yaml --output runs/exp1c_live_small --limit-documents 2
python -m seedbench experiment-1c --config configs/pilot_v2.yaml --output runs/exp1c_live_pilot
```
The last command uses all five workflow packets, one block each, 25 planned seeds. Optional --replicates 2 yields 50 planned seeds, but repeated document blocks are not independent documents. --max-tokens 8192 (default) is the per-completion ceiling including repair; test the endpoint supports it. This isn't the v2 generation budget mechanism: at most two attempts per generation stage; actual usage is logged. Use --resume with the same arguments, not a different config or mock/live mode. Failures cached as failures; new run required after calibration. If preflight fails or model identity differs, STOP; no fallback.

## Experimental conditions
Block = a frozen source document, broad domain and replicate. A/B/C receive the same broad domain, not the title, workflow-specific subdomain, passage text or desired roles. D/E receive the workflow packets; the document input is the intervention. No prior judge scores or selection weights enter generation. Each block has exactly one planned slot per arm.
- A: direct domain-conditioned LLM seed, one call.
- B: refine A (strong primary baseline; two effective stages).
- C: sample digital O*NET tasks in distinct occupations in the same domain, draft then refine (two stages).
- D: extract role/hand-off plan from the document, adapt into a synthetic terminal seed (two stages).
- E: use the SAME extracted plan as D and add lexical O*NET activity context for plan roles at adaptation time (two effective stages; shared extraction saves a call). E's activity retrieval is heuristic contextualization, not validated occupation mapping. D/E may legitimately abstain if extraction finds insufficient evidence.
A and B share A's draft; D and E share extraction. These are matched, dependent comparisons. A is a cheaper control. Completion ceiling and repair rules match; actual input length/usage differs. Report token cost, not claims of exact compute matching. C's distinct occupation sample can be weak; it is a comparable occupational-only treatment, not a reproduction of the historical D arm. D/E use selected source summaries without scraping. No quality screening or novelty reranking at this stage: keep failures and low-quality tasks in denominators. An extraction validates the cited IDs and graph shape but not entailment; source-only plausibility is not sufficient.

## Evaluation
Freeze all generation outputs and assignments before any judge call. The existing independent blind rubric and labeler run on seed content, with common evidence retrieval. A supplementary independent edge-level evidence audit uses the same deterministic retrieval over workflow passages for every candidate (top eight by lexical overlap); absence of evidence is insufficient, not proof of falsehood. The role-removal counterfactual asks whether each role is necessary under original professionally justified constraints. Judge must cite references for asserted support or contradiction. This is an LLM estimate, not evidence of actual multi-agent execution necessity; lexical retrieval and limited corpus can favor D/E on evidence support by construction. Interpret evidence coverage separately from blind quality. Human inspection of source fidelity remains required. No clinical or financial decisions, actual accounts, shipping/handling operations or live transactions.
Primary contrasts D vs B and E vs B (paired by source block/domain, not necessarily same idea); B vs A and C vs B secondary. D vs E can be examined from per-seed metrics to isolate added occupation context. Compare **qualified yield per planned slot**, continuous quality among judged successes, individual authenticity/interdependence/terminal feasibility/verifiability, supported edges, role-removal necessity, independent label diversity and token cost. Missing judge, source or parse failures cannot be counted as success. Paired differences among jointly judged seeds are descriptive and potentially survivor-biased. No significance test on five curated documents. A positive result warrants a larger pre-frozen corpus, more independent workflows and a human-reviewed/development or solver validation, not a claim of general superiority.

## Outputs
Open report.html. Method bars/table, rubric axes, actual seed bodies, source passages, extracted plans, evidence/role-removal audits and matched contrasts; no fabricated sample results. 
- workflow_bank.jsonl: extracted workflow records with domain/subdomain and citation-bearing plans; failed extractions excluded but tracked in lineage.
- lineage/*.json: document, extraction attempts, each arm/draft and its result.
- pool.jsonl: every successful seed, method and source lineage.
- failures.json: planned slots not produced, including upstream failure.
- selection_freeze.json, study_manifest.json, source_documents.json: shared design and generation freeze.
- judgments.json, edge_audits.json: blind quality and incremental edge/necessity audit with references, errors and reasons.
- method_metrics.csv, seed_metrics.csv, matched_contrasts.csv, summary.json, cost_summary.json: analysis. Generation-stage attempt diagnostics in generation_cache/*.json; usage in usage.jsonl. Each model response is logged by the existing client. Mock generation uses synthetic fixtures and does not estimate real costs.
- report.md: companion summary; report.html: full result inspection.

## Go/no-go before 1B
Proceed to 1B only if workflow extraction is regularly supported by evidence, output reliability is adequate, and blinded quality/quality-qualified workflow diversity is at least competitive with B. For this pilot, no absolute numerical threshold is treated as confirmatory. Freeze explicit thresholds and sample size before a larger run. If workflow candidates lose, inspect failed source extraction, unsupported edges, weak terminal adaptations, role-removal outcomes and source limitations; a sampler cannot create missing high-quality candidates. If viable, build a larger candidate pool with multiple workflows per domain, then run a fixed-pool selection comparison adapted to the 1C representation (the legacy 1B CLI expects A–E historical run directories, not a 1C pool).
