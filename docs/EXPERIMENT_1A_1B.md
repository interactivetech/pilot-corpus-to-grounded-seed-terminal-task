# Experiment 1A and 1B: paired grounding and selection isolation

The original pilot is historical; do not overwrite it or report comparisons as confirmatory. The revised code fixes double quality normalization, role-specific provenance, DWA selection coverage, full-pool sampling, D/E source schedule, C feedback, critic budget routing, taxonomy display and adjudication. Citation validity is **not** semantic entailment. D/E source retrieval now uses task-text/DWA affinity; candidate workflow edges remain hypotheses until substantiated. There is no automatic professional-document crawler. Provide frozen, verified public excerpts if testing documentary workflow grounding.

## One-time local preparation
After checking out the branch, retain the gitignored .env and data/raw bundle from the previous project. Use a fresh run ID. Do not copy credentials or publish raw logs. Local endpoints are configured by .env (Qwen generator, DeepSeek judge).

```bash
pip install -e '.[dev]'
pytest -q
python -m seedbench ingest --config configs/pilot_v2.yaml
python -m seedbench preflight --config configs/pilot_v2.yaml
```

The two studies can reuse your previous local runs/exp1_pilot immediately. For a fresh corrected candidate pool, run:
```bash
python -m seedbench run --config configs/pilot_v2.yaml --smoke
python -m seedbench run --config configs/pilot_v2.yaml
```
The v2 250k token cap is a proposed pilot cap, not a guarantee of an exact server tokenizer match; conservative prompt-byte admission and server actual usage stop further calls if exceeded. Report overshoot or missing usage; do not silently revise the cap.

## Experiment 1A — paired evolution

Use the same existing arm A selected seeds for every condition. No prior judge scores decide which seeds enter. Start with two per replicate; all four variants are judged only AFTER generation. The original is unchanged; self refinement is a control for the extra revision call; occupational conditioning retrieves matching role titles and related statements; workflow-hypotheses additionally supplies explicit candidate activity relationships from shared terms and DWAs. All revisions use the same completion ceiling, seed schema and model; prompt lengths and actual tokens may differ. Primary descriptive comparison: occupational vs self-refinement; secondary: workflow condition vs occupational and original. Report paired mean deltas, wins/ties/losses, failures and actual inference usage. A positive effect is not proof of authentic inter-agent necessity.

```bash
python -m seedbench experiment-1a --config configs/pilot_v2.yaml --source-run runs/exp1_pilot --output runs/exp1a_smoke --limit-per-replicate 2 --mock
python -m seedbench experiment-1a --config configs/pilot_v2.yaml --source-run runs/exp1_pilot --output runs/exp1a_live_small --limit-per-replicate 2
python -m seedbench experiment-1a --config configs/pilot_v2.yaml --source-run runs/exp1_pilot_v2 --output runs/exp1a_v2
```

Optional higher-value professional evidence: prepare a JSONL with unique id, actual public URL, and a short verified excerpt substantiating a workflow (hand-offs, role authority, inputs or outputs). Preserve provenance and quote only within license. Freeze this file before evaluating. Pass --workflow-evidence data/processed/workflow_evidence.jsonl; the workflow condition then becomes workflow_grounding. All conditions receive the same opportunity for independent evidence retrieval at audit time. The code does not automatically establish that the document supports each edge; inspect the evidence audit. Without those documents this is hypothesis-conditioned, NOT independently sourced workflow grounding.

## Experiment 1B — selection on a fixed candidate pool

Use the same historical or revised D candidate files, including all structurally valid deduplicated candidates (not just the selected ten). New candidates with explicit grounding validation failures are excluded; legacy candidates lacking citations are retained with explicit grounding trace failures; this is a *conditional selection study*, not re-generation. Re-score every candidate with Qwen; no DeepSeek scores are used during selection. Select per replicate using random, gate-matched random, quality-only, coverage-only, quality+coverage and full quality+coverage+novelty. Gate-based strategies do not silently fill failed slots. Freeze the candidate content hashes and selections, THEN judge every candidate once (two deterministic repeats did not add independent evidence in original pilot). Repeated methods share judgments by seed. Replicate is the cluster, not individual overlapping selected seeds.

```bash
# cheap mock rehearsal on existing pool
python -m seedbench experiment-1b --config configs/pilot_v2.yaml --source-run runs/exp1_pilot --output runs/exp1b_smoke --limit-per-replicate 4 --slots 2 --mock
# original pool: isolates selection bug without fresh generation
python -m seedbench experiment-1b --config configs/pilot_v2.yaml --source-run runs/exp1_pilot --output runs/exp1b_legacy --arm D --slots 10
# corrected source pool
python -m seedbench experiment-1b --config configs/pilot_v2.yaml --source-run runs/exp1_pilot_v2 --output runs/exp1b_v2 --arm D --slots 10
```

Use --resume with exactly the same arguments to reuse saved response artifacts; any manifest mismatch is refused. Calls interrupted before writing cache may be repeated; inspect logs. Do not use --mock for live results. Compare quality-qualified yield and actual continuous quality, domain and DWA coverage, graph diversity, and critic–judge rank correlation; do not choose weights using these external judgments and call the result confirmatory.

## Results format
Open report.html in your browser; it contains comparable horizontal bars, method tables, per-axis rubric, evidence support and pattern counts, and expandable actual seed records. The 1A report includes paired score changes; 1B includes the critic–judge rank correlation. The seed audit contains the original/revision ID, retrieval statements, used source citations, edge hypotheses, full terminal seed, internal critic and independent scores/reasons. Inspect low-scoring and high-scoring examples and unsupported edges, not just means.

- study_manifest.json: immutable conditions, model/config, source candidate data hash, prompt and study-code hashes.
- pool.jsonl: all actual seeds and source trace.
- selection_freeze.json: frozen method assignments made before the judge.
- selections_by_replicate.json (1B): candidate IDs and selection score components.
- judgments.json: raw/parsed independent scores, taxonomy labels, evidence audits and retrieved passages.
- method_metrics.csv, replicate_metrics.csv, seed_metrics.csv, summary.json: machine-readable analyses with explicit denominators.
- paired_deltas.csv and paired_contrasts.csv (1A), revision_failures.json (1A), critic_vs_judge.json (1B), cost_summary.json.
- report.md: compact companion tables; report.html: visual inspection.
- usage.jsonl, raw_responses.jsonl, per-candidate caches: local cost and audit artifacts, not committed.

Limitations: report diversity is descriptive; semantic similarity is lexical TF-IDF in selection, graph signature is typed topology independent of role naming (not full behavioral semantics). No human review or live environment construction. Validate edge evidence independently, calibrate rubric, and preregister before a confirmatory run. Do not infer that the full method wins if only one measure improves.
