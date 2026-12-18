# Experiment 1C findings — workflow-first grounding (live pilot)

**Status: PILOT — 5 curated documents, exploratory only. Not confirmatory;
no significance tests are appropriate (per `docs/EXPERIMENT_1C.md`).**
Run: `runs/exp1c_live_pilot/` (local artifacts, gitignored). Branch
protocol: `docs/EXPERIMENT_1C.md`. Pre-run checks passed: all five source
URLs verified reachable (HTTP 200), preflight OK (generator `qwen4`,
independent judge `deepseek-v4.1-flash-1214`), mock rehearsal clean.

## Setup

One frozen source document block per arm; A/B/C get only the broad domain
(not title, subdomain, passages or roles); D/E receive the workflow
packets (the intervention). A/B share the draft; D/E share the extraction.
All generation frozen before any judge call. 25 planned slots (5 documents
× 5 methods), 25 filled, 25 judged, **0 generation failures** (1 bounded
repair), ~352k tokens / 187 calls total.

## Results

| Method | Qualified yield | Mean quality | Edge support rate | All-roles-necessary |
|---|---|---|---|---|
| A_direct | 1.000 | **3.733** | 0.00 | 3/5 |
| B_refine (primary baseline) | 1.000 | 3.578 | 0.00 | 3/5 |
| C_onet | 1.000 | 3.489 | 0.00 | 2/5 |
| D_workflow | 0.800 | 3.267 | **0.76** | 3/5 |
| E_workflow_onet | 1.000 | 3.467 | **0.78** | 1/5 |

Paired-by-block deltas vs the shared A draft:
- **D_workflow**: −1.22, −0.67, +0.33, +0.44, −0.44 (mean **−0.31**)
- **E_workflow_onet**: −0.22, −0.67, +0.33, +0.44, −0.44 (mean **−0.11**)

Per-axis means are in `report.html` / `summary.json`; A led on nearly every
axis (e.g. authenticity 3.6, interdependence 4.0, role_specialization 4.0).

## Findings

1. **Workflow extraction is reliable**: 5/5 documents yielded valid
   citation-bearing role/hand-off plans; zero planned slots went unfilled.
2. **Edge evidence support strongly favors D/E** (0.76–0.78 vs 0.00; the
   only methods with "supporting" audits). Per the protocol this is
   expected **by construction** — deterministic lexical retrieval over the
   workflow passages can only favor arms that saw those passages. It shows
   the packets are usable, not that D/E seeds are more authentic.
3. **Blinded quality did not beat the baseline**: D was the weakest arm
   (3.27 mean; 1 of 5 unqualified), E (3.47) slightly below B (3.58). The
   D→E comparison (shared extraction, E adds lexical O*NET activity
   context) raised mean quality +0.20 but collapsed role-removal necessity
   to 1/5 — the added context did not strengthen role necessity.
4. **Independent-label diversity favored the baseline**: B covered 6 domains
   / 12 occupations vs D's 3 / 3; workflow grounding narrowed the setting
   space rather than broadening it.
5. Pattern labels remained concentrated (distributed evidence reconciliation
   dominant), consistent with 1A and the main pilot.

## Go/no-go assessment (per EXPERIMENT_1C.md §Go/no-go before 1B)

- Workflow extraction regularly evidence-supported: **yes**.
- Output reliability adequate: **yes** (0 failures).
- Blinded quality / quality-qualified workflow diversity at least competitive
  with B: **no** — quality is below B for both D and E, and D's diversity is
  narrower. Within noise at n=5, but the protocol sets no absolute
  confirmatory threshold, so this reads as **not yet viable**: do not
  proceed to a 1B-style fixed-pool selection study on 1C candidates on the
  strength of this pilot.

Suggested next steps if the team wants to pursue the representation:
inspect the weakest extractions/adaptations in `report.html` (grants-workspace
D delta −1.22 is the worst block), consider human source-fidelity review of
the five packets, and only then pre-register a larger multi-workflow corpus.

## Limitations

- 5 curated paraphrased packets — a feasibility corpus, not a representative
  web corpus; lexical retrieval favors D/E on evidence by construction.
- Paired differences among jointly judged seeds are descriptive and
  potentially survivor-biased; no human review; no environments constructed.
- Extraction validates cited IDs and graph shape, not entailment.

## Cost

~352k tokens total: generation stages ~168k (incl. 8.1k extraction, 1 repair),
evaluation ~182k (judge 51.8k, labeler 42.5k, evidence audit 45.8k, edge
audit 42.2k). Zero missing usage records. Per-stage detail in `report.md`
and `cost_summary.json`.

## Reproducibility

```bash
python -m seedbench experiment-1c --config configs/pilot_v2.yaml \
  --output runs/exp1c_live_pilot
```
`study_manifest.json` + `selection_freeze.json` freeze conditions, models,
prompts, source hashes and generation assignments before judging.