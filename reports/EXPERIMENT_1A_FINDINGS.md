# Experiment 1A findings — paired seed evolution (live, small scale)

**Status: PILOT-scale rehearsal (4 paired seeds). Exploratory only — not
confirmatory, not powered, and not evidence that any condition produces
authentic multi-agent necessity.** Run: `runs/exp1a_live_small/` (local;
artifacts gitignored per scaffold policy). Source pool: arm A selected seeds
from the historical `runs/exp1_pilot` (unchanged). Config:
`configs/pilot_v2.yaml`. Mock rehearsal passed before the live run.

## Design (as frozen in `study_manifest.json`)

Same existing arm A seeds for every condition; no judge scores influenced
which seeds entered. Conditions: `original` (unchanged control),
`self_refinement` (control for the extra revision call),
`occupational_grounding` (retrieved matching role titles/related statements),
`workflow_hypotheses` (explicit candidate activity relationships from shared
terms/DWAs — hypothesis-conditioned, NOT independently document-grounded,
because no frozen verified professional-document corpus was supplied).
All revisions used the same completion ceiling, seed schema and generator
model (`qwen4`); all judging used the independent judge
(`deepseek-v4.1-flash-1214`) only AFTER generation, one repeat (two
deterministic repeats added no independent evidence in the original pilot).

## Results

| Condition | Judged | Qualified yield | Mean quality | Paired deltas vs original |
|---|---|---|---|---|
| original | 4/4 | 1.000 | 3.250 | — |
| self_refinement | 2/4 | 0.500 | 3.667 | **+0.44, +0.33** |
| occupational_grounding | 3/4 | 0.750 | 3.111 | −0.11, 0.00, −0.22 |
| workflow_hypotheses | 2/4 | 0.500 | 3.167 | −0.11, −0.22 |

Secondary contrasts (`paired_contrasts.csv`): occupational minus self-
refinement = −0.44, −0.56 on the two jointly-judged pairs; workflow minus
occupational = 0.00, 0.00.

**Revision failures (5 of 12 attempts, kept in denominators, never silently
dropped):** 4 × "no parseable JSON in response", 1 × word-cap exceeded
(302 > 300). One base seed (`A-r2-b0-c004`) failed all three revision
conditions, removing it from every paired comparison.

## Findings (honest reading)

1. **Self-refinement improved every jointly-judged pair** (+0.33 to +0.44
   mean quality) — the strongest signal in this rehearsal — but its qualified
   *yield* halved because revisions failed schema/parse checks half the time.
   Quality-up-with-reliability-down is a real tradeoff shape, not a win.
2. **Occupational and workflow-hypotheses conditioning showed no improvement**
   at this scale (all deltas ≤ 0). Consistent with the main pilot's negative
   finding that taxonomy/corpus conditioning did not raise blinded quality.
3. **Evidence audits were mostly "insufficient"** (one "supporting", one
   "mixed"): expected without a frozen professional-document evidence file;
   the workflow condition therefore remains hypothesis-conditioned. Per the
   study docs, providing `--workflow-evidence` (verified public excerpts,
   frozen before evaluation) is the prerequisite for calling anything
   document-grounded.
4. **Parse failures are the dominant loss channel** (4/5 failures), echoing
   the C/D batch-failure pattern from the main pilot: composition-heavy
   prompts perturb JSON output formatting. Fixing this is calibration work
   to do before any confirmatory use, not judge-output tuning.
5. **Pattern labels stayed concentrated** (distributed evidence reconciliation
   / shared resource allocation), mirroring the collaboration-pattern
   homogeneity seen across all five arms in the main pilot.

## Limitations

- 4 paired seeds, 2–4 judged per condition: cannot distinguish effects from
  noise; no significance claims are made.
- Overlapping conditions share base seeds; replicates are the cluster, not
  individual seeds.
- Citation validity is not semantic entailment; proposed workflow edges
  remain hypotheses until substantiated.
- No human review; no environment construction.

## Cost

45 inference calls, ~117k tokens total (revision 58.0k, judge 22.2k,
labeler 17.7k, evidence audit 19.2k); zero missing usage records.

## Reproducibility

`study_manifest.json` freezes conditions, model/config, source candidate
data hash, prompt and study-code hashes; `selection_freeze.json` records
method assignments made before judging. Re-run with:

```bash
python -m seedbench experiment-1a --config configs/pilot_v2.yaml \
  --source-run runs/exp1_pilot --output runs/exp1a_live_small \
  --limit-per-replicate 2
```