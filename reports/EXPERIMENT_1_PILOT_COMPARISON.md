# Experiment 1 — Pilot comparative report (exp1_pilot)

**Status: PILOT — calibration material only. Not confirmatory evidence. The
confirmatory experiment has NOT been run and must not be run until the
researcher reviews these results and freezes settings.**

- Date: 2026-12-17/18 (America/New_York)
- Generator: `qwen4` (Qwen4 35B A3B) @ `http://100.36.106.121:8001/v1` — discovered
  via the local DeepSeek harness provider config (`qwen-local`), called through an
  OpenAI-compatible adapter; model ID verified against `GET /v1/models`.
- Independent judge: `deepseek-v4.1-flash-1214` @ `http://100.36.106.121:8000/v1`
  (user-described "DeepSeek 4.1 1214 Flash"; actual served ID verified). Judge was
  used only for frozen evaluation, independent labeling and evidence audit.
- Corpus: bundled O*NET 30.0 + AI4Work; source manifest SHA-256 verified; exact-key
  joins validated (18,797 keys, 0 text mismatches); primary digital pool = 5,661
  officially labeled DIGITAL tasks; 4,308 blank labels preserved as UNKNOWN.
- Config: `configs/pilot.yaml` (10 seeds/arm/replicate × 2 replicates × 5 arms,
  candidate multiplier 3, judge temp 0.0, 2 judge repeats). All prompts, configs,
  hashes and call logs are frozen in `runs/exp1_pilot/`.
- Total: 621 model calls, 1,912,599 tokens, 100 blind seeds judged (200 repeats,
  100 independent labelings, 100 evidence audits). Zero judge parse failures after
  bounded repair; zero unfilled slots.

## 1. Primary outcome — quality-qualified seed yield (qualified / planned slots)

| Arm | Treatment | Planned | Qualified | Yield | E−A (pp) |
|---|---|---|---|---|---|
| A | direct LLM | 20 | 20 | **1.000** | — |
| B | + feedback planner | 20 | 20 | **1.000** | — |
| C | + taxonomy targets | 20 | 18 | 0.900 | — |
| D | + corpus grounding | 20 | 19 | 0.950 | — |
| E | full pipeline | 20 | 19 | 0.950 | **−5.0** |

Paired replicate bootstrap (E−A): −5.0 pp, 95% CI [−10.0, 0.0], exact permutation
p = 1.0 (2 replicates → degenerate; exploratory by design).

**H1 (E yield > A yield) is NOT supported at pilot scale.** A and B are at the
yield ceiling (1.000), leaving E nothing to gain on this metric; E−D is 0.0 pp.
The primary estimand saturates unless quality gates bind harder in the
confirmatory design.

## 2. Seed quality (blinded judge, 9 axes, repeats aggregated per seed)

| Arm | Mean quality | authenticity | interdependence | coordination_depth | verifiability |
|---|---|---|---|---|---|
| A | 3.400 | 3.35 | 3.45 | 3.25 | 3.40 |
| B | **3.633** | **3.65** | **3.70** | 3.30 | **3.70** |
| C | 3.283 | 3.35 | 3.30 | 3.15 | 3.30 |
| D | 3.272 | 3.10 | 3.25 | 3.15 | 3.50 |
| E | 3.156 | 3.05 | 3.20 | 3.00 | 3.25 |

(Full nine-axis table: `runs/exp1_pilot/analysis/report.md`.)

**Negative finding, reported honestly:** adding taxonomy (C), corpus grounding
(D) and the full quality-aware pipeline (E) did **not** improve blinded mean
quality over direct generation (A); the cheap feedback planner (B) scored best on
almost every axis, including collaboration-potential axes (interdependence 3.70,
information_asymmetry 3.55). E scored lowest on mean quality while matching D on
yield. The generator's internal critic (qwen4 self-scoring, gate 0.60) selected
seeds that the independent judge rated *worse on average* than randomly sampled
A/B seeds — internal self-assessment did not transfer to external judgment at
this scale. Note: differences are small (3.16–3.63) with 20 seeds/arm and 2
replicates; seed-level noise dominates. This is inconclusive-to-negative, not
proof of harm.

## 3. Professional authenticity & collaboration potential

- Authenticity axis: B 3.65 > A/C 3.35 > D 3.10 > E 3.05. Corpus-grounded arms
  did not produce more authentic seeds per the judge; if anything, citation-
  anchored composition produced *less* authentic seeds at this sample size.
- Collaboration potential: no arm exceeded ~3.7 on interdependence/coordination
  depth; all arms concentrated on the `distributed_evidence_reconciliation`
  pattern (A 13/20, B 17/20, C 16/18, D 14/20, E 10/19 labeled seeds). Pattern
  homogeneity is a shared limitation of the generator, not corrected by the
  pipeline.

## 4. Diversity and coverage (independent labeling, frozen taxonomy)

| Arm | Domains (of 23) | Occupations | DWA types | Patterns |
|---|---|---|---|---|
| A | 7 | 32 | 43 | 6 |
| B | 5 | 29 | 32 | 4 |
| C | 7 | 32 | 52 | 3 |
| D | **10** | **34** | 47 | 4 |
| E | 7 | 26 | 47 | 4 |

- Corpus grounding (D) produced the broadest independent-label domain coverage
  (10 vs 5–7), the one place where the treatment showed a clear edge.
- Eval-side clustering (frozen TF-IDF, threshold 0.85): 100 unique clusters over
  100 seeds; near-duplicate rate 0.000 for every arm. No diversity collapse
  observed at pilot scale; the novelty term in E never had to bind.
- Unmapped rate: 0 (labeler candidate lists validated against frozen taxonomy).

## 5. Computational cost

| Arm | Calls | Tokens | Qualified | Qualified per M tokens |
|---|---|---|---|---|
| A | 19 | 164,135 | 20 | **121.9** |
| B | 31 | 237,024 | 20 | 84.4 |
| C | 20 | 185,842 | 18 | 96.9 |
| D | 22 | 213,620 | 19 | 88.9 |
| E | 129 | 420,541 | 19 | 45.2 |

E costs **2.6×** A's tokens (30 internal-critic calls/replicate dominate) for no
yield or quality gain in the pilot. Mean generator latency 133 s/call (reasoning
model), judge 47 s/call.

## 6. Reliability diagnostics

- Generator parse/batch failures: A 5/60, B 5/60, C 15/60, D 20/60, E 0/60
  candidates; E additionally lost 10 candidates to critic-call failures.
  Retrieval-heavy arms (C/D) fail JSON formatting most often — the composed
  prompt (taxonomy + corpus records) perturbs output format.
- Word-cap rejections: 1/300 candidates (B was 0/60 valid in the *smoke* run due
  to word cap; in the pilot all B candidates passed after the one-time prompt
  clarification, made before freezing).
- Judge: 200/200 responses parsed; at temperature 0.0 the two repeats were
  **identical for 100/100 seeds** — repeats add no independent variance under
  fixed decode settings (reported as required; do not treat as sample-size
  increase). Uncertainty: 166 low / 34 medium / 0 high.
- No hard-flag disputes; adjudication pass never triggered.

## 7. Deviations from the experimental specification (documented)

1. **Transport**: generation uses a direct OpenAI-compatible client to the same
   `qwen4` endpoint the harness declares (provider config used for discovery);
   explicitly allowed by the implementation contract. Judge similarly.
2. **Embeddings**: deterministic numpy TF-IDF baseline (sorted vocabulary,
   sublinear TF, L2-normalized) instead of a pinned external embedding model;
   fingerprinted and frozen (`clustering.py`, eval threshold 0.85).
3. **Word cap semantics**: the 300-word cap is enforced on *stripped* content
   (what the judge sees); stripping source citations can split tokens, so the
   cap is applied post-strip identically for all arms.
4. **Bounded schema repair**: deterministic type coercion (string→list etc.)
   applied identically to all arms before validation; every repair is recorded
   in candidate metadata (`repairs`). No content rewriting.
5. **D/E retrieval identity**: identical retriever mechanism, bound (≤6 tasks)
   and per-replicate seed base for D and E; stratum targeting still adapts to
   each arm's own selection state (E's is empty during generation), so retrieved
   documents can diverge after batch 1. Noted as a fairness caveat.
6. **E coverage labels**: domain/occupation axes use retrieval provenance; the
   dependency-pattern axis uses a deterministic rule table over dependency types
   (generator-side labels, never official taxonomy).
7. **B planner output** is passed to the next batch as bounded raw text (≤6000
   chars), not re-parsed into structured targets.
8. **Evidence audit** retrieves 5 references/seed by TF-IDF over the full
   18,797-statement corpus, identical deterministic retrieval for all arms.
9. Mid-pilot analysis-stage fixes (slot-outcome persistence, run-type labeling)
   touched reporting only; no generation-affecting code changed after the smoke
   run was redone cleanly.

## 8. Recommendations before any confirmatory run (researcher decision required)

1. **H1 as stated cannot win**: A/B saturate qualified yield. Either tighten the
   qualification gate, or reframe the primary estimand around quality-qualified
   *diversity* and cost-normalized yield, where arms differ. Do not tune the
   gate against pilot judge outputs beyond the predeclared 3.0/2.0 defaults
   without documenting the change.
2. **Token cap**: observed per-arm/replicate maxima ≈ 215k (E). A cap of
   250,000 tokens/arm/replicate would bind only E-class overhead; researcher to
   set the final number.
3. **Parse failures**: fix C/D prompt formatting (fewer exemplar-free JSON
   deviations) before freezing; this is pilot calibration, not judge-output
   tuning.
4. **Judge repeats at temp 0 are deterministic**: keep two repeats for the
   audit trail but report agreement, not variance; consider documenting that
   repetition adds no independent evidence (as EXPERIMENT_1.md §4 requires).
5. **Replicates**: run-to-run variability (yield 0.9–1.0, quality ±0.1–0.2)
   suggests 5 replicates remain appropriate; power is still limited.
6. B (cheap planner) deserves inclusion as a first-class baseline in the
   confirmatory comparison; it currently dominates on quality and cost.

## 9. Reproducibility artifacts

- Run: `runs/exp1_pilot/` — manifest, frozen config, prompt hashes, source
  manifest copy, stage status, call registry, usage + raw response logs,
  per-arm candidates/selection/slots, blind seeds, private mapping, judge raw +
  scores + labels + audits, analysis tables (`analysis/*.csv`,
  `comparisons.json`), auto-generated `analysis/report.md`, figures
  (`analysis/figures/*.png`).
- Code: `src/seedbench/` (editable install), tests: 64 passing offline tests
  including a mocked end-to-end smoke (`runs/exp1_mocksmoke_smoke` is deleted
  after tests; mock runs are labeled MOCK everywhere).
- Credentials live only in the gitignored `.env`; no keys in logs or artifacts.

**Bottom line:** at pilot scale the corpus-grounded, taxonomy-guided pipeline
(E) shows **no advantage** over a strong direct LLM baseline (A) on qualified
yield or blinded quality, and costs 2.6× more. Its one measurable edge is
independent-label domain coverage (D: 10 domains vs 5–7). The feedback planner
(B) is the surprising winner on quality. The confirmatory hypothesis should be
reconsidered by the researcher before confirmatory runs are approved.