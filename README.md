# Multi-agent professional task seed benchmark — Experiment 1

Starter repository for the first, seed-level study: does a corpus-grounded, taxonomy-guided, quality-aware workflow pipeline produce better multi-agent professional terminal-task seeds than LLM-only generation?

**This repository is deliberately a scaffold. Every Python file is empty.** The coding agent must implement the specification before running anything. The actual O*NET and AI4Work source data are bundled under data/raw/. No model calls or experiment results are included.

## Start here
1. Give your local coding agent `AGENTS.md` and `docs/EXPERIMENT_1.md`.
2. Read `docs/IMPLEMENTATION.md` for module contracts, data schemas, and acceptance tests.
3. Copy `.env.example` to `.env` locally and fill in the Qwen generation endpoint (or configure the existing DeepSeek harness adapter). The judge base URL is prefilled; confirm its advertised model ID locally. Do not commit credentials.
4. Install the intended dependencies after the agent creates packaging metadata; run fully offline mock tests first.
5. Verify bundled source hashes and run a smoke test; then a small pilot, including judge agreement and rubric calibration. Freeze prompts, thresholds, configs and evaluation plan before the confirmatory runs.
6. Compare held-out seed quality, quality pass yield and diversity; do not construct terminal environments or run multi-agent solvers in this experiment.

The intended commands (not yet implemented) are listed in the implementation guide.

## Directory map
- `src/seedbench/`: empty implementation modules.
- `tests/`: empty test modules.
- `configs/`: draft pilot and confirmatory settings.
- `prompts/`: prompt-authoring specifications (freeze and hash actual prompts before confirmatory runs).
- `docs/`: scientific protocol, source acquisition and implementation instructions.
- `data/raw/`: bundled original O*NET 30.0 and AI4Work files, verified source manifest, and data README.
- `data/processed/`: derived tables only; do not modify source files.
- `runs/`, `reports/`: immutable run artifacts and final analysis.
- `.env.example`: credential-free configuration template.

Primary comparison: full pipeline E versus strong direct LLM baseline A. Planner B and ablations C/D help explain whether improvements come from taxonomy, corpus or selection. This is a **seed-level** experiment: it estimates potential, not proof that an environment truly requires multiple agents.
