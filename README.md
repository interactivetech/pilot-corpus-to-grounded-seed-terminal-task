# Multi-agent professional task seed benchmark

A seed-level research project testing corpus-grounded and taxonomy-guided generation versus LLM-only generation. The original pilot is historical and is not confirmatory evidence.

## Start here
- [Run Experiment 1A and 1B](docs/EXPERIMENT_1A_1B.md): complete local commands, paired grounding study, fixed-pool selection study, artifact/report formats.
- [Original experimental protocol](docs/EXPERIMENT_1.md)
- [Original pilot report](reports/EXPERIMENT_1_PILOT_COMPARISON.md)
- [Source data instructions](docs/SOURCES.md)

Keep your original untracked data/raw and .env locally. Run tests and ingest first. Use Qwen for generation/critique and DeepSeek only for independent blind judging. The v2 pilot uses a new run ID. Both studies can reuse the original cached pilot without modifying it. Results are written locally under runs/ and have HTML and machine-readable artifacts.

## Experiment 1C — workflow-first pilot

[Experiment 1C protocol and run commands](docs/EXPERIMENT_1C.md). Start with the [curated workflow evidence packets](data/workflows/README.md) and a mock run. Defer selection-only 1B until 1C produces viable workflow-grounded candidates.
