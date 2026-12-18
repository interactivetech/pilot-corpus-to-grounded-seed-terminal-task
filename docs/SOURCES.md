# Corpus and taxonomy acquisition

The following sources form the corpus. The actual O*NET 30.0 archive, core extracts, both AI4Work taxonomies, original digital annotation workbook and TSV convenience export are bundled under data/raw/. Read data/raw/README.md and verify hashes in data/raw/source_manifest.json. Prefer offline ingestion of the bundled files. Do not re-download or switch versions without documenting a separate experiment.

## 1. O*NET
Official database: https://www.onetcenter.org/database.html
Download one consistent release and retain license/attribution. Use official task statements, task ratings, occupation/SOC metadata, job family data and task-to-DWA mappings (plus DWA reference labels). Inspect the release's actual column names rather than assuming one schema. Join on version-consistent O*NET-SOC and task identifiers. Task importance/relevance, when available and comparable, are source priors, not evidence of coordination. Preserve multiple DWA mappings; report missing and unmatched IDs. Avoid joining only on normalized text unless a documented fallback is necessary and validated.

## 2. AI4Work
Repository: https://github.com/zorazrw/ai4work-resources
- Domain taxonomy: https://github.com/zorazrw/ai4work-resources/blob/main/real_work/taxonomy/taxonomy_domain.json
- Skill taxonomy: https://github.com/zorazrw/ai4work-resources/blob/main/real_work/taxonomy/taxonomy_skill.json
- Source documentation: https://github.com/zorazrw/ai4work-resources/blob/main/real_work/README.md

The inspected domain file (Git blob SHA 073b4671d100a2b4cef6dba38685e1dab47a72e0) had 23 job families, 1,016 occupation entries, 104 populated occupations, 844 task records. These are snapshot observations, not guaranteed counts on future commits.
Its structure is family -> occupation -> optional jobs[] with task and occupation strings. Empty entries are valid coverage gaps, not negative labels. Use it as the taxonomy, not as a complete digitally executable corpus.

The underlying AI4Work digital/physical annotations are bundled at data/raw/ai4work/digital_task_annotation.xlsx (original Git blob 561772d3c89c1d05ca7a6cdb4826935b04f7d1a1). Verified exact task ID and text matches with all 18,797 O*NET 30.0 task statements; 5,661 DIGITAL, 8,828 PHYSICAL and 4,308 blank. Start with strictly DIGITAL records, preserving unknown labels. Prefer task-level DIGITAL labels linked by stable IDs. If studying missing labels later, distinguish original published versus inferred digital labels and predeclare a separate sensitivity study using the *generator* model with a fixed digital-proxy rubric. Tag inferred labels explicitly and report a sensitivity run including only verified labels. Do not treat missing as physical or claim the 844 entries are the official digital pool.

GraphForge reports a broader filtered candidate inventory in section 3.1 (246 occupations, 16 sectors, 43 subsectors, 891 DWA types, 3,419 occupation-DWA pairs): https://arxiv.org/abs/2609.38923 . The counts are not expected to match this snapshot, and job families are not necessarily GraphForge's sector/subsector labels. Reproduce its candidate inventory only if inputs and mappings are actually available; otherwise record differences.

## 3. Optional evidence, separate from treatment
For independently assessing professional authenticity, use a common, frozen evidence lookup index of occupational activities and, if available, public professional procedural documents. Both LLM-only and corpus arms get equal retrieval opportunity during **evaluation**, not unequal evidence presentation. Score intrinsic seed content blind first, then evidence support in a separate audit. Do not pass method IDs or corpus provenance into the primary judge.

Record source URLs, pinned versions, download timestamps, SHA-256, row counts, missingness, join resolution, licenses and filtering rules in data/processed/source_manifest.json. Freeze the source index before confirmatory generation. Do not scrape private or restricted sources. WebOrganizer is explicitly out of scope for Experiment 1.
