# Bundled source data: ready for offline ingestion

Use these files before downloading anything. The original O*NET and AI4Work data files are included; no synthetic corpus entries or guessed digital labels are used. See source_manifest.json for SHA-256 checksums, Git blob hashes, source URLs, licenses and verified counts.

## O*NET 30.0 (August 2025)
- onet/db_30_0_text.zip: complete original text database archive (CC BY 4.0).
- onet/core/: exact unmodified extracts of the primary task statements, task ratings, DWA and IWA mapping/reference, occupation data, related occupations, content model, scales, and readme files. The original archive contains additional tables, including Work Context, Work Activities, Technology Skills, and Tools Used.

## AI4Work
- ai4work/taxonomy_domain.json: O*NET job-family to occupation structure and 844 populated task entries; use the full O*NET database as the corpus.
- ai4work/taxonomy_skill.json: hierarchical work activity vocabulary.
- ai4work/digital_task_annotation.xlsx: the original authors' task-level digital executability workbook.
- ai4work/digital_task_annotation.tsv: faithful tab-delimited convenience export of the worksheet, including blank labels and rationale fields.
- ai4work/README.md: original source documentation.

## Verified joins
- O*NET Task Statements and AI4Work annotation workbook have exactly 18,797 distinct (O*NET-SOC Code, Task ID) keys and exact task text matches.
- Labels: 5,661 DIGITAL; 8,828 PHYSICAL; 4,308 blank/unknown. Do not impute a missing label to PHYSICAL. The primary experiment should use the verified DIGITAL subset; inferred labels can be a separately flagged sensitivity analysis.
- The 5,661 DIGITAL statements span 743 occupations, have 7,136 mapped DWA links, 1,168 distinct DWAs and 5,902 distinct occupation-DWA pairs. All digital records have at least one DWA mapping.
- All 1,016 unique O*NET occupation titles exactly match the AI4Work domain taxonomy across 23 job families.
- These are pre-additional-filter counts. GraphForge's reported 246 occupations and 891 DWAs are not reproduced by this join alone; do not assert that they are.

Join source tasks to annotations and Tasks to DWAs on (O*NET-SOC Code, Task ID), preserving one-to-many DWA mappings. Join occupation codes to occupation titles, then exact title to taxonomy domain. The source manifest contains the computed validation results. Preserve original files, store any derived tables separately, and freeze the data manifest before the main experiment.

O*NET source: O*NET 30.0 Database (August 2025), National Center for O*NET Development, CC BY 4.0; https://www.onetcenter.org/license_db.html. AI4Work: https://github.com/zorazrw/ai4work-resources (original repository files preserved; no explicit top-level license located, confirm terms before further redistribution).
