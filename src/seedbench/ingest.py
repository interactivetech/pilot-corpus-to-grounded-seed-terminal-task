"""Offline ingestion of bundled O*NET 30.0 and AI4Work sources.

- Verifies SHA-256 of every file listed in data/raw/source_manifest.json.
- Parses tab-delimited O*NET text extracts and the AI4Work TSV export.
- Deterministic exact-key joins on (O*NET-SOC Code, Task ID); occupation
  titles joined to the AI4Work domain taxonomy.
- Emits data/processed/corpus_tasks.jsonl + source_validation.json.
- Original source files are never modified; nothing is fetched from network.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from .schemas import CorpusTask

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW = REPO_ROOT / "data" / "raw"
PROCESSED = REPO_ROOT / "data" / "processed"
ONET_CORE = RAW / "onet" / "core"
AI4WORK = RAW / "ai4work"

CORE_FILES = {
    "Task Statements.txt": ONET_CORE / "Task Statements.txt",
    "Task Ratings.txt": ONET_CORE / "Task Ratings.txt",
    "Tasks to DWAs.txt": ONET_CORE / "Tasks to DWAs.txt",
    "Occupation Data.txt": ONET_CORE / "Occupation Data.txt",
    "DWA Reference.txt": ONET_CORE / "DWA Reference.txt",
    "digital_task_annotation.tsv": AI4WORK / "digital_task_annotation.tsv",
    "taxonomy_domain.json": AI4WORK / "taxonomy_domain.json",
    "taxonomy_skill.json": AI4WORK / "taxonomy_skill.json",
    "digital_task_annotation.xlsx": AI4WORK / "digital_task_annotation.xlsx",
}


class IngestError(RuntimeError):
    pass


def verify_manifest(manifest_path: Optional[Path] = None,
                    required: bool = True) -> dict[str, Any]:
    """Verify sha256/bytes of bundled sources against source_manifest.json."""
    manifest_path = manifest_path or (RAW / "source_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    problems: list[str] = []
    for src in manifest["sources"]:
        path = REPO_ROOT / src["path"]
        if not path.exists():
            problems.append(f"missing: {src['path']}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != src["sha256"]:
            problems.append(f"sha256 mismatch: {src['path']}")
        if path.stat().st_size != src["bytes"]:
            problems.append(f"size mismatch: {src['path']}")
    if problems and required:
        raise IngestError("source manifest verification failed:\n"
                          + "\n".join(problems))
    return {"manifest": manifest, "problems": problems, "verified": not problems}


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def parse_task_statements() -> dict[tuple[str, str], dict[str, str]]:
    rows = _read_tsv(CORE_FILES["Task Statements.txt"])
    out: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        key = (r["O*NET-SOC Code"], r["Task ID"])
        if key in out:
            raise IngestError(f"duplicate task key {key}")
        out[key] = r
    return out


def parse_occupations() -> dict[str, dict[str, str]]:
    rows = _read_tsv(CORE_FILES["Occupation Data.txt"])
    return {r["O*NET-SOC Code"]: r for r in rows}


def parse_task_dwa() -> dict[tuple[str, str], list[str]]:
    mapping: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in _read_tsv(CORE_FILES["Tasks to DWAs.txt"]):
        key = (r["O*NET-SOC Code"], r["Task ID"])
        if r["DWA ID"] not in mapping[key]:
            mapping[key].append(r["DWA ID"])
    return dict(mapping)


def parse_dwa_reference() -> dict[str, dict[str, str]]:
    rows = _read_tsv(CORE_FILES["DWA Reference.txt"])
    return {r["DWA ID"]: r for r in rows}


def parse_task_ratings() -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    """Ratings are source priors only, never objective quality scores."""
    out: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict))
    for r in _read_tsv(CORE_FILES["Task Ratings.txt"]):
        key = (r["O*NET-SOC Code"], r["Task ID"])
        try:
            value = float(r["Data Value"])
        except ValueError:
            continue
        out[key][r["Scale ID"]][r["Category"]] = value
    return {k: dict(v) for k, v in out.items()}


def parse_annotations() -> dict[tuple[str, str], dict[str, str]]:
    rows = _read_tsv(CORE_FILES["digital_task_annotation.tsv"])
    out: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        key = (r["O*NET-SOC Code"], r["Task ID"])
        if key in out:
            raise IngestError(f"duplicate annotation key {key}")
        out[key] = r
    return out


def load_domain_taxonomy() -> dict[str, Any]:
    return json.loads(CORE_FILES["taxonomy_domain.json"].read_text())


def occupation_family_index(taxonomy: dict[str, Any]) -> dict[str, str]:
    """occupation title -> job family (canonical domain)."""
    idx: dict[str, str] = {}
    for family, occupations in taxonomy.items():
        for title in occupations:
            if title in idx and idx[title] != family:
                raise IngestError(f"occupation in two families: {title}")
            idx[title] = family
    return idx


def build_corpus(write: bool = True,
                 expected_manifest: Optional[Path] = None) -> dict[str, Any]:
    """Full deterministic join; returns validation summary + task records."""
    verification = verify_manifest()
    tasks = parse_task_statements()
    occupations = parse_occupations()
    dwa_map = parse_task_dwa()
    ratings = parse_task_ratings()
    annotations = parse_annotations()
    taxonomy = load_domain_taxonomy()
    family_of = occupation_family_index(taxonomy)

    # --- exact-key join validation -------------------------------------
    task_keys = set(tasks)
    ann_keys = set(annotations)
    missing_ann = sorted(task_keys - ann_keys)
    extra_ann = sorted(ann_keys - task_keys)
    text_mismatches = [
        k for k in (task_keys & ann_keys)
        if tasks[k]["Task"] != annotations[k]["Task"]
    ]

    label_counts = Counter()
    records: list[CorpusTask] = []
    for (soc, task_id), row in sorted(tasks.items()):
        ann = annotations.get((soc, task_id))
        if ann is None:
            label, rationale, provenance = "UNKNOWN", None, "unknown"
        else:
            raw_label = (ann.get("Is Digital") or "").strip().upper()
            if raw_label == "DIGITAL":
                label, provenance = "DIGITAL", "official"
            elif raw_label == "PHYSICAL":
                label, provenance = "PHYSICAL", "official"
            else:  # blank -> UNKNOWN, never imputed to PHYSICAL
                label, provenance = "UNKNOWN", "unknown"
            rationale = (ann.get("Reason") or "").strip() or None
        label_counts[label] += 1
        title = occupations.get(soc, {}).get("Title")
        family = family_of.get(title) if title else None
        records.append(CorpusTask(
            source_task_id=f"30.0:{soc}:{task_id}",
            domain_id=family,
            occupation_id=soc,
            occupation_label=title,
            statement=row["Task"],
            dwa_ids=sorted(dwa_map.get((soc, task_id), [])),
            digital_label=label,  # type: ignore[arg-type]
            label_provenance=provenance,  # type: ignore[arg-type]
            annotation_rationale=rationale,
            source_refs=["onet:Task Statements.txt",
                         "ai4work:digital_task_annotation.tsv"],
            ratings=ratings.get((soc, task_id), {}),
        ))

    summary = {
        "manifest_verified": verification["verified"],
        "manifest_problems": verification["problems"],
        "onet_task_statements": len(tasks),
        "onet_occupations": len(occupations),
        "onet_task_dwa_links": sum(len(v) for v in dwa_map.values()),
        "ai4work_annotation_rows": len(annotations),
        "missing_annotation_keys": len(missing_ann),
        "extra_annotation_keys": len(extra_ann),
        "task_text_mismatches": len(text_mismatches),
        "label_counts": dict(label_counts),
        "taxonomy_families": len(taxonomy),
        "taxonomy_occupation_titles": len(family_of),
        "unmatched_occupation_titles": sum(
            1 for r in records if r.domain_id is None),
    }
    expected = json.loads(
        (expected_manifest or (RAW / "source_manifest.json")).read_text()
    )["validation"]
    checks = {
        "onet_task_statements": expected["onet_task_statements"],
        "ai4work_annotation_rows": expected["ai4work_annotation_rows"],
        "missing_annotation_keys": expected["missing_annotation_keys"],
        "extra_annotation_keys": expected["extra_annotation_keys"],
        "task_text_mismatches": expected.get("exact_id_and_task_text_matches",
                                             0),
    }
    for key, want in checks.items():
        got = summary[key]
        if key == "task_text_mismatches":
            if got != 0:
                raise IngestError(f"task text mismatches: {got}")
        elif got != want:
            raise IngestError(f"{key}: got {got}, manifest expects {want}")
    if label_counts.get("DIGITAL") != expected["ai4work_label_counts"]["DIGITAL"]:
        raise IngestError("DIGITAL label count differs from manifest")

    if write:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        with open(PROCESSED / "corpus_tasks.jsonl", "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(rec.model_dump_json() + "\n")
        with open(PROCESSED / "source_validation.json", "w",
                  encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return {"summary": summary, "records": records}


def load_corpus(processed: bool = True) -> list[CorpusTask]:
    path = PROCESSED / "corpus_tasks.jsonl"
    if processed and path.exists():
        return [CorpusTask.model_validate_json(line)
                for line in path.read_text().splitlines() if line.strip()]
    return build_corpus(write=False)["records"]