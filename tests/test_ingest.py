"""test_ingest: fixture-only multi-join, empty taxonomy node, stable IDs,
source hashes, missing DIGITAL vs inferred labels preserved."""
from __future__ import annotations

import hashlib
import json

import pytest

from seedbench import ingest


def _write_tsv(path, header, rows):
    lines = ["\t".join(header)]
    lines += ["\t".join(str(c) for c in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def fixture_sources(tmp_path, monkeypatch):
    core = tmp_path / "core"
    core.mkdir()
    ai = tmp_path / "ai4work"
    ai.mkdir()

    _write_tsv(core / "Task Statements.txt",
               ["O*NET-SOC Code", "Task ID", "Task", "Task Type",
                "Incumbents Responding", "Date", "Domain Source"],
               [["11-1011.00", "1", "Direct or coordinate financial activities.",
                 "Core", "95", "08/2023", "Incumbent"],
                ["11-1011.00", "2", "Confer with staff about budgets.",
                 "Core", "90", "08/2023", "Incumbent"],
                ["21-1011.00", "1", "Interview clients about their needs.",
                 "Core", "80", "08/2023", "Incumbent"]])
    _write_tsv(core / "Task Ratings.txt",
               ["O*NET-SOC Code", "Task ID", "Scale ID", "Category",
                "Data Value", "N", "Standard Error", "Lower CI Bound",
                "Upper CI Bound", "Recommend Suppress", "Date",
                "Domain Source"],
               [["11-1011.00", "1", "IM", "1", "4.5", "50", "0.1", "4.0",
                 "5.0", "N", "08/2023", "Incumbent"]])
    _write_tsv(core / "Tasks to DWAs.txt",
               ["O*NET-SOC Code", "Task ID", "DWA ID", "Date",
                "Domain Source"],
               [["11-1011.00", "1", "4.A.4.b.4.I09.D02", "07/2014",
                 "Analyst"],
                ["11-1011.00", "1", "4.A.4.a.1.I09.D01", "07/2014",
                 "Analyst"]])
    _write_tsv(core / "Occupation Data.txt",
               ["O*NET-SOC Code", "Title", "Description"],
               [["11-1011.00", "Chief Executives", "Top executives."],
                ["21-1011.00", "Anthropists and Anthropologists",
                 "Study humans."]][:1] +
               [["21-1011.00", "Counselors", "Help clients."]])
    _write_tsv(core / "DWA Reference.txt",
               ["Element ID", "IWA ID", "DWA ID", "DWA Title"],
               [["4.A.4.b.4", "4.A.4.b.4.I09", "4.A.4.b.4.I09.D02",
                 "Analyze data."],
                ["4.A.4.a.1", "4.A.4.a.1.I09", "4.A.4.a.1.I09.D01",
                 "Help people."]])
    _write_tsv(ai / "digital_task_annotation.tsv",
               ["O*NET-SOC Code", "Title", "Task ID", "Task", "Task Type",
                "Incumbents Responding", "Date", "Domain Source",
                "Is Digital", "Reason"],
               [["11-1011.00", "Chief Executives", "1",
                 "Direct or coordinate financial activities.", "Core", "95",
                 "08/2023", "Incumbent", "DIGITAL", "done on computers"],
                ["11-1011.00", "Chief Executives", "2",
                 "Confer with staff about budgets.", "Core", "90", "08/2023",
                 "Incumbent", "", ""],
                ["21-1011.00", "Counselors", "1",
                 "Interview clients about their needs.", "Core", "80",
                 "08/2023", "Incumbent", "PHYSICAL", "face to face"]])
    (ai / "taxonomy_domain.json").write_text(json.dumps({
        "Business and Financial Operations": {
            "Chief Executives": {"jobs": []},
            "Empty Occupation": {},
        },
        "Human Services": {"Counselors": {"jobs": []}},
    }))
    (ai / "taxonomy_skill.json").write_text(json.dumps({"skills": []}))

    files = {
        "Task Statements.txt": core / "Task Statements.txt",
        "Task Ratings.txt": core / "Task Ratings.txt",
        "Tasks to DWAs.txt": core / "Tasks to DWAs.txt",
        "Occupation Data.txt": core / "Occupation Data.txt",
        "DWA Reference.txt": core / "DWA Reference.txt",
        "digital_task_annotation.tsv": ai / "digital_task_annotation.tsv",
        "taxonomy_domain.json": ai / "taxonomy_domain.json",
        "taxonomy_skill.json": ai / "taxonomy_skill.json",
    }
    monkeypatch.setattr(ingest, "CORE_FILES", files)
    monkeypatch.setattr(ingest, "verify_manifest",
                        lambda **kw: {"verified": True, "problems": [],
                                      "manifest": {}})

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"validation": {
        "onet_task_statements": 3,
        "ai4work_annotation_rows": 3,
        "missing_annotation_keys": 0,
        "extra_annotation_keys": 0,
        "exact_id_and_task_text_matches": 3,
        "ai4work_label_counts": {"DIGITAL": 1},
    }}))
    return manifest


def test_fixture_multi_join(fixture_sources):
    result = ingest.build_corpus(write=False,
                                 expected_manifest=fixture_sources)
    records = result["records"]
    assert len(records) == 3
    by_id = {r.source_task_id: r for r in records}
    # stable IDs
    assert "30.0:11-1011.00:1" in by_id
    dig = by_id["30.0:11-1011.00:1"]
    assert dig.digital_label == "DIGITAL"
    assert dig.label_provenance == "official"
    assert dig.dwa_ids == ["4.A.4.a.1.I09.D01", "4.A.4.b.4.I09.D02"]
    assert dig.domain_id == "Business and Financial Operations"
    assert dig.ratings == {"IM": {"1": 4.5}}
    # blank label preserved as UNKNOWN, never imputed
    unk = by_id["30.0:11-1011.00:2"]
    assert unk.digital_label == "UNKNOWN"
    assert unk.label_provenance == "unknown"
    phys = by_id["30.0:21-1011.00:1"]
    assert phys.digital_label == "PHYSICAL"
    assert phys.domain_id == "Human Services"


def test_empty_taxonomy_node_is_gap(fixture_sources):
    taxonomy = ingest.load_domain_taxonomy()
    idx = ingest.occupation_family_index(taxonomy)
    assert "Empty Occupation" in idx  # valid coverage gap, not an error
    assert idx["Empty Occupation"] == "Business and Financial Operations"


def test_source_hash_verification(tmp_path):
    # real bundled manifest must verify (offline, deterministic)
    verification = ingest.verify_manifest()
    assert verification["verified"], verification["problems"]


def test_text_mismatch_raises(fixture_sources, monkeypatch):
    # corrupt one annotation task text -> exact-match validation must fail
    path = ingest.CORE_FILES["digital_task_annotation.tsv"]
    text = path.read_text().replace(
        "Direct or coordinate financial activities.",
        "Direct or coordinate WRONG activities.")
    path.write_text(text)
    with pytest.raises(ingest.IngestError):
        ingest.build_corpus(write=False, expected_manifest=fixture_sources)