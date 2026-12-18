"""test_taxonomy: multi-label mapping, unknown retained with confidence,
IDs validated; no reliance on exact text joins without audit."""
from __future__ import annotations

import pytest

from seedbench.schemas import CorpusTask
from seedbench.taxonomy import TaxonomyIndex


@pytest.fixture
def index():
    families = {
        "Business and Financial Operations": ["Chief Executives",
                                              "Accountants and Auditors"],
        "Healthcare": ["Medical and Health Services Managers"],
    }
    dwa = {
        "4.A.4.b.4.I09.D02": {"DWA ID": "4.A.4.b.4.I09.D02",
                              "DWA Title": "Analyze data or information."},
        "4.A.1.a.1.I01.D01": {"DWA ID": "4.A.1.a.1.I01.D01",
                              "DWA Title": "Review art or design materials."},
    }
    return TaxonomyIndex(families, dwa, {"skills": []})


def test_multi_label_mapping(index):
    task = CorpusTask(
        source_task_id="30.0:11-1011.00:1",
        domain_id="Business and Financial Operations",
        occupation_id="11-1011.00", occupation_label="Chief Executives",
        statement="Direct or coordinate financial activities.",
        dwa_ids=["4.A.4.b.4.I09.D02", "4.A.1.a.1.I01.D01"],
        digital_label="DIGITAL", label_provenance="official")
    labels = index.label_task(task)
    assert labels["domain"] == "Business and Financial Operations"
    assert labels["occupation"] == "Chief Executives"
    assert len(labels["dwa_ids"]) == 2
    assert labels["valid"] is True


def test_unknown_domain_retained(index):
    task = CorpusTask(
        source_task_id="30.0:29-1011.00:5",
        domain_id=None, occupation_id="29-1011.00",
        occupation_label="Unknown Occupation",
        statement="Some task.", dwa_ids=[],
        digital_label="UNKNOWN", label_provenance="unknown")
    labels = index.label_task(task)
    assert labels["domain"] is None
    assert labels["valid"] is False  # gap visible, not silently dropped


def test_retrieval_validates_ids(index):
    cands = index.retrieve_candidates(
        "analyze financial data for a health care organization",
        n_domains=2, n_occupations=2, n_dwas=2)
    for d in cands["domains"]:
        assert d in index.all_families()
    for o in cands["occupations"]:
        assert o in index.all_occupations()
    for d in cands["dwa_ids"]:
        assert d in index.dwa_reference


def test_invalid_dwa_id_rejected():
    with pytest.raises(ValueError):
        TaxonomyIndex({"F": {"O": {}}}, {"not-a-dwa": {"DWA Title": "x"}}, {})


def test_undercovered_strata(index):
    selected = [{"domain": "Business and Financial Operations",
                 "occupation": "Chief Executives", "pattern": None}]
    strata = index.undercovered_strata(selected, top_k=2)
    labels = [s["label"] for s in strata]
    # healthcare domain and the unselected occupation must surface as gaps
    assert "Healthcare" in labels
    assert "Accountants and Auditors" in labels or "Medical and Health Services Managers" in labels