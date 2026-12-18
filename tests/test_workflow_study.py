import json
from types import SimpleNamespace
import pytest
from seedbench import workflow_study as ws
from seedbench.taxonomy import TaxonomyIndex

DOC={"id":"one","domain":"Computer and Mathematical","subdomain":"incident","url":"https://example.org/manual","title":"Mock document","reviewed_on":"2026-12-18","evidence_type":"curated_paraphrase","passages":[{"id":"p1","text":"mock"}]}


def test_workflow_plan_requires_valid_cited_edges():
    plan=ws.mock_plan(DOC)
    assert ws.parse_plan(plan,DOC)["handoffs"][0]["evidence_ids"]==["p1"]
    plan["handoffs"][0]["evidence_ids"]=["not-supplied"]
    with pytest.raises(ValueError,match="unknown evidence"):
        ws.parse_plan(plan,DOC)
    with pytest.raises(ws.InsufficientSource):
        ws.parse_plan({"insufficient":True},DOC)


def test_call_json_retries_truncation_then_validates():
    class Client:
        calls=0
        def chat(self,*args,**kwargs):
            self.calls+=1
            return {"raw":{"choices":[{"finish_reason":"length" if self.calls==1 else "stop"}]},
                    "text":'{"ok":true}',"call_id":str(self.calls)}
    c=Client()
    result=ws.call_json(c,[],"1c:test:seed",lambda x:x,SimpleNamespace(mock=False,max_tokens=8192,seed=1))
    assert c.calls==2 and result["value"]=={"ok":True}
    assert result["attempts"][0]["finish_reason"]=="length"


def test_starter_documents_valid():
    tax=TaxonomyIndex({d:[] for d in ["Computer and Mathematical","Office and Administrative Support","Business and Financial Operations","Healthcare Support","Transportation and Material Moving"]},{},[])
    docs=ws.load_documents("data/workflows/pilot_workflows.jsonl",tax)
    assert len(docs)==5
