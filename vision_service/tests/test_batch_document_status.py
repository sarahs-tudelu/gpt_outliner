import json
from types import SimpleNamespace

import pytest

from app.state import DynamoStateStore, FileStateStore
from app.services import documents


def test_file_batch_reads_one_snapshot(monkeypatch, tmp_path):
    state = FileStateStore(tmp_path / "jobs.json")
    state.put({"job_id": "a", "status": "completed"})
    count = []
    original = state._read_all
    monkeypatch.setattr(state, "_read_all", lambda: count.append(1) or original())
    assert list(state.get_many(["a", "missing", "a"])) == ["a"]
    assert len(count) == 1


def dynamo(callback):
    store = DynamoStateStore.__new__(DynamoStateStore)
    store.table = SimpleNamespace(name="jobs")
    store.resource = SimpleNamespace(batch_get_item=callback)
    return store


def test_dynamo_batches_deduplicates_and_maps_unordered_results():
    calls = []
    def batch(**kwargs):
        options = kwargs["RequestItems"]["jobs"]
        keys = options["Keys"]
        assert options["ConsistentRead"] is True
        calls.append(len(keys))
        return {"Responses": {"jobs": [{**key, "payload": json.dumps(key)} for key in reversed(keys)]}}
    store = dynamo(batch)
    result = store.get_many([str(n) for n in range(234)] + ["2", "4"])
    assert calls == [100, 100, 34]
    assert len(result) == 234
    assert result["2"] == {"job_id": "2"}


def test_dynamo_retries_only_unprocessed_keys(monkeypatch):
    sleeps, calls = [], []
    monkeypatch.setattr("app.state.time.sleep", sleeps.append)
    def batch(**kwargs):
        calls.append(kwargs["RequestItems"])
        if len(calls) == 1:
            return {"Responses": {"jobs": [{"job_id": "a", "payload": '{"job_id":"a"}'}]},
                    "UnprocessedKeys": {"jobs": {"Keys": [{"job_id": "b"}], "ConsistentRead": True}}}
        return {"Responses": {"jobs": [{"job_id": "b", "payload": '{"job_id":"b"}'}]}}
    assert set(dynamo(batch).get_many(["a", "b"])) == {"a", "b"}
    assert calls[1]["jobs"]["Keys"] == [{"job_id": "b"}]
    assert sleeps == [0.05]


def test_dynamo_throttling_does_not_silently_return_partial_status(monkeypatch):
    monkeypatch.setattr("app.state.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="throttled"):
        dynamo(lambda **kw: {"UnprocessedKeys": kw["RequestItems"]}).get_many(["a"])


def test_document_reads_primary_and_supplemental_jobs_in_one_batch(monkeypatch):
    manifest = {"document_id": "doc", "filename": "file.pdf", "pdf_page_count": 2,
        "pages": [{"page_number": 1, "job_id": "a", "supplemental_jobs": [{"job_id": "b", "view_family": "plan"}]},
                  {"page_number": 2, "job_id": "c"}]}
    records = {key: {"job_id": key, "status": "completed", "progress": 100} for key in "abc"}
    calls = []
    store = SimpleNamespace(get_many=lambda keys: calls.append(keys) or records)
    monkeypatch.setattr(documents, "get_manifest", lambda _: manifest)
    monkeypatch.setattr(documents, "state", lambda: store)
    result = documents.get_document("doc")
    assert result["status"] == "completed"
    assert calls == [["a", "b", "c"]]
    assert result["pages"][0]["supplemental_jobs"][0]["job"]["job_id"] == "b"


def test_missing_batch_record_is_reported_unavailable(monkeypatch):
    monkeypatch.setattr(documents, "get_manifest", lambda _: {"pages": [{"job_id": "missing"}]})
    monkeypatch.setattr(documents, "state", lambda: SimpleNamespace(get_many=lambda _: {}))
    with pytest.raises(Exception) as exc:
        documents.get_document("doc")
    assert exc.value.status_code == 503
