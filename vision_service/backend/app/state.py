import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import Settings

UTC = timezone.utc


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class StateStore:
    def put(self, record: dict[str, Any]) -> None:
        raise NotImplementedError

    def get(self, job_id: str) -> dict[str, Any] | None:
        raise NotImplementedError

    def get_many(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {job_id: record for job_id in dict.fromkeys(job_ids)
                if (record := self.get(job_id)) is not None}

    def update(self, job_id: str, mutator: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        raise NotImplementedError


class FileStateStore(StateStore):
    _lock = threading.Lock()

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if not self.path.exists():
                self._write_all({})

    @contextmanager
    def _locked(self):
        # API and dispatcher are separate processes sharing the same JSON file.
        # A threading lock alone permits both to read an old snapshot and lose
        # each other's updates. Lock a stable sibling, not the replaced inode.
        with self._lock, self.path.with_suffix(".lock").open("a+b") as lock_file:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0, os.SEEK_END)
                if not lock_file.tell():
                    lock_file.write(b"\0")
                    lock_file.flush()
                while True:
                    lock_file.seek(0)
                    try:
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.01)
            else:
                import fcntl

                fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock_file, fcntl.LOCK_UN)

    def _read_all(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8") or "{}")

    def _write_all(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def put(self, record: dict[str, Any]) -> None:
        with self._locked():
            data = self._read_all()
            record["updated_at"] = utc_now()
            data[record["job_id"]] = record
            self._write_all(data)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._locked():
            return self._read_all().get(job_id)

    def get_many(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        with self._locked():
            records = self._read_all()
            return {job_id: records[job_id] for job_id in dict.fromkeys(job_ids) if job_id in records}

    def update(self, job_id: str, mutator: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        with self._locked():
            data = self._read_all()
            if job_id not in data:
                raise KeyError(job_id)
            record = data[job_id]
            mutator(record)
            record["updated_at"] = utc_now()
            data[job_id] = record
            self._write_all(data)
            return record


class DynamoStateStore(StateStore):
    def __init__(self, table_name: str, region: str):
        import boto3

        self.resource = boto3.resource("dynamodb", region_name=region)
        self.table = self.resource.Table(table_name)

    def put(self, record: dict[str, Any]) -> None:
        record["updated_at"] = utc_now()
        self.table.put_item(
            Item={
                "job_id": record["job_id"],
                "status": record.get("status", "queued"),
                "updated_at": record["updated_at"],
                "payload": json.dumps(record),
            }
        )

    def get(self, job_id: str) -> dict[str, Any] | None:
        response = self.table.get_item(Key={"job_id": job_id})
        item = response.get("Item")
        if not item:
            return None
        return json.loads(item["payload"])

    def get_many(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        # A drawing set can have two detector jobs per page. Batch reads avoid
        # hundreds of sequential connections and repeated full-file reads.
        unique = list(dict.fromkeys(job_ids))
        records = {}
        for start in range(0, len(unique), 100):
            pending = {self.table.name: {"Keys": [{"job_id": key} for key in unique[start:start + 100]],
                                        "ConsistentRead": True}}
            for attempt in range(6):
                response = self.resource.batch_get_item(RequestItems=pending)
                for item in response.get("Responses", {}).get(self.table.name, []):
                    records[item["job_id"]] = json.loads(item["payload"])
                pending = response.get("UnprocessedKeys") or {}
                if not pending:
                    break
                if attempt == 5:
                    raise RuntimeError("Document status reads remain throttled; retry shortly")
                time.sleep(0.05 * 2 ** attempt)
        return records

    def update(self, job_id: str, mutator: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        record = self.get(job_id)
        if record is None:
            raise KeyError(job_id)
        mutator(record)
        self.put(record)
        return record


def make_state_store(settings: Settings) -> StateStore:
    if settings.state_backend == "dynamodb":
        if not settings.dynamodb_table:
            raise RuntimeError("CANOPY_DYNAMODB_TABLE is required for DynamoDB state")
        return DynamoStateStore(settings.dynamodb_table, settings.aws_region)
    return FileStateStore(settings.state_path)
