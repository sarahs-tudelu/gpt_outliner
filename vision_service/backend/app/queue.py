import json
import time
import uuid
from pathlib import Path
from typing import Any

from .config import Settings


class QueueMessage:
    def __init__(self, body: dict[str, Any], receipt: str):
        self.body = body
        self.receipt = receipt


class WorkQueue:
    def renew(self, message: QueueMessage, seconds: int = 1800) -> None:
        """Keep long document preparation from being delivered twice."""

    def send(self, body: dict[str, Any]) -> None:
        raise NotImplementedError

    def receive(self, wait_seconds: int = 10) -> QueueMessage | None:
        raise NotImplementedError

    def delete(self, message: QueueMessage) -> None:
        raise NotImplementedError


class LocalWorkQueue(WorkQueue):
    def __init__(self, queue_dir: Path):
        self.queue_dir = queue_dir
        self.queue_dir.mkdir(parents=True, exist_ok=True)

    def send(self, body: dict[str, Any]) -> None:
        path = self.queue_dir / f"{int(time.time() * 1000)}-{uuid.uuid4().hex}.json"
        path.write_text(json.dumps(body), encoding="utf-8")

    def receive(self, wait_seconds: int = 10) -> QueueMessage | None:
        deadline = time.time() + wait_seconds
        while time.time() <= deadline:
            for path in self.queue_dir.glob("*.processing"):
                try:
                    if time.time() - path.stat().st_mtime > 1800:
                        path.replace(path.with_suffix(".json"))
                except FileNotFoundError:
                    continue
            for path in sorted(self.queue_dir.glob("*.json")):
                locked = path.with_suffix(".processing")
                try:
                    path.replace(locked)
                    locked.touch()
                    return QueueMessage(json.loads(locked.read_text(encoding="utf-8")), str(locked))
                except FileNotFoundError:
                    continue
            time.sleep(0.5)
        return None

    def delete(self, message: QueueMessage) -> None:
        Path(message.receipt).unlink(missing_ok=True)

    def renew(self, message: QueueMessage, seconds: int = 1800) -> None:
        Path(message.receipt).touch(exist_ok=True)


class SqsWorkQueue(WorkQueue):
    def __init__(self, queue_url: str, region: str):
        import boto3

        self.queue_url = queue_url
        self.client = boto3.client("sqs", region_name=region)

    def send(self, body: dict[str, Any]) -> None:
        self.client.send_message(QueueUrl=self.queue_url, MessageBody=json.dumps(body))

    def receive(self, wait_seconds: int = 10) -> QueueMessage | None:
        response = self.client.receive_message(
            QueueUrl=self.queue_url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=wait_seconds,
        )
        messages = response.get("Messages", [])
        if not messages:
            return None
        message = messages[0]
        return QueueMessage(json.loads(message["Body"]), message["ReceiptHandle"])

    def delete(self, message: QueueMessage) -> None:
        self.client.delete_message(QueueUrl=self.queue_url, ReceiptHandle=message.receipt)

    def renew(self, message: QueueMessage, seconds: int = 1800) -> None:
        self.client.change_message_visibility(QueueUrl=self.queue_url, ReceiptHandle=message.receipt, VisibilityTimeout=seconds)


def make_geometry_queue(settings: Settings) -> WorkQueue:
    if settings.queue_backend == "sqs":
        if not settings.geometry_queue_url:
            raise RuntimeError("CANOPY_GEOMETRY_QUEUE_URL is required for SQS")
        return SqsWorkQueue(settings.geometry_queue_url, settings.aws_region)
    return LocalWorkQueue(settings.queue_root / "geometry")
