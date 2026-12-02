import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import Settings


class ObjectStorage:
    def signed_read_url(self, key: str, expires_seconds: int) -> str | None:
        """Optional short-lived transport for objects too large for inline JSON."""
        return None

    def put_file(self, key: str, source, content_type: str | None = None) -> None:
        raise NotImplementedError

    def download_file(self, key: str, destination: Path) -> None:
        raise NotImplementedError

    @contextmanager
    def materialized_file(self, key: str):
        local = self.local_path(key)
        if local is not None:
            yield local
        else:
            with tempfile.TemporaryDirectory(prefix="canopy-document-") as folder:
                path = Path(folder) / "source.pdf"
                self.download_file(key, path)
                yield path

    def put_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        raise NotImplementedError

    def get_bytes(self, key: str) -> bytes:
        raise NotImplementedError

    def put_json(self, key: str, data: Any) -> None:
        self.put_bytes(
            key,
            json.dumps(data, indent=2, sort_keys=True).encode("utf-8"),
            "application/json",
        )

    def get_json(self, key: str) -> Any:
        return json.loads(self.get_bytes(key).decode("utf-8"))

    def exists(self, key: str) -> bool:
        raise NotImplementedError

    def list_prefix(self, prefix: str) -> list[str]:
        raise NotImplementedError

    def local_path(self, key: str) -> Path | None:
        return None


class LocalObjectStorage(ObjectStorage):
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe_key = key.strip("/").replace("\\", "/")
        return self.root / safe_key

    def put_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def put_file(self, key: str, source, content_type: str | None = None) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)

    def download_file(self, key: str, destination: Path) -> None:
        shutil.copyfile(self._path(key), destination)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def list_prefix(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.exists():
            return []
        if base.is_file():
            return [prefix]
        return [
            str(path.relative_to(self.root)).replace("\\", "/")
            for path in base.rglob("*")
            if path.is_file()
        ]

    def local_path(self, key: str) -> Path | None:
        return self._path(key)


class S3ObjectStorage(ObjectStorage):
    def __init__(self, bucket: str, region: str):
        import boto3

        self.bucket = bucket
        self.client = boto3.client("s3", region_name=region)

    def signed_read_url(self, key: str, expires_seconds: int) -> str:
        return self.client.generate_presigned_url("get_object",
            Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=expires_seconds)

    def put_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": key, "Body": data}
        if content_type:
            kwargs["ContentType"] = content_type
        self.client.put_object(**kwargs)

    def get_bytes(self, key: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket, Key=key)
        return response["Body"].read()

    def put_file(self, key: str, source, content_type: str | None = None) -> None:
        from boto3.s3.transfer import TransferConfig
        self.client.upload_fileobj(source, self.bucket, key,
            ExtraArgs={"ContentType": content_type} if content_type else {},
            Config=TransferConfig(max_concurrency=2, multipart_chunksize=8 * 1024 * 1024))

    def download_file(self, key: str, destination: Path) -> None:
        from boto3.s3.transfer import TransferConfig
        self.client.download_file(self.bucket, key, str(destination), Config=TransferConfig(max_concurrency=2))

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False

    def list_prefix(self, prefix: str) -> list[str]:
        paginator = self.client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return keys


def make_storage(settings: Settings) -> ObjectStorage:
    if settings.storage_backend == "s3":
        if not settings.s3_bucket:
            raise RuntimeError("CANOPY_S3_BUCKET is required for S3 storage")
        return S3ObjectStorage(settings.s3_bucket, settings.aws_region)
    return LocalObjectStorage(settings.object_root)
