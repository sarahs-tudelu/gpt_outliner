from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from app.config import Settings
from app import model_weights


class _FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.downloads = 0
        self.puts: list[dict] = []

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        try:
            value = self.objects[Key]
        except KeyError as exc:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject") from exc
        return {"Body": io.BytesIO(value)}

    def head_object(self, *, Bucket: str, Key: str) -> dict:
        try:
            value = self.objects[Key]
        except KeyError as exc:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject") from exc
        return {
            "ETag": f'"{hashlib.md5(value).hexdigest()}"',  # noqa: S324 - S3-compatible test ETag
            "ContentLength": len(value),
        }

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.downloads += 1
        Path(filename).write_bytes(self.objects[key])

    def put_object(self, **kwargs) -> None:
        self.puts.append(kwargs)
        self.objects[kwargs["Key"]] = kwargs["Body"]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        yolo_checkpoint_bucket="models-bucket",
        yolo_checkpoint_prefix="models",
        yolo_model_path=tmp_path / "weights" / "canopy-yolo.pt",
    )


def _runpod_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        runpod_serverless_enabled=True,
        runpod_endpoint_id="endpoint-123",
        runpod_model_key="training/yolo/checkpoints/runs/runpod-validated/model.pt",
        runpod_model_sha256="a" * 64,
        runpod_model_size=5_505_477,
    )


def test_resolve_baked_runpod_model_without_s3(tmp_path) -> None:
    settings = _runpod_settings(tmp_path)

    reference = model_weights.resolve_yolo_weight(settings, "auto_latest")

    assert reference.bucket == "runpod"
    assert reference.key == settings.runpod_model_key
    assert reference.uri == f"runpod://endpoint-123/{settings.runpod_model_key}"
    assert reference.sha256 == "a" * 64
    assert reference.size == 5_505_477
    assert reference.channel == "latest-candidate"


def test_baked_runpod_catalog_exposes_pinned_model(tmp_path) -> None:
    settings = _runpod_settings(tmp_path)

    catalog = model_weights.list_yolo_weights(settings)

    assert catalog["provider"] == "runpod_serverless"
    assert catalog["active"]["current_key"] == settings.runpod_model_key
    assert catalog["latest"]["sha256"] == "a" * 64
    assert catalog["channels"]["production"]["key"] == settings.runpod_model_key


def test_baked_runpod_model_rejects_unconfigured_key(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unsupported model ref"):
        model_weights.resolve_yolo_weight(
            _runpod_settings(tmp_path),
            "training/yolo/checkpoints/runs/other/model.pt",
        )


def test_resolve_channel_returns_immutable_model_reference(monkeypatch, tmp_path) -> None:
    weights = b"trained canopy weights"
    sha256 = hashlib.sha256(weights).hexdigest()
    key = "models/runs/run-123/model.pt"
    channel = {
        "bucket": "models-bucket",
        "key": key,
        "sha256": sha256,
        "run_name": "run-123",
        "uploaded_at": "2026-07-10T12:00:00Z",
    }
    fake = _FakeS3({key: weights, "models/channels/latest-candidate.json": json.dumps(channel).encode()})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    reference = model_weights.resolve_yolo_weight(_settings(tmp_path), "latest")

    assert reference.key == key
    assert reference.uri == f"s3://models-bucket/{key}"
    assert reference.sha256 == sha256
    assert reference.channel == "latest-candidate"
    assert reference.size == len(weights)


def test_explicit_run_manifest_hydrates_inference_profile(monkeypatch, tmp_path) -> None:
    weights = b"calibrated model"
    sha256 = hashlib.sha256(weights).hexdigest()
    key = "models/runs/recall/model.pt"
    manifest = {
        "bucket": "models-bucket",
        "key": key,
        "sha256": sha256,
        "run_name": "recall",
        "inference": {
            "label": "High recall",
            "confidence": 0.001,
            "class_confidence": {
                "canopy-deck": 0.001,
                "hangar-rod": 0.001,
                "bolt-connection": 0.001,
            },
            "iou": 0.5,
            "tile_merge_iou": 0.6,
        },
    }
    fake = _FakeS3(
        {
            key: weights,
            "models/runs/recall/manifest.json": json.dumps(manifest).encode(),
        }
    )
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    reference = model_weights.resolve_yolo_weight(_settings(tmp_path), key)

    assert reference.sha256 == sha256
    assert reference.inference is not None
    assert reference.inference.label == "High recall"
    assert reference.inference.class_confidence["hangar-rod"] == 0.001
    assert reference.inference.tile_merge_iou == 0.6


def test_stale_optional_channel_is_treated_as_unavailable(monkeypatch, tmp_path) -> None:
    key = "models/runs/deleted/model.pt"
    channel = {"bucket": "models-bucket", "key": key}
    fake = _FakeS3({"models/channels/production.json": json.dumps(channel).encode()})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    assert model_weights._try_resolve_channel(
        "models-bucket", "models", "production", _settings(tmp_path)
    ) is None
    with pytest.raises(FileNotFoundError, match="Model checkpoint not found"):
        model_weights.resolve_yolo_weight(_settings(tmp_path), key)


def test_materialize_verifies_sha_and_reuses_identity_cache(monkeypatch, tmp_path) -> None:
    weights = b"exact model bytes"
    sha256 = hashlib.sha256(weights).hexdigest()
    key = "models/runs/run-abc/model.pt"
    fake = _FakeS3({key: weights})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)
    settings = _settings(tmp_path)
    reference = model_weights.ModelReference(
        bucket="models-bucket",
        key=key,
        uri=f"s3://models-bucket/{key}",
        etag=hashlib.md5(weights).hexdigest(),  # noqa: S324 - S3-compatible test ETag
        size=len(weights),
        sha256=sha256,
    )

    first = model_weights.materialize_yolo_weight(settings, reference)
    second = model_weights.materialize_yolo_weight(settings, reference)

    assert first == second
    assert first.read_bytes() == weights
    assert first.name == f"{sha256}.pt"
    assert fake.downloads == 1


def test_materialize_rejects_wrong_sha(monkeypatch, tmp_path) -> None:
    weights = b"wrong model bytes"
    key = "models/runs/run-bad/model.pt"
    fake = _FakeS3({key: weights})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)
    reference = model_weights.ModelReference(
        bucket="models-bucket",
        key=key,
        uri=f"s3://models-bucket/{key}",
        etag="etag",
        size=len(weights),
        sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        model_weights.materialize_yolo_weight(_settings(tmp_path), reference)

    assert not (_settings(tmp_path).yolo_model_path.parent / "cache" / f"{'0' * 64}.pt").exists()


@pytest.mark.parametrize(
    "ref",
    [
        "models/latest.pt",
        "models/channels/latest-candidate.json",
        "other/runs/run/model.pt",
        "models/runs/../model.pt",
    ],
)
def test_explicit_model_ref_only_accepts_immutable_checkpoint_keys(ref, tmp_path) -> None:
    with pytest.raises(ValueError, match="Unsupported model ref"):
        model_weights.resolve_yolo_weight(_settings(tmp_path), ref)


def test_explicit_promotion_uses_resolved_identity_and_sha_guard(monkeypatch, tmp_path) -> None:
    weights = b"validated weights"
    sha256 = hashlib.sha256(weights).hexdigest()
    key = "models/runs/validated/model.pt"
    channel = {"bucket": "models-bucket", "key": key, "sha256": sha256}
    fake = _FakeS3({key: weights, "models/channels/latest-candidate.json": json.dumps(channel).encode()})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    promoted = model_weights.promote_yolo_weight(
        _settings(tmp_path),
        "best-validated",
        "latest-candidate",
        expected_sha256=sha256,
        validation_evidence="s3://reports/vectrim/run-123.json",
    )

    assert promoted.key == key
    assert promoted.channel == "best-validated"
    assert promoted.validation is not None
    assert promoted.validation.evidence_uri == "s3://reports/vectrim/run-123.json"
    manifest = json.loads(fake.objects["models/channels/best-validated.json"])
    assert manifest["key"] == key
    assert manifest["sha256"] == sha256
    assert manifest["validation"]["evidence_uri"] == "s3://reports/vectrim/run-123.json"
    with pytest.raises(ValueError, match="expected SHA-256"):
        model_weights.promote_yolo_weight(
            _settings(tmp_path),
            "best-validated",
            "latest-candidate",
            expected_sha256="0" * 64,
            validation_evidence="s3://reports/vectrim/run-123.json",
        )


def test_explicit_run_key_promotion_hydrates_sha_from_run_manifest(monkeypatch, tmp_path) -> None:
    weights = b"reviewed run"
    sha256 = hashlib.sha256(weights).hexdigest()
    key = "models/runs/reviewed/model.pt"
    run_manifest = {"bucket": "models-bucket", "key": key, "sha256": sha256, "run_name": "reviewed"}
    fake = _FakeS3(
        {
            key: weights,
            "models/runs/reviewed/manifest.json": json.dumps(run_manifest).encode(),
        }
    )
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    promoted = model_weights.promote_yolo_weight(
        _settings(tmp_path),
        "best-validated",
        key,
        expected_sha256=sha256,
        validation_evidence="s3://reports/vectrim/reviewed.json",
    )

    assert promoted.key == key
    assert promoted.sha256 == sha256


def test_explicit_promotion_rejects_rotating_legacy_checkpoint(monkeypatch, tmp_path) -> None:
    key = "models/canopy-yolo-20260710T120000Z.pt"
    channel = {"bucket": "models-bucket", "key": key}
    fake = _FakeS3({key: b"legacy", "models/channels/latest-candidate.json": json.dumps(channel).encode()})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    with pytest.raises(ValueError, match="operational channels must target"):
        model_weights.promote_yolo_weight(
            _settings(tmp_path),
            "best-validated",
            "latest-candidate",
            expected_sha256=hashlib.sha256(b"legacy").hexdigest(),
            validation_evidence="s3://reports/vectrim/legacy.json",
        )


def test_production_requires_validated_channel_and_carries_evidence(monkeypatch, tmp_path) -> None:
    weights = b"production weights"
    sha256 = hashlib.sha256(weights).hexdigest()
    key = "models/runs/approved/model.pt"
    validation = {"evidence_uri": "s3://reports/vectrim/approved.json", "validated_at": "2026-07-10T12:00:00Z"}
    best = {"bucket": "models-bucket", "key": key, "sha256": sha256, "validation": validation}
    fake = _FakeS3({key: weights, "models/channels/best-validated.json": json.dumps(best).encode()})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    model_weights.promote_yolo_weight(
        _settings(tmp_path),
        "production",
        "best-validated",
        expected_sha256=sha256,
    )

    production = json.loads(fake.objects["models/channels/production.json"])
    assert production["validation"] == validation


def test_production_uses_one_best_validated_snapshot(monkeypatch, tmp_path) -> None:
    weights_a = b"approved A"
    weights_b = b"approved B"
    sha_a = hashlib.sha256(weights_a).hexdigest()
    sha_b = hashlib.sha256(weights_b).hexdigest()
    key_a = "models/runs/approved-a/model.pt"
    key_b = "models/runs/approved-b/model.pt"
    validation_a = {"evidence_uri": "s3://reports/a.json", "validated_at": "2026-07-10T12:00:00Z"}
    validation_b = {"evidence_uri": "s3://reports/b.json", "validated_at": "2026-07-10T13:00:00Z"}
    manifests = [
        {"bucket": "models-bucket", "key": key_a, "sha256": sha_a, "validation": validation_a},
        {"bucket": "models-bucket", "key": key_b, "sha256": sha_b, "validation": validation_b},
    ]

    class AdvancingFakeS3(_FakeS3):
        best_reads = 0

        def get_object(self, *, Bucket: str, Key: str) -> dict:
            if Key == "models/channels/best-validated.json":
                index = min(self.best_reads, len(manifests) - 1)
                self.best_reads += 1
                return {"Body": io.BytesIO(json.dumps(manifests[index]).encode())}
            return super().get_object(Bucket=Bucket, Key=Key)

    fake = AdvancingFakeS3({key_a: weights_a, key_b: weights_b})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    promoted = model_weights.promote_yolo_weight(
        _settings(tmp_path),
        "production",
        "best-validated",
        expected_sha256=sha_a,
    )

    production = json.loads(fake.objects["models/channels/production.json"])
    assert fake.best_reads == 1
    assert promoted.key == key_a
    assert production["key"] == key_a
    assert production["validation"] == validation_a


def test_promotion_requires_hash_and_validation_evidence(monkeypatch, tmp_path) -> None:
    weights = b"candidate"
    sha256 = hashlib.sha256(weights).hexdigest()
    key = "models/runs/candidate/model.pt"
    candidate = {"bucket": "models-bucket", "key": key, "sha256": sha256}
    fake = _FakeS3({key: weights, "models/channels/latest-candidate.json": json.dumps(candidate).encode()})
    monkeypatch.setattr(model_weights, "_s3", lambda settings: fake)

    with pytest.raises(ValueError, match="expected_sha256"):
        model_weights.promote_yolo_weight(
            _settings(tmp_path), "best-validated", "latest-candidate", expected_sha256=""
        )
    with pytest.raises(ValueError, match="validation_evidence"):
        model_weights.promote_yolo_weight(
            _settings(tmp_path), "best-validated", "latest-candidate", expected_sha256=sha256
        )
    with pytest.raises(ValueError, match="production must be promoted"):
        model_weights.promote_yolo_weight(
            _settings(tmp_path),
            "production",
            "latest-candidate",
            expected_sha256=sha256,
            validation_evidence="s3://reports/vectrim/candidate.json",
        )
