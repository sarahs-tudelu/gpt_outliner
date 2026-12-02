from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

from .config import Settings
from .models import ModelReference
from .model_catalog import catalog_entry, catalog_reference, model_catalog, verify_checkpoint

_last_refresh_at = 0.0

_CHANNEL_ALIASES = {
    "latest": "latest-candidate",
    "latest-candidate": "latest-candidate",
    "best": "best-validated",
    "best-validated": "best-validated",
    "production": "production",
}


def refresh_yolo_weights(settings: Settings, *, force: bool = False) -> list[str]:
    if not settings.yolo_remote_enabled:
        return []

    global _last_refresh_at
    now = time.time()
    refresh_seconds = max(settings.yolo_checkpoint_refresh_seconds, 1)
    if not force and now - _last_refresh_at < refresh_seconds:
        return []
    _last_refresh_at = now

    try:
        remote = _resolve_remote_checkpoint(settings)
        if _local_checkpoint_is_current(settings.yolo_model_path, remote):
            return [f"YOLO weights already current: s3://{remote['bucket']}/{remote['key']}"] if force else []
        _download_checkpoint(settings.yolo_model_path, remote, settings)
    except Exception as exc:
        return [f"YOLO remote weights refresh failed: {exc}"]

    uploaded_at = remote.get("uploaded_at") or remote.get("last_modified") or "unknown upload time"
    return [f"Updated YOLO weights from s3://{remote['bucket']}/{remote['key']} ({uploaded_at})."]


def resolve_yolo_weight(settings: Settings, ref: str | None = None, family: str | None = None) -> ModelReference:
    """Resolve a mutable model selector to one immutable checkpoint reference.

    Resolution happens at job creation. Workers subsequently use the persisted
    object key and identity instead of consulting a mutable channel again.
    ``family`` selects the detector family; a plan family fails closed whenever no
    plan checkpoint is published so plan pages are never served elevation weights.
    """

    requested = (ref or "auto_latest").strip() or "auto_latest"
    if settings.runpod_model_catalog_enabled:
        return catalog_reference(catalog_entry(requested, family), str(settings.runpod_endpoint_id))
    if family == "plan_v1":
        return _resolve_plan_weight(settings, requested)
    runpod_reference = _resolve_baked_runpod_weight(settings, requested)
    if runpod_reference is not None:
        return runpod_reference
    bucket = _checkpoint_bucket(settings)
    prefix = settings.yolo_checkpoint_prefix.strip("/")

    if requested == "auto_latest":
        remote = _resolve_remote_checkpoint(settings)
        channel = remote.get("channel")
    elif requested in _CHANNEL_ALIASES:
        channel = _CHANNEL_ALIASES[requested]
        remote = _resolve_channel(bucket, prefix, channel, settings)
    else:
        normalized_key = requested.lstrip("/")
        if not _is_immutable_checkpoint_key(normalized_key, prefix):
            supported = ", ".join(["auto_latest", *_CHANNEL_ALIASES])
            raise ValueError(
                f"Unsupported model ref {requested!r}. Use {supported}, or an immutable checkpoint key under {prefix}/."
            )
        remote = _head_checkpoint_with_manifest(bucket, normalized_key, prefix, settings)
        channel = None

    return _model_reference(remote, channel=channel)


def _resolve_plan_weight(settings: Settings, requested: str) -> ModelReference:
    """Plan checkpoints live outside the elevation registry until one is published.

    A baked RunPod plan key is the only supported source today. The S3 channel
    registry (latest-candidate/best-validated/production) is elevation-only.
    """

    model_key = (settings.runpod_plan_model_key or "").strip()
    if settings.runpod_serverless_enabled and settings.runpod_endpoint_id and model_key:
        if requested not in {"auto_latest", "latest", "latest-candidate", "production", model_key}:
            raise ValueError(f"Unsupported plan_v1 model ref {requested!r}; use auto_latest or the endpoint's plan key")
        endpoint_id = str(settings.runpod_endpoint_id)
        return ModelReference(
            bucket="runpod", key=model_key, uri=f"runpod://{endpoint_id}/{model_key}",
            etag=hashlib.sha256(f"{endpoint_id}:{model_key}".encode("utf-8")).hexdigest(),
            size=0, family="plan_v1", channel=None if requested == model_key else "latest-candidate",
        )
    raise ValueError(
        "No plan_v1 checkpoint is available: set CANOPY_RUNPOD_PLAN_MODEL_KEY on a RunPod route, "
        "CANOPY_YOLO_PLAN_MODEL_PATH for local weights, or publish a plan_v1 catalog entry."
    )


def materialize_yolo_weight(settings: Settings, reference: ModelReference) -> Path:
    """Download and cache the exact job-scoped checkpoint by SHA-256 or ETag."""

    if reference.bucket == "runpod" and not settings.runpod_serverless_enabled:
        entry = catalog_entry(reference.key)
        if reference.sha256 != entry["sha256"] or reference.size != entry["size"]:
            raise ValueError("Requested model identity does not match the baked checkpoint")
        model_path = settings.yolo_model_path.parent / entry["filename"]
        if reference.family == "plan_v1" and settings.yolo_plan_model_path is not None and settings.yolo_plan_model_path.is_file():
            model_path = settings.yolo_plan_model_path
        verify_checkpoint(str(model_path), entry["sha256"], entry["size"])
        return model_path

    identity = reference.sha256 or reference.etag or hashlib.sha256(reference.uri.encode("utf-8")).hexdigest()
    safe_identity = re.sub(r"[^A-Za-z0-9_.-]", "-", identity).strip(".-")
    if not safe_identity:
        safe_identity = hashlib.sha256(reference.uri.encode("utf-8")).hexdigest()
    cache_dir = settings.yolo_model_path.parent / "cache"
    model_path = cache_dir / f"{safe_identity}.pt"
    metadata = reference.model_dump(mode="json", exclude_none=True)

    if _cached_checkpoint_is_current(model_path, metadata):
        return model_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_dir / f".{safe_identity}.{uuid.uuid4().hex}.download"
    try:
        _s3(settings).download_file(reference.bucket, reference.key, str(tmp_path))
        if reference.sha256:
            actual_sha256 = _sha256_file(tmp_path)
            if actual_sha256.lower() != reference.sha256.lower():
                raise ValueError(
                    f"YOLO checkpoint SHA-256 mismatch for {reference.uri}: "
                    f"expected {reference.sha256}, got {actual_sha256}"
                )
        else:
            downloaded_remote = _head_checkpoint(reference.bucket, reference.key, settings)
            if reference.etag and downloaded_remote.get("etag") != reference.etag:
                raise RuntimeError(
                    f"YOLO checkpoint changed after this job resolved it: {reference.uri} "
                    f"(expected ETag {reference.etag}, found {downloaded_remote.get('etag')})"
                )
            if reference.size and tmp_path.stat().st_size != reference.size:
                raise RuntimeError(
                    f"YOLO checkpoint size mismatch for {reference.uri}: "
                    f"expected {reference.size}, got {tmp_path.stat().st_size}"
                )
        os.replace(tmp_path, model_path)
        _metadata_path(model_path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return model_path


def list_yolo_weights(settings: Settings) -> dict[str, Any]:
    prefix = settings.yolo_checkpoint_prefix.strip("/")
    if settings.runpod_model_catalog_enabled:
        entries = model_catalog()["models"]
        checkpoints = [
            {**catalog_reference(entry, str(settings.runpod_endpoint_id)).model_dump(mode="json"),
             "name": entry["name"], "classes": entry["classes"], "metrics": entry["metrics"]}
            for entry in entries
        ]
        default = resolve_yolo_weight(settings, "auto_latest").model_dump(mode="json")
        latest = resolve_yolo_weight(settings, "latest-candidate").model_dump(mode="json")
        return {
            "remote_enabled": True, "provider": "runpod_serverless", "bucket": "runpod", "prefix": prefix,
            "active": {"mode": "pinned", "key": default["key"], "current_key": default["key"], "selected_at": None},
            "latest": latest, "checkpoints": checkpoints,
            "family_defaults": {
                family: resolve_yolo_weight(settings, "auto_latest", family).model_dump(mode="json")
                for family, spec in model_catalog().get("families", {}).items() if spec.get("default")
            },
            "channels": {"latest_candidate": latest, "best_validated": None, "production": default},
        }
    bucket = settings.yolo_checkpoint_bucket or settings.s3_bucket
    if not bucket:
        runpod_reference = _resolve_baked_runpod_weight(settings, "auto_latest")
        if runpod_reference is not None:
            checkpoint = runpod_reference.model_dump(mode="json", exclude_none=True)
            return {
                "remote_enabled": True,
                "provider": "runpod_serverless",
                "bucket": runpod_reference.bucket,
                "prefix": prefix,
                "active": {
                    "mode": "pinned",
                    "key": runpod_reference.key,
                    "current_key": runpod_reference.key,
                    "selected_at": None,
                },
                "latest": checkpoint,
                "checkpoints": [checkpoint],
                "channels": {
                    "latest_candidate": checkpoint,
                    "best_validated": checkpoint,
                    "production": checkpoint,
                },
            }
        return {
            "remote_enabled": False,
            "bucket": "",
            "prefix": prefix,
            "active": {"mode": "auto_latest", "key": None, "current_key": None, "selected_at": None},
            "latest": None,
            "checkpoints": [],
            "channels": {"latest_candidate": None, "best_validated": None, "production": None},
        }

    active = _read_active_selection(bucket, prefix, settings)
    latest = _latest_checkpoint_from_manifest_or_listing(bucket, prefix, settings, required=False)
    checkpoints = _list_checkpoints(bucket, prefix, settings)
    channels = {
        "latest_candidate": _try_resolve_channel(bucket, prefix, "latest-candidate", settings),
        "best_validated": _try_resolve_channel(bucket, prefix, "best-validated", settings),
        "production": _try_resolve_channel(bucket, prefix, "production", settings),
    }

    active_mode = active.get("mode", "auto_latest")
    active_key = str(active.get("key") or "") if active_mode == "pinned" else None
    current_key = active_key or (latest or {}).get("key")

    return {
        "remote_enabled": settings.yolo_remote_enabled,
        "bucket": bucket,
        "prefix": prefix,
        "active": {
            "mode": active_mode,
            "key": active_key,
            "current_key": current_key,
            "selected_at": active.get("selected_at"),
        },
        "latest": latest,
        "checkpoints": checkpoints,
        "channels": channels,
    }


def _resolve_baked_runpod_weight(settings: Settings, requested: str) -> ModelReference | None:
    """Resolve the immutable checkpoint baked into a Runpod endpoint.

    DigitalOcean does not need an S3 model registry for inference.  When no
    checkpoint bucket is configured, the endpoint's pinned model key and
    digest become the registry contract returned to callers and persisted on
    every job.  Existing S3-backed deployments keep their current behavior.
    """

    if settings.yolo_checkpoint_bucket or settings.s3_bucket:
        return None
    if not (
        settings.runpod_serverless_enabled
        and settings.runpod_endpoint_id
        and settings.runpod_model_key
    ):
        return None

    supported_aliases = {
        "auto_latest",
        "latest",
        "latest-candidate",
        "best",
        "best-validated",
        "production",
        settings.runpod_model_key,
    }
    if requested not in supported_aliases:
        supported = ", ".join(sorted(alias for alias in supported_aliases if alias != settings.runpod_model_key))
        raise ValueError(
            f"Unsupported model ref {requested!r}. Use {supported}, or the endpoint's immutable model key."
        )

    sha256 = (settings.runpod_model_sha256 or "").strip().lower() or None
    if sha256 and not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("CANOPY_RUNPOD_MODEL_SHA256 must be a full 64-character SHA-256 digest")
    endpoint_id = str(settings.runpod_endpoint_id)
    model_key = str(settings.runpod_model_key)
    etag = sha256 or hashlib.sha256(f"{endpoint_id}:{model_key}".encode("utf-8")).hexdigest()
    channel = None if requested == model_key else (
        "production" if requested == "production" else "latest-candidate"
    )
    return ModelReference(
        bucket="runpod",
        key=model_key,
        uri=f"runpod://{endpoint_id}/{model_key}",
        etag=etag,
        size=max(int(settings.runpod_model_size), 0),
        sha256=sha256,
        run_name=Path(model_key).parent.name if "/runs/" in model_key else None,
        channel=channel,
    )


def select_yolo_weight(settings: Settings, mode: str, key: str | None = None) -> dict[str, Any]:
    if mode not in {"auto_latest", "pinned"}:
        raise ValueError("mode must be auto_latest or pinned")

    bucket = _checkpoint_bucket(settings)
    prefix = settings.yolo_checkpoint_prefix.strip("/")
    selection: dict[str, Any] = {
        "mode": mode,
        "key": None,
        "selected_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    if mode == "pinned":
        if not key:
            raise ValueError("key is required when mode is pinned")
        normalized_key = key.strip().lstrip("/")
        if not _is_checkpoint_key(normalized_key, prefix):
            raise ValueError(f"checkpoint key must be under {prefix}/ and named canopy-yolo-*.pt")
        _head_checkpoint(bucket, normalized_key, settings)
        selection["key"] = normalized_key

    _s3(settings).put_object(
        Bucket=bucket,
        Key=_active_manifest_key(settings, prefix),
        Body=json.dumps(selection, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    return list_yolo_weights(settings)


def promote_yolo_weight(
    settings: Settings,
    channel: str,
    ref: str,
    *,
    expected_sha256: str | None,
    validation_evidence: str | None = None,
    allow_direct_production: bool = False,
) -> ModelReference:
    """Explicitly promote one resolved checkpoint; never called automatically.

    This helper intentionally is not exposed by the public API. Deployment or
    validation automation can call it with its own authentication boundary.
    """

    if channel not in {"best-validated", "production"}:
        raise ValueError("channel must be best-validated or production")
    expected_sha256 = (expected_sha256 or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be the full 64-character model SHA-256")
    evidence = (validation_evidence or "").strip()
    if evidence and (len(evidence) > 2048 or any(char in evidence for char in ("\r", "\n", "\x00"))):
        raise ValueError("validation_evidence is invalid")
    normalized_ref = ref.strip().lower()
    if channel == "best-validated" and not evidence:
        raise ValueError("validation_evidence is required when promoting best-validated")
    if channel == "production" and normalized_ref not in {"best", "best-validated"} and not allow_direct_production:
        raise ValueError("production must be promoted from best-validated unless allow_direct_production is set")

    source_validation: dict[str, Any] | None = None
    prefix = settings.yolo_checkpoint_prefix.strip("/")
    if channel == "production" and normalized_ref in {"best", "best-validated"}:
        bucket = _checkpoint_bucket(settings)
        best_manifest = _read_channel_manifest(bucket, prefix, "best-validated", settings)
        remote = _remote_from_manifest(
            bucket,
            best_manifest,
            settings,
            source_key=f"{prefix}/channels/best-validated.json",
        )
        reference = _model_reference(remote, channel="best-validated")
        if not _is_run_checkpoint_key(reference.key, prefix):
            raise ValueError(
                f"Refusing to promote {reference.uri}: operational channels must target "
                f"{prefix}/runs/<run-id>/model.pt"
            )
        source_validation = best_manifest.get("validation")
    else:
        reference = resolve_promotable_yolo_weight(settings, ref)
    if (reference.sha256 or "").lower() != expected_sha256:
        raise ValueError(
            f"Refusing to promote {reference.uri}: expected SHA-256 {expected_sha256}, "
            f"resolved {reference.sha256 or 'no published SHA-256'}"
        )

    promoted_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    validation_payload: dict[str, Any]
    if channel == "best-validated":
        validation_payload = {"evidence_uri": evidence, "validated_at": promoted_at}
    elif normalized_ref in {"best", "best-validated"}:
        if not isinstance(source_validation, dict) or not source_validation.get("evidence_uri"):
            raise ValueError("best-validated does not contain validation evidence")
        validation_payload = source_validation
    else:
        if not evidence:
            raise ValueError("validation_evidence is required for direct production promotion")
        validation_payload = {
            "evidence_uri": evidence,
            "validated_at": promoted_at,
            "break_glass": True,
        }
    promoted = ModelReference.model_validate(
        {
            **reference.model_dump(mode="json", exclude_none=True),
            "channel": channel,
            "validation": validation_payload,
        }
    )
    body = promoted.model_dump(mode="json", exclude_none=True)
    body["promoted_at"] = promoted_at
    _s3(settings).put_object(
        Bucket=_checkpoint_bucket(settings),
        Key=f"{prefix}/channels/{channel}.json",
        Body=json.dumps(body, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    return promoted


def _read_channel_manifest(bucket: str, prefix: str, channel: str, settings: Settings) -> dict[str, Any]:
    key = f"{prefix}/channels/{channel}.json"
    response = _s3(settings).get_object(Bucket=bucket, Key=key)
    try:
        value = json.loads(response["Body"].read().decode("utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Invalid model channel manifest s3://{bucket}/{key}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Invalid model channel manifest s3://{bucket}/{key}")
    return value


def _try_read_run_manifest(bucket: str, model_key: str, settings: Settings) -> dict[str, Any] | None:
    key = f"{model_key.rsplit('/', 1)[0]}/manifest.json"
    try:
        response = _s3(settings).get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            return None
        raise
    try:
        value = json.loads(response["Body"].read().decode("utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Invalid run manifest s3://{bucket}/{key}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Invalid run manifest s3://{bucket}/{key}")
    return value


def _try_read_checkpoint_manifest(
    bucket: str,
    model_key: str,
    prefix: str,
    settings: Settings,
) -> dict[str, Any] | None:
    if _is_run_checkpoint_key(model_key, prefix):
        return _try_read_run_manifest(bucket, model_key, settings)

    key = f"{model_key}.json"
    try:
        response = _s3(settings).get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            return None
        raise
    try:
        value = json.loads(response["Body"].read().decode("utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Invalid checkpoint manifest s3://{bucket}/{key}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Invalid checkpoint manifest s3://{bucket}/{key}")
    return value


def _hydrate_manifest_fields(remote: dict[str, Any], manifest: dict[str, Any]) -> None:
    for field in ("sha256", "run_name", "uploaded_at", "validation", "inference"):
        if manifest.get(field) is not None:
            remote[field] = manifest[field]


def _head_checkpoint_with_manifest(
    bucket: str,
    model_key: str,
    prefix: str,
    settings: Settings,
) -> dict[str, Any]:
    remote = _head_checkpoint(bucket, model_key, settings)
    manifest = _try_read_checkpoint_manifest(bucket, model_key, prefix, settings)
    if not manifest:
        return remote

    manifest_bucket = str(manifest.get("bucket") or bucket)
    manifest_key = str(manifest.get("key") or manifest.get("checkpoint_key") or "")
    if manifest_bucket != bucket or manifest_key != model_key:
        raise ValueError(
            f"Checkpoint manifest for s3://{bucket}/{model_key} points to "
            f"s3://{manifest_bucket}/{manifest_key or '<missing>'}"
        )
    _hydrate_manifest_fields(remote, manifest)
    return remote


def resolve_promotable_yolo_weight(settings: Settings, ref: str) -> ModelReference:
    """Resolve a model and require the permanent run-scoped object layout.

    Legacy timestamped checkpoints are retained for job compatibility, but the
    trainer's retention policy may remove them. Operational channels must only
    target run-scoped objects that are never included in that rotation.
    """

    reference = resolve_yolo_weight(settings, ref)
    prefix = settings.yolo_checkpoint_prefix.strip("/")
    if not _is_run_checkpoint_key(reference.key, prefix):
        raise ValueError(
            f"Refusing to promote {reference.uri}: operational channels must target "
            f"{prefix}/runs/<run-id>/model.pt"
        )
    return reference


def _resolve_remote_checkpoint(settings: Settings) -> dict[str, Any]:
    bucket = _checkpoint_bucket(settings)
    prefix = settings.yolo_checkpoint_prefix.strip("/")

    if settings.yolo_checkpoint_latest_key:
        return _head_checkpoint_with_manifest(
            bucket,
            settings.yolo_checkpoint_latest_key,
            prefix,
            settings,
        )

    active = _read_active_selection(bucket, prefix, settings)
    if active.get("mode") == "pinned" and active.get("key"):
        return _head_checkpoint_with_manifest(bucket, str(active["key"]), prefix, settings)

    try:
        return _resolve_channel(bucket, prefix, "latest-candidate", settings)
    except FileNotFoundError:
        return _latest_checkpoint_from_manifest_or_listing(bucket, prefix, settings, required=True)


def _resolve_channel(bucket: str, prefix: str, channel: str, settings: Settings) -> dict[str, Any]:
    manifest_key = f"{prefix}/channels/{channel}.json"
    try:
        response = _s3(settings).get_object(Bucket=bucket, Key=manifest_key)
    except ClientError as exc:
        if _is_not_found(exc):
            if channel == "latest-candidate":
                legacy = _latest_checkpoint_from_manifest_or_listing(bucket, prefix, settings, required=False)
                if legacy:
                    legacy["channel"] = channel
                    return legacy
            raise FileNotFoundError(f"Model channel {channel!r} is not published at s3://{bucket}/{manifest_key}") from exc
        raise

    try:
        manifest = json.loads(response["Body"].read().decode("utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Invalid model channel manifest s3://{bucket}/{manifest_key}: {exc}") from exc
    remote = _remote_from_manifest(bucket, manifest, settings, source_key=manifest_key)
    remote["channel"] = channel
    return remote


def _try_resolve_channel(bucket: str, prefix: str, channel: str, settings: Settings) -> dict[str, Any] | None:
    try:
        return resolve_yolo_weight(settings, channel).model_dump(mode="json", exclude_none=True)
    except FileNotFoundError:
        return None


def _remote_from_manifest(
    default_bucket: str,
    manifest: dict[str, Any],
    settings: Settings,
    *,
    source_key: str,
) -> dict[str, Any]:
    bucket = str(manifest.get("bucket") or default_bucket)
    key = str(manifest.get("key") or manifest.get("checkpoint_key") or "")
    prefix = settings.yolo_checkpoint_prefix.strip("/")
    if not key:
        raise ValueError(f"{source_key} does not contain a checkpoint key")
    if not _is_immutable_checkpoint_key(key, prefix):
        raise ValueError(f"{source_key} points to a non-immutable or disallowed checkpoint key: {key}")
    remote = _head_checkpoint(bucket, key, settings)
    _hydrate_manifest_fields(remote, manifest)
    return remote


def _model_reference(remote: dict[str, Any], *, channel: str | None) -> ModelReference:
    bucket = str(remote["bucket"])
    key = str(remote["key"])
    return ModelReference(
        bucket=bucket,
        key=key,
        uri=f"s3://{bucket}/{key}",
        etag=str(remote.get("etag") or ""),
        size=int(remote.get("size") or 0),
        sha256=str(remote["sha256"]) if remote.get("sha256") else None,
        run_name=str(remote["run_name"]) if remote.get("run_name") else None,
        uploaded_at=str(remote.get("uploaded_at") or remote.get("last_modified"))
        if (remote.get("uploaded_at") or remote.get("last_modified"))
        else None,
        channel=channel,
        validation=remote.get("validation") if isinstance(remote.get("validation"), dict) else None,
        inference=remote.get("inference") if isinstance(remote.get("inference"), dict) else None,
    )


def _latest_checkpoint_from_manifest_or_listing(
    bucket: str, prefix: str, settings: Settings, *, required: bool
) -> dict[str, Any] | None:
    manifest_key = f"{prefix}/latest.json"
    try:
        response = _s3(settings).get_object(Bucket=bucket, Key=manifest_key)
        manifest = json.loads(response["Body"].read().decode("utf-8-sig"))
        manifest_bucket = str(manifest.get("bucket") or bucket)
        checkpoint_key = str(manifest.get("key") or manifest.get("latest_key") or "")
        if not checkpoint_key:
            raise RuntimeError(f"{manifest_key} does not contain a checkpoint key")
        remote = _head_checkpoint(manifest_bucket, checkpoint_key, settings)
        remote.update({key: value for key, value in manifest.items() if value is not None})
        remote["bucket"] = manifest_bucket
        remote["key"] = checkpoint_key
        return remote
    except ClientError as exc:
        if not _is_not_found(exc):
            raise

    return _latest_checkpoint_from_listing(bucket, prefix, settings, required=required)


def _latest_checkpoint_from_listing(
    bucket: str, prefix: str, settings: Settings, *, required: bool = True
) -> dict[str, Any] | None:
    candidates = _list_checkpoint_objects(bucket, prefix, settings)
    if not candidates:
        if required:
            raise FileNotFoundError(f"No canopy-yolo checkpoint weights found under s3://{bucket}/{prefix}/")
        return None

    latest = candidates[0]
    return _head_checkpoint_with_manifest(bucket, latest["Key"], prefix, settings)


def _list_checkpoints(bucket: str, prefix: str, settings: Settings) -> list[dict[str, Any]]:
    checkpoints: list[dict[str, Any]] = []
    for obj in _list_checkpoint_objects(bucket, prefix, settings):
        last_modified = obj.get("LastModified")
        key = obj["Key"]
        name = Path(key).name
        try:
            display_name = catalog_entry(key)["name"]
        except ValueError:
            display_name = None
        if name == "model.pt" and "/runs/" in key:
            name = Path(key).parent.name
        checkpoints.append(
            {
                "key": key,
                "uri": f"s3://{bucket}/{key}",
                "name": display_name or name,
                "size": obj.get("Size"),
                "last_modified": last_modified.isoformat() if last_modified else None,
            }
        )
    return checkpoints


def _list_checkpoint_objects(bucket: str, prefix: str, settings: Settings) -> list[dict[str, Any]]:
    paginator = _s3(settings).get_paginator("list_objects_v2")
    candidates: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/"):
        for obj in page.get("Contents", []):
            if _is_checkpoint_key(obj["Key"], prefix):
                candidates.append(obj)
    candidates.sort(key=lambda item: item["LastModified"], reverse=True)
    return candidates


def _read_active_selection(bucket: str, prefix: str, settings: Settings) -> dict[str, Any]:
    key = _active_manifest_key(settings, prefix)
    try:
        response = _s3(settings).get_object(Bucket=bucket, Key=key)
        selection = json.loads(response["Body"].read().decode("utf-8-sig"))
        if selection.get("mode") == "pinned" and selection.get("key"):
            return selection
        if selection.get("mode") == "auto_latest":
            return selection
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code not in {"NoSuchKey", "404", "NotFound"}:
            raise
    except Exception:
        return {"mode": "auto_latest", "key": None}
    return {"mode": "auto_latest", "key": None}


def _active_manifest_key(settings: Settings, prefix: str) -> str:
    return (settings.yolo_checkpoint_active_key or f"{prefix}/active.json").strip().lstrip("/")


def _checkpoint_bucket(settings: Settings) -> str:
    bucket = settings.yolo_checkpoint_bucket or settings.s3_bucket
    if not bucket:
        raise RuntimeError("CANOPY_YOLO_CHECKPOINT_BUCKET or CANOPY_S3_BUCKET is required")
    return bucket


def _is_checkpoint_key(key: str, prefix: str) -> bool:
    return _is_immutable_checkpoint_key(key, prefix)


def _is_immutable_checkpoint_key(key: str, prefix: str) -> bool:
    normalized = key.strip().lstrip("/")
    name = Path(normalized).name
    normalized_prefix = prefix.rstrip("/")
    if not normalized.startswith(f"{normalized_prefix}/"):
        return False
    if name.startswith("canopy-yolo-") and name.endswith(".pt"):
        return True
    return _is_run_checkpoint_key(normalized, normalized_prefix)


def _is_run_checkpoint_key(key: str, prefix: str) -> bool:
    normalized = key.strip().lstrip("/")
    normalized_prefix = prefix.rstrip("/")
    if not normalized.startswith(f"{normalized_prefix}/"):
        return False
    relative_parts = Path(normalized[len(normalized_prefix) + 1 :]).parts
    return (
        len(relative_parts) == 3
        and relative_parts[0] == "runs"
        and relative_parts[1] not in {"", ".", ".."}
        and relative_parts[-1] == "model.pt"
    )


def _head_checkpoint(bucket: str, key: str, settings: Settings) -> dict[str, Any]:
    try:
        response = _s3(settings).head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            raise FileNotFoundError(f"Model checkpoint not found: s3://{bucket}/{key}") from exc
        raise
    last_modified = response.get("LastModified")
    return {
        "bucket": bucket,
        "key": key,
        "etag": str(response.get("ETag", "")).strip('"'),
        "size": response.get("ContentLength"),
        "last_modified": last_modified.isoformat() if last_modified else None,
    }


def _local_checkpoint_is_current(model_path: Path, remote: dict[str, Any]) -> bool:
    if not model_path.exists():
        return False
    metadata = _read_local_metadata(model_path)
    return (
        metadata.get("bucket") == remote.get("bucket")
        and metadata.get("key") == remote.get("key")
        and metadata.get("etag") == remote.get("etag")
    )


def _cached_checkpoint_is_current(model_path: Path, remote: dict[str, Any]) -> bool:
    if not model_path.exists():
        return False
    expected_sha256 = remote.get("sha256")
    if expected_sha256:
        return _sha256_file(model_path).lower() == str(expected_sha256).lower()
    metadata = _read_local_metadata(model_path)
    return (
        bool(remote.get("etag"))
        and metadata.get("etag") == remote.get("etag")
        and (not remote.get("size") or model_path.stat().st_size == int(remote["size"]))
    )


def _download_checkpoint(model_path: Path, remote: dict[str, Any], settings: Settings) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_name(f"{model_path.name}.download")
    _s3(settings).download_file(remote["bucket"], remote["key"], str(tmp_path))
    os.replace(tmp_path, model_path)
    _metadata_path(model_path).write_text(json.dumps(remote, indent=2), encoding="utf-8")


def _read_local_metadata(model_path: Path) -> dict[str, Any]:
    metadata_path = _metadata_path(model_path)
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_name(f"{model_path.name}.remote.json")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_not_found(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") in {"NoSuchKey", "404", "NotFound"}


def _s3(settings: Settings):
    return boto3.client("s3", region_name=settings.aws_region)
