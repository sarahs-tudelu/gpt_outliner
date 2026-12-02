from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import Settings  # noqa: E402
from app.model_weights import promote_yolo_weight, resolve_promotable_yolo_weight  # noqa: E402


def main() -> int:
    args = _parse_args()
    boto3.setup_default_session(profile_name=args.profile, region_name=args.region)
    bucket = args.bucket or _stack_bucket(args.stack_name, args.region)
    settings = Settings(
        aws_region=args.region,
        yolo_remote_enabled=True,
        yolo_checkpoint_bucket=bucket,
        yolo_checkpoint_prefix=args.prefix,
    )
    if args.dry_run:
        reference = resolve_promotable_yolo_weight(settings, args.ref)
        payload = {
            "dry_run": True,
            "would_promote": args.channel,
            "model_reference": reference.model_dump(mode="json", exclude_none=True),
        }
    else:
        reference = promote_yolo_weight(
            settings,
            args.channel,
            args.ref,
            expected_sha256=args.expected_sha256,
            validation_evidence=args.validation_evidence,
            allow_direct_production=args.allow_direct_production,
        )
        payload = {
            "dry_run": False,
            "promoted": args.channel,
            "model_reference": reference.model_dump(mode="json", exclude_none=True),
        }
    print(json.dumps(payload, indent=2))
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explicitly promote an immutable Canopy YOLO model to an operational channel."
    )
    parser.add_argument("--channel", required=True, choices=["best-validated", "production"])
    parser.add_argument("--ref", required=True, help="Immutable checkpoint key or an existing model channel.")
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Required for mutation; refuse promotion unless the resolved hash matches.",
    )
    parser.add_argument(
        "--validation-evidence",
        default=None,
        help="Required for best-validated; URI/path of the reviewed Vectrim regression evidence.",
    )
    parser.add_argument(
        "--allow-direct-production",
        action="store_true",
        help="Break-glass: permit production from a run instead of best-validated (requires evidence).",
    )
    parser.add_argument("--bucket", default=None, help="Model registry bucket; defaults to the CDK stack output.")
    parser.add_argument("--prefix", default="training/yolo/checkpoints")
    parser.add_argument("--stack-name", default="CanopyDetectorStack")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Resolve and print the model without changing a channel.")
    args = parser.parse_args()
    if not args.dry_run and not args.expected_sha256:
        parser.error("--expected-sha256 is required unless --dry-run is set")
    return args


def _stack_bucket(stack_name: str, region: str) -> str:
    response = boto3.client("cloudformation", region_name=region).describe_stacks(StackName=stack_name)
    outputs = {
        item["OutputKey"]: item["OutputValue"]
        for item in response["Stacks"][0].get("Outputs", [])
    }
    bucket = outputs.get("ModelRegistryBucketName") or outputs.get("ArtifactsBucketName")
    if not bucket:
        raise RuntimeError(
            f"Stack {stack_name!r} has no ModelRegistryBucketName or ArtifactsBucketName output; pass --bucket."
        )
    return bucket


if __name__ == "__main__":
    raise SystemExit(main())
