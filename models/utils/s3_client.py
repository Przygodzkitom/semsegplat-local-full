"""
Shared S3 storage access.

Every part of the platform (Streamlit app, Label Studio auto-config, training
subprocesses, evaluation) reads its storage settings and builds its boto3
client here, so the S3 backend can be swapped or reconfigured in one place.

Settings come from environment variables:

    S3_ENDPOINT    default http://localhost:9000 (http://s3:9000 inside Docker Compose)
    S3_ACCESS_KEY
    S3_SECRET_KEY
    S3_BUCKET      default segmentation-platform
    S3_REGION      default us-east-1
"""

import os
from dataclasses import dataclass
from typing import Iterator, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

DEFAULT_ENDPOINT = "http://localhost:9000"
DEFAULT_ACCESS_KEY = "s3admin"
DEFAULT_SECRET_KEY = "s3admin-secret"
DEFAULT_BUCKET = "segmentation-platform"
DEFAULT_REGION = "us-east-1"


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class S3Settings:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    region: str


def get_s3_settings() -> S3Settings:
    """Read S3 settings from the environment."""
    return S3Settings(
        endpoint=_env("S3_ENDPOINT", DEFAULT_ENDPOINT),
        access_key=_env("S3_ACCESS_KEY", DEFAULT_ACCESS_KEY),
        secret_key=_env("S3_SECRET_KEY", DEFAULT_SECRET_KEY),
        bucket=_env("S3_BUCKET", DEFAULT_BUCKET),
        region=_env("S3_REGION", DEFAULT_REGION),
    )


def get_bucket_name() -> str:
    return get_s3_settings().bucket


def get_s3_client(settings: Optional[S3Settings] = None):
    """Create a boto3 S3 client for the configured endpoint (path-style addressing)."""
    s = settings or get_s3_settings()
    return boto3.client(
        "s3",
        endpoint_url=s.endpoint,
        aws_access_key_id=s.access_key,
        aws_secret_access_key=s.secret_key,
        region_name=s.region,
        config=Config(s3={"addressing_style": "path"}),
    )


def ensure_bucket(client=None, bucket: Optional[str] = None) -> bool:
    """Create the bucket if it does not exist. Returns True if it was created."""
    client = client or get_s3_client()
    bucket = bucket or get_bucket_name()
    try:
        client.head_bucket(Bucket=bucket)
        return False
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code")
        if code not in ("404", "NoSuchBucket", "NotFound"):
            raise
    client.create_bucket(Bucket=bucket)
    return True


def iter_objects(client, bucket: str, prefix: str = "") -> Iterator[dict]:
    """Yield every object under a prefix, following pagination (list_objects_v2 returns at most 1000 per call)."""
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        yield from page.get("Contents", [])
