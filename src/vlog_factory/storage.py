"""Where generated files live: a local folder for fake runs, an S3 bucket for real ones."""

import os
import re
from pathlib import Path
from typing import Any, Protocol


class Storage(Protocol):
    def put(self, key: str, data: bytes) -> None: ...

    def get(self, key: str) -> bytes | None:
        """Return the object, or None if it doesn't exist."""
        ...

    def exists(self, key: str) -> bool:
        """True only for an object with content: an empty file is an interrupted write."""
        ...


def write_atomic(path: Path, data: bytes) -> None:
    """Replace a file in one step, so a kill never leaves half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


class LocalStorage:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Key leaves the storage folder: {key}")
        return path

    def put(self, key: str, data: bytes) -> None:
        write_atomic(self._path(key), data)

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None

    def exists(self, key: str) -> bool:
        path = self._path(key)
        return path.is_file() and path.stat().st_size > 0


class S3Storage:
    """Any S3-compatible bucket. Credentials come from the standard AWS settings."""

    def __init__(self, bucket: str, client: Any = None) -> None:
        if not bucket or "/" in bucket:
            raise ValueError("BUCKET must be a bucket name only, without s3://.")
        if client is None:
            import boto3

            endpoint = os.getenv("S3_ENDPOINT_URL", "https://storage.eu-north1.nebius.cloud")
            # Requests are signed for a region: storage.eu-north1.nebius.cloud -> eu-north1
            found = re.search(r"//storage\.([a-z0-9-]+)\.", endpoint)
            region = found[1] if found else None  # None: use the AWS profile's region
            client = boto3.client("s3", endpoint_url=endpoint, region_name=region)
        self.bucket = bucket
        self.client = client

    @staticmethod
    def _missing(error: Exception) -> bool:
        code = getattr(error, "response", {}).get("Error", {}).get("Code")
        return code in {"NoSuchKey", "NotFound", "404"}

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key: str) -> bytes | None:
        from botocore.exceptions import ClientError

        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as error:
            if self._missing(error):
                return None
            raise

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            head = self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if self._missing(error):
                return False
            raise
        return head["ContentLength"] > 0
