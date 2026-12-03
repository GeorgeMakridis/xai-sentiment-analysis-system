from __future__ import annotations

import io
import re
from typing import List

import os

import urllib3
from minio import Minio
import config


def bounded_http_client() -> urllib3.PoolManager:
    """HTTP client with timeouts, so an unreachable RustFS fails fast instead of hanging.

    Without this, the minio SDK waits indefinitely and a single request can block
    a worker (and the user's spinner) for minutes.
    """
    return urllib3.PoolManager(
        timeout=urllib3.Timeout(
            connect=float(os.getenv("STORAGE_CONNECT_TIMEOUT", "5")),
            read=float(os.getenv("STORAGE_READ_TIMEOUT", "60")),
        ),
        retries=urllib3.Retry(total=2, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504]),
        maxsize=10,
    )


def _natural_key(name: str) -> list:
    """Sort key that orders i_2 before i_10."""
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


class StorageClient:
    def __init__(self):
        self._client = Minio(
            config.MINIO_ENDPOINT,
            access_key=config.MINIO_ACCESS_KEY,
            secret_key=config.MINIO_SECRET_KEY,
            secure=config.MINIO_SECURE,
            http_client=bounded_http_client(),
        )

    def get_object_bytes(self, bucket: str, object_name: str) -> bytes:
        response = self._client.get_object(bucket, object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def put_object_bytes(self, bucket: str, object_name: str, data: bytes, content_type: str = "application/octet-stream"):
        self._client.put_object(
            bucket, object_name,
            data=io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )

    def list_object_names(self, bucket: str, prefix: str) -> List[str]:
        """Return the names of all objects under a prefix (recursive)."""
        return [
            obj.object_name
            for obj in self._client.list_objects(bucket, prefix=prefix, recursive=True)
            if obj.object_name
        ]

    def list_folders(self, bucket: str, prefix: str) -> List[str]:
        """Return immediate child folder names under prefix (sorted naturally)."""
        if prefix and not prefix.endswith("/"):
            prefix = prefix + "/"
        names = set()
        for obj in self._client.list_objects(bucket, prefix=prefix, recursive=True):
            key = obj.object_name or ""
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix):]
            if "/" not in rest:
                continue
            names.add(rest.split("/", 1)[0])
        return sorted(names, key=_natural_key)

    def ref(self, bucket: str, object_name: str) -> str:
        """Return a minio:// reference URL."""
        return f"minio://{bucket}/{object_name}"
