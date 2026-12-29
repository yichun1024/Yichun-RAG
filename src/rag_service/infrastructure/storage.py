"""MinIO object storage adapter (sync SDK wrapped with asyncio.to_thread)."""

from __future__ import annotations

import asyncio
import io
from datetime import timedelta
from typing import Any

from minio import Minio

from rag_service.core.exceptions import UpstreamError


class MinioObjectStorage:
    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool = False,
        client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self.client = client or Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self._bucket_ready = False

    async def ensure_bucket(self) -> None:
        if self._bucket_ready:
            return
        exists = await asyncio.to_thread(self.client.bucket_exists, self.bucket)
        if not exists:
            await asyncio.to_thread(self.client.make_bucket, self.bucket)
        self._bucket_ready = True

    async def put_object(self, object_name: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        await self.ensure_bucket()
        try:
            await asyncio.to_thread(
                self.client.put_object,
                self.bucket,
                object_name,
                io.BytesIO(data),
                len(data),
                content_type=content_type,
            )
        except Exception as exc:
            raise UpstreamError("MinIO upload failed", details={"error": str(exc)}) from exc
        return object_name

    async def presigned_url(self, object_name: str, expires_seconds: int = 3600) -> str:
        try:
            url: str = await asyncio.to_thread(
                self.client.presigned_get_object,
                self.bucket,
                object_name,
                expires=timedelta(seconds=expires_seconds),
            )
            return url
        except Exception as exc:
            raise UpstreamError("MinIO presigned URL failed", details={"error": str(exc)}) from exc
