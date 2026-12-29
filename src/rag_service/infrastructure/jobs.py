"""Background ingestion job manager with pluggable persistence (memory / Redis)."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from rag_service.core.logging import get_logger
from rag_service.domain.models import JobRecord, JobStatus, utcnow

logger = get_logger("rag_service.jobs")


class InMemoryJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}

    async def save(self, record: JobRecord) -> None:
        self._jobs[record.id] = record.model_copy(deep=True)

    async def get(self, job_id: str) -> JobRecord | None:
        record = self._jobs.get(job_id)
        return record.model_copy(deep=True) if record else None


class RedisJobStore:
    def __init__(
        self, *, url: str = "redis://localhost:6379/0", client: Any | None = None, ttl_seconds: int = 86400
    ) -> None:
        if client is not None:
            self.redis = client
            self._owns_client = False
        else:
            import redis.asyncio as aioredis

            self.redis = aioredis.from_url(url, decode_responses=True)
            self._owns_client = True
        self.prefix = "rag:job:"
        self.ttl_seconds = ttl_seconds

    async def save(self, record: JobRecord) -> None:
        await self.redis.set(f"{self.prefix}{record.id}", record.model_dump_json(), ex=self.ttl_seconds)

    async def get(self, job_id: str) -> JobRecord | None:
        raw = await self.redis.get(f"{self.prefix}{job_id}")
        if not raw:
            return None
        return JobRecord.model_validate_json(raw)

    async def close(self) -> None:
        if self._owns_client and hasattr(self.redis, "aclose"):
            await self.redis.aclose()


class JobManager:
    def __init__(
        self,
        *,
        ingestion: Any,
        store: Any | None = None,
        max_concurrent: int = 2,
    ) -> None:
        self.ingestion = ingestion
        self.store = store or InMemoryJobStore()
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent))
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def _save(self, record: JobRecord) -> None:
        record.updated_at = utcnow()
        await self.store.save(record)

    async def submit_ingest(
        self,
        data: bytes,
        file_name: str,
        *,
        splitter: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex
        record = JobRecord(id=job_id, job_type="ingest", status=JobStatus.QUEUED, stage="queued", progress=0.0)
        await self._save(record)
        task = asyncio.create_task(
            self._run_ingest(job_id, data, file_name, splitter, chunk_size, chunk_overlap),
            name=f"ingest-{job_id}",
        )
        self._tasks[job_id] = task

        def _cleanup(_task: asyncio.Task[None], key: str = job_id) -> None:
            self._tasks.pop(key, None)

        task.add_done_callback(_cleanup)
        return record

    async def _run_ingest(
        self,
        job_id: str,
        data: bytes,
        file_name: str,
        splitter: str | None,
        chunk_size: int | None,
        chunk_overlap: int | None,
    ) -> None:
        record = await self.store.get(job_id)
        if record is None:
            return
        record.status = JobStatus.RUNNING
        record.stage = "processing"
        record.progress = 0.5
        await self._save(record)
        try:
            async with self._semaphore:
                result = await self.ingestion.ingest_bytes(
                    data,
                    file_name,
                    splitter=splitter,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            record.status = JobStatus.COMPLETED
            record.stage = "completed"
            record.progress = 1.0
            record.document_id = result.document_id
            record.result = result.model_dump(mode="json")
        except Exception as exc:
            record.status = JobStatus.FAILED
            record.stage = "failed"
            record.progress = 1.0
            record.error = str(exc)[:500]
            logger.warning("ingest_job_failed", job_id=job_id, error=str(exc))
        await self._save(record)

    async def get(self, job_id: str) -> JobRecord | None:
        return await self.store.get(job_id)

    async def wait(self, job_id: str, *, timeout: float = 10.0, poll_interval: float = 0.02) -> JobRecord | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = await self.get(job_id)
            if record is None or record.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                return record
            await asyncio.sleep(poll_interval)
        return await self.get(job_id)

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        if hasattr(self.store, "close"):
            await self.store.close()
