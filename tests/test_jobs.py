import time

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import JobRecord, JobStatus
from rag_service.infrastructure.jobs import JobManager, RedisJobStore
from rag_service.main import create_app
from tests.helpers import fake_container

DOC = "差旅报销制度：出差报销必须提供发票，报销申请需在十五天内提交财务审核。住宿标准为每晚六百元。"


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    async def set(self, key, value, ex=None):
        self.store[key] = value
        self.ttls[key] = ex or 0

    async def get(self, key):
        return self.store.get(key)


async def test_redis_job_store_roundtrip():
    fake = FakeRedis()
    store = RedisJobStore(client=fake, ttl_seconds=300)
    manager = JobManager(ingestion=None, store=store)
    await manager._save(JobRecord(id="job-1", job_type="ingest", status=JobStatus.QUEUED, stage="queued", progress=0.0))
    loaded = await store.get("job-1")
    assert loaded is not None
    assert loaded.job_type == "ingest" and loaded.status == JobStatus.QUEUED
    assert fake.ttls["rag:job:job-1"] == 300
    assert await store.get("missing") is None


async def test_job_manager_completes_ingestion_job():
    container = fake_container(Settings())
    manager = container.job_manager
    assert manager is not None
    record = await manager.submit_ingest(DOC.encode(), "policy.txt", chunk_size=40, chunk_overlap=5)
    assert record.status == JobStatus.QUEUED
    final = await manager.wait(record.id)
    assert final is not None
    assert final.status == JobStatus.COMPLETED
    assert final.progress == 1.0
    assert final.stage == "completed"
    assert final.document_id
    assert final.result is not None
    assert final.result["chunk_count"] >= 1
    stored = await container.repository.get(final.document_id)
    assert stored is not None


async def test_job_manager_records_failure():
    class FailingIngestion:
        async def ingest_bytes(self, *args, **kwargs):
            raise BadRequestError("ingestion exploded")

    manager = JobManager(ingestion=FailingIngestion())
    record = await manager.submit_ingest(b"data", "bad.txt")
    final = await manager.wait(record.id)
    assert final is not None
    assert final.status == JobStatus.FAILED
    assert final.stage == "failed"
    assert "ingestion exploded" in (final.error or "")
    assert await manager.get("missing") is None
    await manager.shutdown()


def test_ingest_job_endpoints():
    container = fake_container(Settings())
    with TestClient(create_app(container.settings, container=container)) as client:
        submit = client.post(
            "/api/v1/documents/ingest-jobs",
            files={"file": ("policy.txt", DOC.encode(), "text/plain")},
            data={"chunk_size": "40", "chunk_overlap": "5"},
        )
        assert submit.status_code == 200
        job_id = submit.json()["data"]["id"]
        assert submit.json()["data"]["status"] == "queued"

        job = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = client.get(f"/api/v1/jobs/{job_id}").json()["data"]
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)
        assert job is not None and job["status"] == "completed"
        assert job["document_id"]
        docs = client.get("/api/v1/documents").json()["data"]
        assert docs["total"] == 1

        missing = client.get("/api/v1/jobs/does-not-exist")
        assert missing.status_code == 404


def test_ingest_job_validation_and_unavailable():
    container = fake_container(Settings())
    with TestClient(create_app(container.settings, container=container)) as client:
        bad = client.post("/api/v1/documents/ingest-jobs", files={"file": ("bad.pdf", b"not pdf", "application/pdf")})
        assert bad.status_code == 400
    container2 = fake_container(Settings(), with_ingestion=False)
    container2.job_manager = None
    with TestClient(create_app(container2.settings, container=container2)) as client:
        unavailable = client.post(
            "/api/v1/documents/ingest-jobs", files={"file": ("ok.txt", DOC.encode(), "text/plain")}
        )
        assert unavailable.status_code == 503
