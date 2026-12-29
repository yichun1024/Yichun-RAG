from rag_service.infrastructure.storage import MinioObjectStorage


class FakeMinioClient:
    def __init__(self, exists: bool = False):
        self.exists = exists
        self.buckets_created: list[str] = []
        self.objects: dict[str, dict] = {}
        self.presign_calls: list[dict] = []

    def bucket_exists(self, bucket: str) -> bool:
        return self.exists

    def make_bucket(self, bucket: str) -> None:
        self.exists = True
        self.buckets_created.append(bucket)

    def put_object(self, bucket: str, object_name: str, data, length: int, content_type: str = "") -> None:
        self.objects[object_name] = {
            "bucket": bucket,
            "data": data.read(length),
            "content_type": content_type,
        }

    def presigned_get_object(self, bucket: str, object_name: str, expires=None) -> str:
        self.presign_calls.append({"bucket": bucket, "object_name": object_name, "expires": expires})
        return f"https://minio.local/{bucket}/{object_name}?signature=ok"


async def test_storage_creates_bucket_and_uploads():
    client = FakeMinioClient(exists=False)
    storage = MinioObjectStorage(endpoint="unused", access_key="a", secret_key="b", bucket="rag", client=client)
    await storage.ensure_bucket()
    await storage.ensure_bucket()
    assert client.buckets_created == ["rag"]
    name = await storage.put_object("docs/a.txt", b"hello", "text/plain")
    assert name == "docs/a.txt"
    assert client.objects["docs/a.txt"]["data"] == b"hello"
    assert client.objects["docs/a.txt"]["content_type"] == "text/plain"

    url = await storage.presigned_url("docs/a.txt", expires_seconds=120)
    assert "docs/a.txt" in url
    assert client.presign_calls[0]["expires"].total_seconds() == 120


async def test_storage_uploads_when_bucket_exists():
    client = FakeMinioClient(exists=True)
    storage = MinioObjectStorage(endpoint="unused", access_key="a", secret_key="b", bucket="rag", client=client)
    await storage.ensure_bucket()
    assert client.buckets_created == []
