import pymupdf

from rag_service.ingestion.multimodal import PdfMultimodalProcessor
from rag_service.ingestion.pipeline import IngestionService
from tests.fakes import HashEmbedder, InMemoryRepository


def make_pdf_with_image(text: str = "Quarterly revenue report 2026") -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_text((50, 50), text)
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pixmap.set_rect(pixmap.irect, (200, 10, 10))
    page.insert_image(pymupdf.Rect(50, 80, 150, 180), pixmap=pixmap)
    data = document.tobytes()
    document.close()
    return data


class FakeVision:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[dict] = []

    async def describe(self, image: bytes, prompt: str, *, mime_type: str = "image/png") -> str:
        self.calls.append({"image": image, "prompt": prompt, "mime_type": mime_type})
        if self.error:
            raise self.error
        return "示意图展示了营收柱状图，2026 年第一季度增长 12%"


class FakeStorage:
    def __init__(self):
        self.put: list[tuple[str, bytes, str]] = []
        self.urls: list[tuple[str, int]] = []

    async def put_object(self, object_name: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.put.append((object_name, data, content_type))
        return object_name

    async def presigned_url(self, object_name: str, expires_seconds: int = 3600) -> str:
        self.urls.append((object_name, expires_seconds))
        return f"https://minio.local/rag-files/{object_name}?sig=ok"


async def test_pdf_multimodal_extracts_text_and_image_tags():
    storage = FakeStorage()
    vision = FakeVision()
    processor = PdfMultimodalProcessor(vision_model=vision, object_storage=storage)
    docs = await processor.process_pdf(make_pdf_with_image(), "report.pdf")
    assert len(docs) == 1
    document = docs[0]
    assert "Quarterly revenue report 2026" in document.text
    assert '<image src="https://minio.local/rag-files/pdf-images/' in document.text
    assert "示意图展示了营收柱状图" in document.text
    assert document.metadata["images"] == 1
    assert document.metadata["multimodal"] is True
    assert document.metadata["page"] == 1
    assert len(vision.calls) == 1
    assert vision.calls[0]["mime_type"] == "image/png"
    assert vision.calls[0]["image"].startswith(b"\x89PNG")
    assert storage.put[0][1].startswith(b"\x89PNG")
    assert storage.put[0][2] == "image/png"


async def test_pdf_multimodal_degrades_when_vision_fails_and_storage_missing():
    vision = FakeVision(error=RuntimeError("vision timeout"))
    processor = PdfMultimodalProcessor(vision_model=vision)
    docs = await processor.process_pdf(make_pdf_with_image(), "report.pdf")
    assert len(docs) == 1
    assert "<image src=" in docs[0].text
    assert 'description=""' in docs[0].text
    assert "image://report.pdf/page-1/img-1.png" in docs[0].text
    assert docs[0].metadata["images"] == 1


async def test_pdf_without_images_still_returns_text():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Plain text page")
    data = document.tobytes()
    document.close()
    docs = await PdfMultimodalProcessor(vision_model=FakeVision()).process_pdf(data, "plain.pdf")
    assert docs[0].text == "Plain text page"
    assert docs[0].metadata["images"] == 0


async def test_ingestion_pipeline_uses_multimodal_processor_for_pdf():
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    processor = PdfMultimodalProcessor(vision_model=FakeVision(), object_storage=FakeStorage())
    service = IngestionService(
        repository=repository,
        embedder=embedder,
        chunk_size=300,
        chunk_overlap=20,
        multimodal_processor=processor,
    )
    result = await service.ingest_bytes(make_pdf_with_image("Annual report with chart"), "annual.pdf")
    chunks = await repository.get_chunks(result.document_id)
    assert result.chunk_count == len(chunks) >= 1
    joined = "\n".join(chunk.text for chunk in chunks)
    assert "Annual report with chart" in joined
    assert "<image" in joined
    assert "示意图展示了营收柱状图" in joined
    assert any(chunk.metadata["doc_type"] == "pdf" for chunk in chunks)
