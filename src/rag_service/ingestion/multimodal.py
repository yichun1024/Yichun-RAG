"""Multimodal PDF processing: extract text and images, describe images with a vision model."""

from __future__ import annotations

import html
import uuid
from typing import Any

import pymupdf

from rag_service.core.exceptions import BadRequestError
from rag_service.core.logging import get_logger
from rag_service.domain.models import ParsedDocument

logger = get_logger("rag_service.multimodal")

DEFAULT_IMAGE_PROMPT = "请用简洁的中文描述这张图片的内容，重点说明其中与文档问答相关的文字、图表、数字或结构信息。"


class PdfMultimodalProcessor:
    def __init__(
        self,
        *,
        vision_model: Any,
        object_storage: Any = None,
        prompt: str = DEFAULT_IMAGE_PROMPT,
        url_expires_seconds: int = 7 * 24 * 3600,
        max_images_per_page: int = 8,
    ) -> None:
        self.vision_model = vision_model
        self.object_storage = object_storage
        self.prompt = prompt
        self.url_expires_seconds = url_expires_seconds
        self.max_images_per_page = max_images_per_page

    async def _store_image(self, png: bytes, file_name: str, page: int, index: int) -> str:
        if self.object_storage is not None:
            object_name = f"pdf-images/{uuid.uuid4().hex}_p{page}_i{index}.png"
            try:
                await self.object_storage.put_object(object_name, png, "image/png")
                url: str = await self.object_storage.presigned_url(
                    object_name, expires_seconds=self.url_expires_seconds
                )
                return url
            except Exception:
                logger.warning("multimodal_image_store_failed", exc_info=True)
        return f"image://{file_name}/page-{page}/img-{index}.png"

    async def _extract_page_images(
        self, document: pymupdf.Document, page: pymupdf.Page, file_name: str, page_number: int
    ) -> list[str]:
        tags: list[str] = []
        for index, image_info in enumerate(page.get_images(full=True)[: self.max_images_per_page], start=1):
            xref = image_info[0]
            try:
                pixmap = pymupdf.Pixmap(document, xref)
                if pixmap.n - pixmap.alpha >= 4:
                    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
                png = pixmap.tobytes("png")
            except Exception:
                logger.warning("multimodal_image_extract_failed", page=page_number, xref=xref, exc_info=True)
                continue
            try:
                description = (await self.vision_model.describe(png, self.prompt, mime_type="image/png")).strip()
            except Exception:
                logger.warning("multimodal_image_describe_failed", page=page_number, xref=xref, exc_info=True)
                description = ""
            src = await self._store_image(png, file_name, page_number, index)
            safe_desc = html.escape(description, quote=True)
            safe_src = html.escape(src, quote=True)
            tags.append(f'<image src="{safe_src}" description="{safe_desc}"></image>')
        return tags

    async def process_pdf(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        try:
            document = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise BadRequestError(f"Invalid PDF file: {exc}") from exc
        try:
            if document.needs_pass:
                raise BadRequestError("Encrypted PDF files are not supported")
            total_pages = document.page_count
            results: list[ParsedDocument] = []
            for page_index in range(total_pages):
                page = document.load_page(page_index)
                text = page.get_text("text").strip()
                tags = await self._extract_page_images(document, page, file_name, page_index + 1)
                content = text
                if tags:
                    content = f"{text}\n\n" + "\n".join(tags) if text else "\n".join(tags)
                if not content.strip():
                    continue
                results.append(
                    ParsedDocument(
                        text=content,
                        metadata={
                            "file_name": file_name,
                            "file_type": "pdf",
                            "page": page_index + 1,
                            "total_pages": total_pages,
                            "images": len(tags),
                            "multimodal": True,
                        },
                    )
                )
            if not results:
                results.append(
                    ParsedDocument(
                        text="",
                        metadata={
                            "file_name": file_name,
                            "file_type": "pdf",
                            "total_pages": total_pages,
                            "scanned": True,
                        },
                    )
                )
            return results
        finally:
            document.close()
