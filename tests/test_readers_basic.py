import pytest

from rag_service.core.exceptions import BadRequestError
from rag_service.ingestion.readers import default_registry


def test_text_reader_metadata_and_unicode():
    registry = default_registry()
    docs = registry.read("你好，RAG。\n第二行".encode(), "notes.txt")
    assert len(docs) == 1
    assert docs[0].text == "你好，RAG。\n第二行"
    assert docs[0].metadata["file_type"] == "text"
    assert docs[0].metadata["encoding"] == "utf-8"


def test_markdown_reader_extracts_title():
    docs = default_registry().read("# 企业知识库\n\n正文内容".encode(), "guide.md")
    assert docs[0].metadata["title"] == "企业知识库"
    assert "正文内容" in docs[0].text


def test_json_reader_flattens_list():
    docs = default_registry().read('[{"name":"张三","age":30},{"name":"李四","age":25}]'.encode(), "people.json")
    assert docs[0].metadata["records"] == 2
    assert '"name": "张三"' in docs[0].text
    assert "\n" in docs[0].text


def test_json_reader_invalid_raises():
    with pytest.raises(BadRequestError):
        default_registry().read(b"{not-json", "bad.json")


def test_unsupported_format_and_empty_file():
    registry = default_registry()
    with pytest.raises(BadRequestError):
        registry.read(b"data", "archive.zip")
    with pytest.raises(BadRequestError):
        registry.read(b"", "a.txt")
    assert ".md" in registry.supported_extensions
