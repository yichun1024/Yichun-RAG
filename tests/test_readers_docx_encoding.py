from io import BytesIO

from docx import Document

from rag_service.ingestion.readers import default_registry
from rag_service.ingestion.readers.base import decode_text


def make_docx() -> bytes:
    document = Document()
    document.core_properties.title = "年度报告"
    document.add_heading("第一章 概述", level=1)
    document.add_paragraph("这是正文第一段。")
    document.add_heading("1.1 细节", level=2)
    document.add_paragraph("这是正文第二段。")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "指标"
    table.rows[0].cells[1].text = "数值"
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_reader_extracts_headings_paragraphs_and_tables():
    docs = default_registry().read(make_docx(), "report.docx")
    assert len(docs) == 1
    text = docs[0].text
    assert "# 第一章 概述" in text
    assert "## 1.1 细节" in text
    assert "这是正文第一段。" in text
    assert "指标 | 数值" in text
    metadata = docs[0].metadata
    assert metadata["file_type"] == "docx"
    assert metadata["title"] == "年度报告"
    assert metadata["headings"][0] == {"level": "1", "text": "第一章 概述"}
    assert metadata["headings"][1]["level"] == "2"


def test_decode_text_detects_gbk_and_utf16():
    original = "第三季度营收1.2亿元，同比增长明显。"
    text, encoding = decode_text(original.encode("gbk"))
    assert text == original
    assert encoding in {"gbk", "gb18030", "cp936"}
    text16, encoding16 = decode_text(original.encode("utf-16"))
    assert text16 == original
    assert encoding16 == "utf-16"
