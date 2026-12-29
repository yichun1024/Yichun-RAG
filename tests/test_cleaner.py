from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.cleaner import DocumentCleaner


def test_cleaning_preserves_paragraphs_and_punctuation():
    raw = "  第一段：营收增长12%。\r\n\r\n第一段：营收增长12%。\r\n  第二段\t内容，含全角　空格。  "
    cleaned = DocumentCleaner.clean_text(raw)
    assert cleaned == "第一段：营收增长12%。\n第二段 内容，含全角 空格。"


def test_cleaning_removes_zero_width_and_control_chars():
    raw = "正常\u200b文本\x00内容\x07\n下一行\ufeff"
    assert DocumentCleaner.clean_text(raw) == "正常文本内容\n下一行"


def test_cleaning_dedupes_repeated_paragraphs_preserving_order():
    raw = "A段\nB段\nA段\nC段\nB段"
    assert DocumentCleaner.clean_text(raw) == "A段\nB段\nC段"


def test_clean_documents_filters_empty_and_keeps_metadata():
    docs = [
        ParsedDocument(text="  ", metadata={"page": 1}),
        ParsedDocument(text="有效内容\n\n有效内容", metadata={"page": 2, "file_name": "a.pdf"}),
    ]
    result = DocumentCleaner.clean_documents(docs)
    assert len(result) == 1
    assert result[0].text == "有效内容"
    assert result[0].metadata["page"] == 2


def test_clean_empty_text():
    assert DocumentCleaner.clean_text("") == ""
