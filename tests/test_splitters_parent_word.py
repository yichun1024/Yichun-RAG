from io import BytesIO

import pytest
from docx import Document

from rag_service.ingestion.splitters.parent_child import ParentChildSplitter
from rag_service.ingestion.splitters.word_heading import WordHeaderSplitter


def test_parent_child_links_children_to_parent():
    text = "".join(f"第{i}条规则：所有操作必须记录审计日志，并且保留至少一百八十天。" for i in range(1, 30))
    splitter = ParentChildSplitter(parent_size=150, child_size=60, child_overlap=10)
    drafts = splitter.split(text, {"file_name": "rules.txt"})
    assert len(drafts) > 3
    for draft in drafts:
        assert len(draft.text) <= 60
        assert draft.parent_index is not None
        assert draft.text in draft.metadata["parent_text"]
        assert draft.metadata["file_name"] == "rules.txt"
        assert draft.metadata["splitter"] == "parent_child"
        assert draft.metadata["parent_char_count"] <= 150
    assert len({draft.parent_index for draft in drafts}) >= 2
    assert [draft.index for draft in drafts] == list(range(len(drafts)))


def test_parent_child_invalid_sizes():
    with pytest.raises(ValueError):
        ParentChildSplitter(parent_size=100, child_size=200)


def test_parent_child_empty_text():
    assert ParentChildSplitter().split("  ") == []


def make_docx() -> bytes:
    document = Document()
    document.add_heading("第一章 总则", level=1)
    document.add_paragraph("总则正文。")
    document.add_heading("1.1 适用范围", level=2)
    document.add_paragraph("适用范围正文。")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_word_header_splitter_from_docx_bytes():
    drafts = WordHeaderSplitter().split_docx(make_docx(), "policy.docx")
    assert len(drafts) == 2
    assert drafts[0].metadata["heading_path"] == "h1: 第一章 总则"
    assert drafts[1].metadata["heading_path"] == "h1: 第一章 总则 > h2: 1.1 适用范围"
    assert drafts[0].metadata["splitter"] == "word_header"
    assert drafts[0].metadata["file_name"] == "policy.docx"
    assert "总则正文。" in drafts[0].text
