import pytest

from rag_service.ingestion.splitters.overlap import OverlapParagraphSplitter


def test_short_text_is_single_chunk():
    splitter = OverlapParagraphSplitter(chunk_size=50, overlap=10)
    drafts = splitter.split("  短文本  ", {"file_name": "a.txt"})
    assert len(drafts) == 1
    assert drafts[0].text == "短文本"
    assert drafts[0].index == 0
    assert drafts[0].metadata["file_name"] == "a.txt"
    assert drafts[0].metadata["chunk_size"] == 50


def test_empty_text_returns_no_chunks():
    assert OverlapParagraphSplitter().split("   ") == []


def test_chunks_respect_size_and_overlap():
    text = "".join(f"第{i}句内容比较完整。" for i in range(1, 20))
    splitter = OverlapParagraphSplitter(chunk_size=30, overlap=6)
    drafts = splitter.split(text)
    assert len(drafts) > 1
    assert [d.index for d in drafts] == list(range(len(drafts)))
    for draft in drafts:
        assert 0 < len(draft.text) <= 30
        assert draft.text in text
    for previous, current in zip(drafts, drafts[1:], strict=False):
        overlap = previous.text[-6:]
        assert current.text.startswith(overlap)


def test_prefers_sentence_boundary():
    text = "第一句话写了十个字。" + "第二句话也写了十个字。" + "第三句话继续写满十个字。"
    splitter = OverlapParagraphSplitter(chunk_size=15, overlap=2)
    drafts = splitter.split(text)
    assert drafts[0].text.endswith("。")
    assert len(drafts) >= 2


def test_hard_split_without_punctuation_terminates():
    text = "a" * 105
    drafts = OverlapParagraphSplitter(chunk_size=40, overlap=5).split(text)
    assert all(len(d.text) <= 40 for d in drafts)
    assert drafts[-1].text.endswith("a")
    assert drafts[0].text == "a" * 40


def test_invalid_parameters():
    with pytest.raises(ValueError):
        OverlapParagraphSplitter(chunk_size=0)
    with pytest.raises(ValueError):
        OverlapParagraphSplitter(chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        OverlapParagraphSplitter(chunk_size=10, overlap=-1)
