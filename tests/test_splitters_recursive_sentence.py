import pytest

from rag_service.ingestion.splitters.recursive import RecursiveCharacterTextSplitter
from rag_service.ingestion.splitters.sentence import SentenceSplitter


def test_recursive_respects_size_and_keeps_all_content():
    text = "第一段内容。\n\n第二段内容，稍微长一些。\n\n第三段内容。"
    splitter = RecursiveCharacterTextSplitter(chunk_size=12, chunk_overlap=3)
    drafts = splitter.split(text)
    assert len(drafts) > 1
    for draft in drafts:
        assert 0 < len(draft.text) <= 12
        assert draft.metadata["splitter"] == "recursive"
    combined = "".join(draft.text for draft in drafts)
    for fragment in ("第一段内容", "第二段内容", "第三段内容"):
        assert fragment in combined


def test_recursive_prefers_paragraph_boundaries():
    text = "A" * 8 + "\n\n" + "B" * 8 + "\n\n" + "C" * 8
    drafts = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=0).split(text)
    assert [draft.text for draft in drafts] == ["A" * 8, "B" * 8, "C" * 8]


def test_recursive_overlap_repeats_tail():
    text = "第一句。第二句。第三句。第四句。第五句。第六句。"
    splitter = RecursiveCharacterTextSplitter(chunk_size=12, chunk_overlap=4)
    drafts = splitter.split(text)
    assert len(drafts) > 2
    assert all(len(draft.text) <= 12 for draft in drafts)
    for previous, current in zip(drafts, drafts[1:], strict=False):
        assert current.text.startswith(previous.text[-4:])


def test_recursive_short_and_empty():
    splitter = RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=2)
    assert [d.text for d in splitter.split("  short text  ")] == ["short text"]
    assert splitter.split("   ") == []


def test_recursive_invalid_config():
    with pytest.raises(ValueError):
        RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=10)


def test_sentence_splitter_packs_complete_sentences():
    text = "第一句。第二句。第三句。第四句。"
    drafts = SentenceSplitter(max_chars=12).split(text)
    assert all(draft.text.endswith("。") for draft in drafts)
    assert all(len(draft.text) <= 12 for draft in drafts)
    assert "".join(draft.text for draft in drafts) == text


def test_sentence_splitter_hard_splits_long_sentence():
    text = "这是一个没有任何标点符号而且特别特别长的句子" * 2
    drafts = SentenceSplitter(max_chars=20).split(text)
    assert len(drafts) >= 3
    assert all(len(draft.text) <= 20 for draft in drafts)
    assert "".join(draft.text for draft in drafts) == text


def test_sentence_splitter_empty():
    assert SentenceSplitter().split("  ") == []
