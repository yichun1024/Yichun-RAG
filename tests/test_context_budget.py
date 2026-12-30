"""Context assembly tests: overlap dedupe and sentence-boundary truncation."""

from rag_service.domain.models import ScoredChunk
from rag_service.generation.prompts import build_context


def chunk(document_id: str, index: int, text: str, file_name: str = "policy.md") -> ScoredChunk:
    return ScoredChunk(
        id=f"{document_id}-{index}",
        document_id=document_id,
        chunk_index=index,
        text=text,
        score=0.9,
        metadata={"file_name": file_name},
    )


def test_overlapping_prefix_between_adjacent_chunks_is_removed():
    overlap = "住宿标准为每晚六百元，超支部分自理。"
    first = chunk("d1", 0, "差旅报销需要提供发票。" + overlap)
    second = chunk("d1", 1, overlap + "交通费凭票实报实销。")
    context, sources = build_context([first, second], max_chars=500)
    assert context.count(overlap) == 1
    assert "[1] 来源：policy.md" in context
    assert "[2] 来源：policy.md" in context
    assert "交通费凭票实报实销。" in context
    assert [source.index for source in sources] == [1, 2]
    assert sources[1].chunk_id == "d1-1"


def test_fully_duplicated_chunk_is_skipped_and_numbering_stays_contiguous():
    text = "重复出现的段落内容，用于验证去重逻辑。"
    chunks = [chunk("d1", 0, text), chunk("d1", 1, text), chunk("d1", 2, "全新的补充说明。")]
    context, sources = build_context(chunks, max_chars=500)
    assert context.count(text) == 1
    assert "[2] 来源" in context
    assert "[3]" not in context
    assert [source.index for source in sources] == [1, 2]
    assert sources[1].chunk_id == "d1-2"


def test_short_common_prefix_is_not_treated_as_overlap():
    first = chunk("d1", 0, "根据《员工手册》规定，")
    second = chunk("d1", 1, "根据《员工手册》规定，年假为五天。")
    context, sources = build_context([first, second], max_chars=500)
    assert context.count("根据《员工手册》规定，") == 2
    assert len(sources) == 2


def test_duplicate_across_documents_is_preserved():
    text = "两个不同文档中相同的内容不应被互相去重。"
    context, sources = build_context([chunk("d1", 0, text), chunk("d2", 0, text)], max_chars=500)
    assert context.count(text) == 2
    assert len(sources) == 2


def test_truncation_prefers_sentence_boundary_within_budget():
    text = "第一句话结束。第二句话也很长需要被截断。第三句话不应出现。"
    context, sources = build_context([chunk("d1", 0, text)], max_chars=40)
    body = context.split("\n", 1)[1]
    assert len(context) <= 40
    assert body == "第一句话结束。第二句话也很长需要被截断。"
    assert "第三句话" not in body
    assert len(sources) == 1
    assert sources[0].snippet == text[:160]


def test_truncation_falls_back_to_hard_cut_without_sentence_boundary():
    text = "没有标点" * 30
    context, sources = build_context([chunk("d1", 0, text)], max_chars=30)
    body = context.split("\n", 1)[1]
    assert len(context) <= 30
    assert len(body) > 0
    assert len(sources) == 1
