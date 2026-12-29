import pytest

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ScoredChunk
from rag_service.generation.rag import SUPPORTED_MODES, RagService
from rag_service.retrieval.pipeline import PRESETS, QueryPlanner, get_preset
from rag_service.retrieval.rewrite import QueryRewriteService
from tests.fakes import ScriptedChatModel


class Recorder:
    def __init__(self, label: str):
        self.label = label
        self.calls: list[tuple[str, int]] = []

    async def retrieve(self, query, *, top_k=5, threshold=0.0, filters=None):
        self.calls.append((query, top_k))
        return [
            ScoredChunk(
                id=f"{self.label}-{query}",
                document_id="d",
                chunk_index=0,
                text=f"{self.label} 结果：{query}",
                score=0.8,
                metadata={"file_name": "doc.md"},
            )
        ]


def test_presets_are_registered_and_validate():
    assert "advanced" in PRESETS
    assert "multimodal" in SUPPORTED_MODES
    preset = get_preset("ADVANCED")
    assert preset.multi_query and preset.hybrid
    assert get_preset("hybrid").needs_rewrite(True) is True
    assert get_preset("hybrid").needs_rewrite(False) is False
    assert get_preset("naive").needs_rewrite(True) is False
    with pytest.raises(BadRequestError) as exc_info:
        get_preset("unknown")
    assert "advanced" in exc_info.value.details["supported"]


async def test_planner_builds_queries_for_multi_query():
    chat = ScriptedChatModel(['["变体A", "变体B"]'])
    planner = QueryPlanner(QueryRewriteService(chat))
    effective, queries, use_hybrid = await planner.plan("原始问题", preset=get_preset("advanced"), history=None)
    assert effective == "原始问题"
    assert queries == ["原始问题", "变体A", "变体B"]
    assert use_hybrid is True


async def test_advanced_preset_uses_hybrid_retriever_and_multi_query():
    base = Recorder("base")
    hybrid = Recorder("hybrid")
    chat = ScriptedChatModel(['["变体A", "变体B"]', "综合回答 [1]"])
    service = RagService(retriever=base, hybrid_retriever=hybrid, chat_model=chat, top_k=3)
    result = await service.answer("原始问题", mode="advanced")
    assert [query for query, _ in hybrid.calls] == ["原始问题", "变体A", "变体B"]
    assert base.calls == []
    assert result.mode == "advanced"
    assert len(result.sources) == 3


async def test_multimodal_preset_is_accepted():
    base = Recorder("base")
    hybrid = Recorder("hybrid")
    chat = ScriptedChatModel(["回答 [1]"])
    service = RagService(retriever=base, hybrid_retriever=hybrid, chat_model=chat)
    result = await service.answer("介绍一下图里的架构", mode="multimodal")
    assert result.mode == "multimodal"
    assert hybrid.calls
