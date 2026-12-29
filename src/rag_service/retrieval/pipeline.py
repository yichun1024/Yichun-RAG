"""Composable RAG pipeline presets and query planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ChatMessage
from rag_service.retrieval.rewrite import QueryRewriteService


@dataclass(frozen=True)
class PipelinePreset:
    name: str
    description: str
    rewrite: bool = False
    multi_query: bool = False
    step_back: bool = False
    decompose: bool = False
    hybrid: bool = False
    rewrite_with_history: bool = False
    multimodal: bool = False

    def needs_rewrite(self, has_history: bool) -> bool:
        return self.rewrite or (self.rewrite_with_history and has_history)


PRESETS: dict[str, PipelinePreset] = {
    "naive": PipelinePreset("naive", "vector retrieval only"),
    "rewrite": PipelinePreset("rewrite", "history-aware query rewrite", rewrite=True),
    "multi_query": PipelinePreset(
        "multi_query", "rewrite + diversified queries fused by score", rewrite=True, multi_query=True
    ),
    "step_back": PipelinePreset("step_back", "original + abstracted question retrieval", rewrite=True, step_back=True),
    "decompose": PipelinePreset("decompose", "decompose into independent sub-queries", rewrite=True, decompose=True),
    "hybrid": PipelinePreset("hybrid", "vector + keyword hybrid retrieval", hybrid=True, rewrite_with_history=True),
    "advanced": PipelinePreset(
        "advanced", "rewrite + multi-query + hybrid retrieval", rewrite=True, multi_query=True, hybrid=True
    ),
    "multimodal": PipelinePreset(
        "multimodal",
        "rewrite + hybrid retrieval with image-aware prompting",
        rewrite=True,
        hybrid=True,
        multimodal=True,
    ),
}


def get_preset(name: str) -> PipelinePreset:
    preset = PRESETS.get(name.strip().lower())
    if preset is None:
        raise BadRequestError(f"Unknown chat mode: {name}", details={"supported": list(PRESETS)})
    return preset


class QueryPlanner:
    def __init__(self, rewriter: QueryRewriteService) -> None:
        self.rewriter = rewriter

    async def plan(
        self,
        question: str,
        *,
        preset: PipelinePreset,
        history: Sequence[ChatMessage] | None,
    ) -> tuple[str, list[str], bool]:
        effective = question.strip()
        if preset.needs_rewrite(bool(history)):
            effective = await self.rewriter.rewrite_standalone(effective, history)
        queries = [effective]
        if preset.decompose:
            queries = await self.rewriter.decompose(effective)
        elif preset.multi_query:
            queries = await self.rewriter.multi_query(effective)
        elif preset.step_back:
            back = await self.rewriter.step_back(effective)
            if back and back != effective:
                queries = [effective, back]
        queries = list(dict.fromkeys(query.strip() for query in queries if query and query.strip())) or [effective]
        return effective, queries, preset.hybrid
