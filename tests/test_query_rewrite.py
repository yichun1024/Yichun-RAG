from rag_service.domain.models import ChatMessage
from rag_service.retrieval.rewrite import QueryRewriteService
from tests.fakes import FakeChatModel

HISTORY = [
    ChatMessage(role="user", content="年假有几天？"),
    ChatMessage(role="assistant", content="入职满一年有 5 天年假。"),
]


async def test_rewrite_without_history_returns_original_without_calling_llm():
    chat = FakeChatModel(answer="不该被使用")
    rewritten = await QueryRewriteService(chat).rewrite_standalone("  年假怎么申请  ", None)
    assert rewritten == "年假怎么申请"
    assert chat.calls == []


async def test_rewrite_with_history_uses_prompt_and_cleans_output():
    chat = FakeChatModel(answer="改写后的独立问题：入职满一年的员工年假有几天？")
    rewritten = await QueryRewriteService(chat).rewrite_standalone("那它有几天？", HISTORY)
    assert rewritten == "入职满一年的员工年假有几天？"
    prompt = chat.calls[0]["messages"][0].content
    assert "用户：年假有几天？" in prompt
    assert "助手：入职满一年有 5 天年假。" in prompt
    assert "那它有几天？" in prompt


async def test_rewrite_falls_back_on_llm_error():
    class BrokenChat:
        async def chat(self, *args, **kwargs):
            raise RuntimeError("upstream down")

    rewritten = await QueryRewriteService(BrokenChat()).rewrite_standalone("原问题", HISTORY)
    assert rewritten == "原问题"
