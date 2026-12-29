from rag_service.retrieval.rewrite import QueryRewriteService
from tests.fakes import ScriptedChatModel


async def test_step_back_cleans_prefix_and_sends_prompt():
    chat = ScriptedChatModel(["后退问题：企业差旅管理的核心原则是什么？"])
    result = await QueryRewriteService(chat).step_back("出差住宿能报销多少钱？")
    assert result == "企业差旅管理的核心原则是什么？"
    prompt = chat.calls[0]["messages"][0].content
    assert "后退一步" in prompt
    assert "出差住宿能报销多少钱？" in prompt


async def test_step_back_falls_back_on_empty_output():
    chat = ScriptedChatModel(["   "])
    assert await QueryRewriteService(chat).step_back("原问题") == "原问题"


async def test_step_back_falls_back_on_error():
    class BrokenChat:
        async def chat(self, *args, **kwargs):
            raise TimeoutError("timeout")

    assert await QueryRewriteService(BrokenChat()).step_back("原问题") == "原问题"
