from rag_service.retrieval.rewrite import QueryRewriteService, parse_json_list
from tests.fakes import ScriptedChatModel


def test_parse_json_list_handles_plain_and_fenced_output():
    assert parse_json_list('["问题A", "问题B"]') == ["问题A", "问题B"]
    fenced = '```json\n["问题A", " 问题B ", "", 123]\n```'
    assert parse_json_list(fenced) == ["问题A", "问题B", "123"]
    assert parse_json_list('前缀 ["X","Y"] 后缀') == ["X", "Y"]
    assert parse_json_list("not json", fallback=["原始问题"]) == ["原始问题"]
    assert parse_json_list("", fallback=["原始问题"]) == ["原始问题"]
    assert parse_json_list("[]", fallback=["原始问题"]) == ["原始问题"]


async def test_decompose_returns_subqueries():
    chat = ScriptedChatModel(['```json\n["年假天数", "年假申请流程", "年假审批人"]\n```'])
    queries = await QueryRewriteService(chat).decompose("年假怎么请，有几天，找谁批？")
    assert queries == ["年假天数", "年假申请流程", "年假审批人"]
    assert "分解为一系列相互独立" in chat.calls[0]["messages"][0].content


async def test_decompose_falls_back_on_invalid_json():
    chat = ScriptedChatModel(["抱歉，我无法处理"])
    queries = await QueryRewriteService(chat).decompose("原始问题")
    assert queries == ["原始问题"]


async def test_diversify_returns_deduped_variants_excluding_original():
    chat = ScriptedChatModel(['["年假怎么申请", "年假如何申请", "年假怎么申请", "年假申请流程"]'])
    queries = await QueryRewriteService(chat).diversify("年假申请流程", count=3)
    assert queries == ["年假怎么申请", "年假如何申请"]
    assert "年假申请流程" not in queries
    assert "生成 3 个" in chat.calls[0]["messages"][0].content


async def test_multi_query_includes_original_first():
    chat = ScriptedChatModel(['["变体1", "变体2", "变体3"]'])
    queries = await QueryRewriteService(chat).multi_query("原始问题", count=3)
    assert queries == ["原始问题", "变体1", "变体2", "变体3"]


async def test_diversify_fallback_on_malformed_output():
    chat = ScriptedChatModel(["没有任何数组"])
    assert await QueryRewriteService(chat).diversify("问题") == []
