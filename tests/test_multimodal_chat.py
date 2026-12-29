from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.generation.prompts import build_messages, render_image_tags
from rag_service.generation.rag import RagService
from rag_service.main import create_app
from tests.fakes import ScriptedChatModel
from tests.helpers import fake_container


def test_render_image_tags_variants():
    raw = (
        '前文 <image src="https://cdn.example.com/a.png" description="系统架构图"></image> 后文'
        ' <image src="https://cdn.example.com/b.png" description="流程图 &amp; 说明" />'
    )
    rendered = render_image_tags(raw)
    assert "![系统架构图](https://cdn.example.com/a.png)" in rendered
    assert "![流程图 & 说明](https://cdn.example.com/b.png)" in rendered
    assert "<image" not in rendered
    assert render_image_tags("没有图片的文本") == "没有图片的文本"
    assert render_image_tags('<image description="缺少地址"></image>') == '<image description="缺少地址"></image>'


def test_build_messages_multimodal_only_when_enabled():
    tag = '<image src="https://cdn.example.com/a.png" description="系统架构图"></image>'
    context = f"[1] 来源：design.md\n架构说明 {tag}"
    normal = build_messages("系统架构是什么", context)
    assert tag in normal[-1].content
    assert "Markdown 图片" not in normal[0].content

    multimodal = build_messages("系统架构是什么", context, multimodal=True)
    assert "<image" not in multimodal[-1].content
    assert "![系统架构图](https://cdn.example.com/a.png)" in multimodal[-1].content
    assert "Markdown 图片语法" in multimodal[0].content
    assert "Markdown 图片链接" in multimodal[-1].content


async def test_rag_service_multimodal_mode_transforms_context():
    from rag_service.domain.models import ScoredChunk

    class Retriever:
        async def retrieve(self, query, *, top_k=5, threshold=0.0, filters=None):
            return [
                ScoredChunk(
                    id="c1",
                    document_id="d1",
                    chunk_index=0,
                    text='架构图如下：<image src="https://cdn.example.com/a.png" description="系统架构图"></image>',
                    score=0.9,
                    metadata={"file_name": "design.md"},
                )
            ]

    chat = ScriptedChatModel(["架构说明 ![系统架构图](https://cdn.example.com/a.png)"])
    service = RagService(retriever=Retriever(), chat_model=chat)
    result = await service.answer("系统架构是什么", mode="multimodal")
    assert result.mode == "multimodal"
    assert "![系统架构图](https://cdn.example.com/a.png)" in chat.calls[0]["messages"][-1].content
    assert "<image" not in chat.calls[0]["messages"][-1].content
    assert result.sources[0].file_name == "design.md"


def test_multimodal_chat_over_http():
    container = fake_container(Settings(rag_threshold=0.0), with_chat=True, with_keyword=True)
    content = (
        "系统架构说明：服务分为接入层、检索层和存储层。"
        '<image src="https://cdn.example.com/a.png" description="系统架构图"></image>'
    ).encode()
    with TestClient(create_app(container.settings, container=container)) as client:
        uploaded = client.post("/api/v1/documents", files={"file": ("design.txt", content, "text/plain")})
        assert uploaded.status_code == 200
        response = client.post(
            "/api/v1/chat",
            json={"question": "系统架构图展示了什么", "mode": "multimodal", "threshold": 0.0, "top_k": 2},
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["mode"] == "multimodal"
    assert data["sources"]
