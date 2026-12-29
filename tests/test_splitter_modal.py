from rag_service.ingestion.splitters.modal import ModalTextSplitter


def test_image_tags_stay_intact():
    tag = '<image src="https://cdn.example.com/a.png" description="架构图"></image>'
    text = "前文介绍系统的整体结构。" * 4 + tag + "后文解释各模块的职责。" * 4
    splitter = ModalTextSplitter(chunk_size=40, overlap=8)
    drafts = splitter.split(text, {"file_name": "design.md"})
    assert len(drafts) >= 2
    containing = [draft for draft in drafts if "<image" in draft.text]
    assert len(containing) == 1
    assert tag in containing[0].text
    assert containing[0].metadata["images"] == ["https://cdn.example.com/a.png"]
    for draft in drafts:
        assert draft.metadata["splitter"] == "modal"
        if "<image" in draft.text:
            assert draft.text.count("<image") == draft.text.count("</image>")
        else:
            assert len(draft.text) <= 40
    joined = "".join(draft.text for draft in drafts)
    assert "前文介绍" in joined and "后文解释" in joined


def test_self_closing_image_tag_and_multiple_images():
    text = (
        "开头文字。" * 6
        + '<image src="a.png" description="图A" />'
        + "中间段落内容。" * 6
        + '<image src="b.png" description="图B"></image>'
        + "结尾文字。" * 6
    )
    drafts = ModalTextSplitter(chunk_size=30, overlap=5).split(text)
    all_text = "".join(draft.text for draft in drafts)
    assert '<image src="a.png" description="图A" />' in all_text
    assert '<image src="b.png" description="图B"></image>' in all_text
    images = [src for draft in drafts for src in draft.metadata["images"]]
    assert images == ["a.png", "b.png"]


def test_text_only_modal_splitter_matches_size_budget():
    text = "这是一个没有图片的段落，用来验证纯文本分块。" * 5
    drafts = ModalTextSplitter(chunk_size=36, overlap=6).split(text)
    assert len(drafts) > 1
    assert all(len(draft.text) <= 36 for draft in drafts)
    assert all(draft.metadata["images"] == [] for draft in drafts)


def test_modal_splitter_empty():
    assert ModalTextSplitter().split("   ") == []
