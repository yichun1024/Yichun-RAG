from rag_service.ingestion.splitters.markdown_header import MarkdownHeaderTextSplitter

SAMPLE = """# 第一章 概述
概述正文。

## 1.1 背景
背景正文。

### 1.1.1 细节
细节正文。

## 1.2 目标
目标正文。

# 第二章 方案
方案正文。
"""


def test_markdown_split_by_headers_with_breadcrumbs():
    drafts = MarkdownHeaderTextSplitter().split(SAMPLE)
    assert len(drafts) == 5
    assert drafts[0].metadata["heading_path"] == "h1: 第一章 概述"
    assert drafts[1].metadata["headers"] == {"h1": "第一章 概述", "h2": "1.1 背景"}
    assert drafts[2].metadata["heading_path"] == "h1: 第一章 概述 > h2: 1.1 背景 > h3: 1.1.1 细节"
    assert drafts[3].metadata["headers"] == {"h1": "第一章 概述", "h2": "1.2 目标"}
    assert drafts[4].metadata["heading_path"] == "h1: 第二章 方案"
    assert drafts[4].metadata["heading"] == "第二章 方案"
    assert "# 第一章 概述" in drafts[0].text
    assert [draft.index for draft in drafts] == list(range(5))


def test_strip_headers_removes_heading_lines():
    drafts = MarkdownHeaderTextSplitter(strip_headers=True).split("# 标题\n正文内容\n## 小节\n小节内容")
    assert drafts[0].text == "正文内容"
    assert drafts[1].text == "小节内容"
    assert drafts[1].metadata["headers"] == {"h1": "标题", "h2": "小节"}


def test_headings_inside_code_fence_are_ignored():
    text = "# 标题\n```python\n# 注释不是标题\nprint('x')\n```\n结尾"
    drafts = MarkdownHeaderTextSplitter().split(text)
    assert len(drafts) == 1
    assert "# 注释不是标题" in drafts[0].text


def test_markdown_without_headers_returns_single_chunk():
    drafts = MarkdownHeaderTextSplitter().split("只有正文。\n第二行。")
    assert len(drafts) == 1
    assert drafts[0].metadata["headers"] == {}
    assert drafts[0].metadata["heading_path"] == ""


def test_return_each_line_mode():
    drafts = MarkdownHeaderTextSplitter(return_each_line=True).split("# 标题\n第一行\n第二行")
    assert [draft.text for draft in drafts] == ["# 标题", "第一行", "第二行"]
    assert all(d.metadata["heading_path"] == "h1: 标题" for d in drafts)
