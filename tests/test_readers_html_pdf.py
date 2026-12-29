import pymupdf

from rag_service.ingestion.readers import default_registry


def make_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def test_html_reader_removes_scripts_and_keeps_text():
    html = """
    <html><head><title>产品手册</title><meta name="description" content="手册简介">
    <style>.x{color:red}</style><script>alert('x')</script></head>
    <body><h1>使用说明</h1><p>第一段内容。</p><p>Second   paragraph</p></body></html>
    """
    docs = default_registry().read(html.encode("utf-8"), "manual.html")
    assert len(docs) == 1
    assert "使用说明" in docs[0].text
    assert "第一段内容。" in docs[0].text
    assert "alert" not in docs[0].text
    assert "color:red" not in docs[0].text
    assert docs[0].metadata["title"] == "产品手册"
    assert docs[0].metadata["description"] == "手册简介"


def test_pdf_reader_returns_one_document_per_page():
    data = make_pdf(["First page content", "Second page content"])
    docs = default_registry().read(data, "sample.pdf")
    assert len(docs) == 2
    assert docs[0].metadata["page"] == 1
    assert docs[1].metadata["page"] == 2
    assert docs[0].metadata["total_pages"] == 2
    assert "First page" in docs[0].text
    assert "Second page" in docs[1].text
    assert docs[0].metadata["file_type"] == "pdf"
