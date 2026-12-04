from __future__ import annotations

from io import BytesIO
import hashlib

from docx import Document

from app.chunking import build_chunks_with_citations
from app.parsers import parse_document


def test_docx_table_row_level_provenance_is_citable() -> None:
    doc = Document()
    doc.add_heading("第一章 审批权限", level=1)
    doc.add_paragraph("采购必须遵循如下限额表。")
    tbl = doc.add_table(rows=3, cols=3)
    rows = [
        ["类别", "代码", "门槛(万元)"],
        ["施工分包", "PROC-01", "400"],
        ["设备采购", "PROC-02", "200"],
    ]
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            tbl.cell(ri, ci).text = val

    buf = BytesIO()
    doc.save(buf)
    payload = buf.getvalue()
    sha = hashlib.sha256(payload).hexdigest()

    units = parse_document("bidding.docx", payload)
    assert [u.kind for u in units] == ["paragraph", "table_header", "table_row", "table_row"]
    assert all(u.citable for u in units)
    assert units[2].cells == {"类别": "施工分包", "代码": "PROC-01", "门槛(万元)": "400"}
    assert units[2].table_id == units[1].table_id == "DOCX-T01"
    assert units[2].row_index == 1

    chunks = build_chunks_with_citations(units, source_sha256=sha, doc_prefix="BID")
    assert len(chunks) == 4
    row_chunk = chunks[2]
    assert row_chunk.chunk_type == "table_row"
    assert len(row_chunk.citation_units) == 1
    cu = row_chunk.citation_units[0]
    assert cu.kind == "table_row"
    assert cu.table_id == "DOCX-T01"
    assert cu.row_index == 1
    assert cu.content_sha256 == hashlib.sha256(cu.text.encode("utf-8")).hexdigest()
    assert cu.source_sha256 == sha


def test_oversized_paragraph_splits_cleanly_with_valid_citations() -> None:
    doc = Document()
    doc.add_paragraph("条款内容：" + "甲乙双方应当严格履行合同约定的质量与安全义务。" * 35)
    buf = BytesIO()
    doc.save(buf)
    payload = buf.getvalue()
    sha = hashlib.sha256(payload).hexdigest()

    units = parse_document("long.docx", payload)
    chunks = build_chunks_with_citations(units, source_sha256=sha, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3
    for c in chunks:
        assert len(c.text) <= 200
        assert len(c.citation_units) == 1
        assert c.citation_units[0].text == c.text
