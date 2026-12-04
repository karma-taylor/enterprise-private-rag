from __future__ import annotations

from datetime import date
from pathlib import Path

from docx import Document

from app.domain import AccessMetadata
from app.gateway import DeterministicHashEmbedder, LexicalFallbackReranker
from app.retrieval import DomainSchema, HybridRetriever
from app.services import IngestionService
from app.storage.memory_sqlite import SQLiteStore


def _make_docx_bytes(tmp_path: Path, name: str, paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    doc.add_heading(name, level=1)
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for ri, row in enumerate(table_rows):
            for ci, val in enumerate(row):
                tbl.cell(ri, ci).text = val
    out = tmp_path / f"{name}.docx"
    doc.save(out)
    return out.read_bytes()


def test_hybrid_threshold_not_wiped_by_dense_min_score(tmp_path: Path) -> None:
    """Regression test: Hybrid RRF scores (<= 1/61 ≈ 0.0164) must NEVER be filtered by dense_min_score=0.35."""
    store = SQLiteStore(tmp_path / "test.db")
    embedder = DeterministicHashEmbedder(dim=128)
    reranker = LexicalFallbackReranker()
    ingest = IngestionService(store, embedder, tmp_path / "sources")

    payload = _make_docx_bytes(
        tmp_path,
        "policy_a",
        ["第十八条 核准文件自印发之日起有效期为2年，有效期届满30个工作日前可申请延期1年。"],
    )
    ingest.submit_document(
        filename="policy_a.docx",
        payload=payload,
        policy_id="POL-01",
        policy_name="投资核准指引",
        effective_date=date(2025, 1, 1),
    )

    retriever = HybridRetriever(
        store=store,
        embedder=embedder,
        reranker=reranker,
        mode="hybrid",
        dense_min_score=0.35,
        reranker_min_score=0.15,
    )
    chunks, hits, trace = retriever.search("第十八条 核准文件有效期几年？", {"department": "工程部"})
    assert len(chunks) == 1
    assert hits[0].stage == "rerank"
    assert hits[0].rrf_score is not None and hits[0].rrf_score < 0.05
    assert hits[0].score >= 0.15
    assert trace.threshold_applied["type"] == "reranker_probability"


def test_prefilter_acl_prevents_crowding_out_and_leakage(tmp_path: Path) -> None:
    """High-overlap executive docs must not crowd out an employee's authorized doc under pre_filter ACL."""
    store = SQLiteStore(tmp_path / "acl.db")
    embedder = DeterministicHashEmbedder(dim=128)
    reranker = LexicalFallbackReranker()
    ingest = IngestionService(store, embedder, tmp_path / "sources")

    # Insert 5 restricted executive documents matching "高管项目激励奖金比例"
    for i in range(1, 6):
        ingest.submit_document(
            filename=f"board_{i}.docx",
            payload=_make_docx_bytes(
                tmp_path,
                f"board_{i}",
                [f"绝密方案{i}：项目激励奖金分配比例按净利润9.{i}%提取，项目激励考核系数为3倍，仅限董事会办公室。"],
            ),
            policy_id=f"BOARD-{i}",
            policy_name=f"董事会项目激励方案{i}",
            effective_date=date(2026, 1, 1),
            access=AccessMetadata(eligible_departments=["董事会办公室"]),
        )

    # Insert 1 public staff incentive doc
    ingest.submit_document(
        filename="staff_inc.docx",
        payload=_make_docx_bytes(
            tmp_path,
            "staff_inc",
            ["普通员工里程碑奖励细则：项目达标后团队奖励上限为月薪总额的25%。"],
        ),
        policy_id="STAFF-INC",
        policy_name="普通员工项目激励细则",
        effective_date=date(2026, 1, 1),
        access=AccessMetadata(),
    )

    retriever = HybridRetriever(
        store=store,
        embedder=embedder,
        reranker=reranker,
        mode="hybrid",
        dense_min_score=0.05,
        reranker_min_score=0.05,
    )
    eng_profile = {"department": "工程管理部"}

    # Under post_filter dense with tight fetch window, executive docs dominate dense candidates
    post_chunks, _, post_trace = retriever.search(
        "项目激励奖金分配比例", eng_profile, top_k=2, mode="dense", acl_strategy="post_filter", use_reranker=False
    )
    assert all(c.policy_id != "BOARD-1" for c in post_chunks)
    assert post_trace.acl_strategy == "post_filter"

    # Under pre_filter hybrid, executive docs are excluded BEFORE recall — staff doc is #1 with zero leakage
    pre_chunks, _, pre_trace = retriever.search(
        "项目激励奖金分配比例", eng_profile, top_k=2, mode="hybrid", acl_strategy="pre_filter"
    )
    assert len(pre_chunks) == 1
    assert pre_chunks[0].policy_id == "STAFF-INC"
    assert pre_trace.acl_visible_chunks == 1
    assert pre_trace.total_corpus_chunks == 6


def test_table_closure_and_domain_schema_plugin(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "tbl.db")
    embedder = DeterministicHashEmbedder(dim=128)
    reranker = LexicalFallbackReranker()
    ingest = IngestionService(store, embedder, tmp_path / "sources")

    payload = _make_docx_bytes(
        tmp_path,
        "travel",
        ["出差住宿标准见下表。"],
        table_rows=[
            ["城市等级", "住宿限额(元/晚)", "伙食补助(元/天)"],
            ["一线城市", "650", "120"],
            ["偏远现场", "320", "150"],
        ],
    )
    ingest.submit_document(
        filename="travel.docx",
        payload=payload,
        policy_id="TRV-01",
        policy_name="差旅报销标准",
        effective_date=date(2026, 1, 1),
    )

    schema_file = tmp_path / "schema.yaml"
    schema_file.write_text(
        "schema_name: test_travel\nquery_aliases:\n  住酒店上限: 住宿限额\n",
        encoding="utf-8",
    )
    schema = DomainSchema.from_yaml(schema_file)
    retriever = HybridRetriever(
        store=store,
        embedder=embedder,
        reranker=reranker,
        mode="hybrid",
        reranker_min_score=0.05,
        enable_table_closure=True,
        domain_schema=schema,
    )

    # Add a second DOCX with identical table_id ("DOCX-T01") to verify closure stays scoped to same document
    payload2 = _make_docx_bytes(
        tmp_path,
        "other_table",
        ["其他文档表格。"],
        table_rows=[
            ["设备型号", "功率(kW)"],
            ["INV-500", "500"],
        ],
    )
    ingest.submit_document(
        filename="other_table.docx",
        payload=payload2,
        policy_id="OTH-01",
        policy_name="设备参数表",
        effective_date=date(2026, 1, 1),
    )

    chunks, hits, trace = retriever.search("一线城市住酒店上限是多少？", {"department": "研发部"}, top_k=1)
    assert any("住宿限额" in v for v in trace.query_variants)
    assert chunks[0].chunk_type == "table_row"
    assert "650" in chunks[0].text
    # Table closure appends paired SAME-DOCUMENT table_header without displacing primary row
    assert len(trace.closure_added_ids) == 1
    header_chunks = [c for c in chunks if c.chunk_type == "table_header"]
    assert len(header_chunks) == 1
    assert header_chunks[0].document_id == chunks[0].document_id
    assert header_chunks[0].table_id == chunks[0].table_id
    assert any(h.is_closure for h in hits)
