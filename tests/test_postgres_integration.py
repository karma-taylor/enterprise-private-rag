"""Live PostgreSQL (pgvector + Pre-filter ACL) & Redis integration test.

Run against Docker Compose services:
    TEST_POSTGRES_URL=postgresql://rag_user:rag_password@localhost:5433/enterprise_rag \
    TEST_REDIS_URL=redis://localhost:6380/0 \
    pytest tests/test_postgres_integration.py -v
"""
from __future__ import annotations

from datetime import date
from io import BytesIO
import os
from pathlib import Path
from uuid import uuid4

from docx import Document
import pytest

from app.domain import AccessMetadata
from app.gateway import DeterministicHashEmbedder, LexicalFallbackReranker
from app.queue import RedisIngestQueue, RedisSecurityState
from app.retrieval import HybridRetriever
from app.services import IngestionService
from app.storage.postgres import PostgresStore


PG_URL = os.getenv("TEST_POSTGRES_URL", "")
REDIS_URL = os.getenv("TEST_REDIS_URL", "")


@pytest.mark.skipif(not PG_URL, reason="Set TEST_POSTGRES_URL to run live PostgreSQL+pgvector integration tests")
def test_postgres_pgvector_prefilter_acl_and_redis_queue(tmp_path: Path) -> None:
    store = PostgresStore(PG_URL, embedding_dim=1024)
    embedder = DeterministicHashEmbedder(dim=1024)
    reranker = LexicalFallbackReranker()
    tag = uuid4().hex[:8]

    def make_docx(text: str) -> bytes:
        doc = Document()
        doc.add_paragraph(text)
        buf = BytesIO()
        doc.save(buf)
        return buf.getvalue()

    ingest = IngestionService(store, embedder, tmp_path / "pg_sources")
    r_secret = ingest.submit_document(
        filename=f"sec_{tag}.docx",
        payload=make_docx(f"机密标号{tag}：高管专项津贴为每年50万元，仅限财务内控部可见。"),
        policy_id=f"PG-SEC-{tag}",
        policy_name=f"财务机密制度-{tag}",
        effective_date=date(2026, 1, 1),
        access=AccessMetadata(eligible_departments=["财务内控部"]),
    )
    r_pub = ingest.submit_document(
        filename=f"pub_{tag}.docx",
        payload=make_docx(f"公开标号{tag}：工程现场津贴为每日150元，全体员工适用。"),
        policy_id=f"PG-PUB-{tag}",
        policy_name=f"公开津贴制度-{tag}",
        effective_date=date(2026, 1, 1),
        access=AccessMetadata(),
    )

    try:
        retriever = HybridRetriever(
            store=store,
            embedder=embedder,
            reranker=reranker,
            mode="hybrid",
            reranker_min_score=0.05,
        )
        # Engineering staff querying with secret tag only sees public doc via SQL Pre-filter ACL
        eng_chunks, _, trace = retriever.search(f"标号{tag} 津贴标准是多少？", {"department": "工程管理部"})
        assert all(c.policy_id != f"PG-SEC-{tag}" for c in eng_chunks)
        assert any(c.policy_id == f"PG-PUB-{tag}" for c in eng_chunks)
        assert trace.acl_strategy == "pre_filter"

        # Finance manager sees the finance secret doc
        fin_chunks, _, _ = retriever.search(f"机密标号{tag} 高管专项津贴", {"department": "财务内控部"})
        assert any(c.policy_id == f"PG-SEC-{tag}" for c in fin_chunks)
    finally:
        store.delete_document(r_secret["document_id"])
        store.delete_document(r_pub["document_id"])

    if REDIS_URL:
        rsec = RedisSecurityState(REDIS_URL)
        jti = f"test-jti-{tag}"
        assert rsec.is_jti_revoked(jti) is False
        rsec.revoke_jti(jti, ttl_seconds=30)
        assert rsec.is_jti_revoked(jti) is True

        rqueue = RedisIngestQueue(REDIS_URL)
        rqueue.enqueue({"job_id": f"job-{tag}", "document_id": f"doc-{tag}"})
        popped = rqueue.pop(timeout_seconds=2)
        assert popped == {"job_id": f"job-{tag}", "document_id": f"doc-{tag}"}
