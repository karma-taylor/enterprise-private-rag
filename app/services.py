"""Application Services: Async/Sync Ingestion with Versioning and Grounded QA Orchestration."""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from .chunking import build_chunks_with_citations
from .domain import AccessMetadata, LLMOutput
from .gateway import Embedder, GatewayError, LLMGateway
from .parsers import OCRProvider, parse_document
from .queue import IngestJobQueue
from .retrieval import HybridRetriever
from .storage.base import RepositoryStore
from .verifier import (
    SYSTEM_PROMPT,
    build_evidence_context,
    detect_version_conflict,
    is_prompt_injection,
    verify_llm_output,
)


class IngestionService:
    def __init__(
        self,
        store: RepositoryStore,
        embedder: Embedder,
        source_dir: Path,
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        queue: IngestJobQueue | None = None,
        async_enabled: bool = False,
        ocr_provider: OCRProvider | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.source_dir = Path(source_dir)
        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.queue = queue
        self.async_enabled = async_enabled
        self.ocr_provider = ocr_provider

    def _source_path(self, content_hash: str, filename: str) -> Path:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".docx", ".pdf"}:
            raise ValueError("仅支持 .docx 与 .pdf 原件")
        return self.source_dir / f"{content_hash}{suffix}"

    def submit_document(
        self,
        *,
        filename: str,
        payload: bytes,
        policy_id: str,
        policy_name: str,
        effective_date: date,
        access: AccessMetadata | None = None,
        supersede_older_versions: bool = False,
    ) -> dict[str, Any]:
        policy_id = policy_id.strip()
        policy_name = policy_name.strip()
        if not policy_id or not policy_name:
            raise ValueError("policy_id 与 policy_name 不能为空")
        if not payload:
            raise ValueError("上传文件内容为空")
        target_path = self._source_path(hashlib.sha256(payload).hexdigest(), filename)
        content_hash = hashlib.sha256(payload).hexdigest()

        existing = self.store.document_for_hash(content_hash)
        if existing:
            raise ValueError(f"相同原件内容已入库（document_id={existing.id}）")

        if not target_path.exists():
            target_path.write_bytes(payload)

        if supersede_older_versions:
            for old_doc in self.store.list_documents():
                if old_doc.policy_id == policy_id and old_doc.version_status == "active" and old_doc.effective_date < effective_date:
                    self.store.update_document_version_status(old_doc.id, "superseded")

        doc_id, job_id = self.store.create_document_placeholder(
            policy_id=policy_id,
            policy_name=policy_name,
            effective_date=effective_date,
            filename=filename,
            content_hash=content_hash,
            access=access or AccessMetadata(),
            index_status="queued",
            version_status="active",
        )

        if self.async_enabled and self.queue is not None:
            self.queue.enqueue({"job_id": job_id, "document_id": doc_id})
            return {
                "job_id": job_id,
                "document_id": doc_id,
                "status": "queued",
                "policy_id": policy_id,
                "policy_name": policy_name,
                "effective_date": effective_date.isoformat(),
                "chunk_count": 0,
            }

        # Synchronous execution path (for local single-process mode or tests)
        return self.process_job(job_id=job_id, document_id=doc_id)

    def process_job(self, *, job_id: str, document_id: str) -> dict[str, Any]:
        doc = self.store.get_document(document_id)
        if doc is None:
            raise ValueError(f"任务关联文档不存在：{document_id}")
        source_path = self._source_path(doc.content_hash, doc.filename)
        if not source_path.is_file():
            self.store.update_document_status(
                document_id, job_id=job_id, status="failed", error_message="原件文件缺失"
            )
            raise FileNotFoundError(f"原件文件缺失：{source_path}")

        try:
            self.store.update_document_status(document_id, job_id=job_id, status="parsing")
            payload = source_path.read_bytes()
            parsed_units = parse_document(doc.filename, payload, ocr_provider=self.ocr_provider)
            built_chunks = build_chunks_with_citations(
                parsed_units,
                source_sha256=doc.content_hash,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                doc_prefix=document_id[:8].upper(),
            )
            self.store.update_document_status(document_id, job_id=job_id, status="indexing")
            embed_texts = [
                f"{doc.policy_name}\n{c.section}\n{' | '.join(c.table_headers)}\n{c.text}" if c.table_headers else f"{doc.policy_name}\n{c.section}\n{c.text}"
                for c in built_chunks
            ]
            vectors = self.embedder.encode(embed_texts)
            records = self.store.replace_document_chunks(document_id, built_chunks, vectors)
            self.store.update_document_status(
                document_id,
                job_id=job_id,
                status="indexed",
                chunk_count=len(records),
                error_message=None,
            )
            return {
                "job_id": job_id,
                "document_id": document_id,
                "status": "indexed",
                "policy_id": doc.policy_id,
                "policy_name": doc.policy_name,
                "effective_date": doc.effective_date.isoformat(),
                "chunk_count": len(records),
            }
        except Exception as exc:
            self.store.update_document_status(
                document_id,
                job_id=job_id,
                status="failed",
                error_message=str(exc)[:500],
            )
            raise


class QuestionService:
    def __init__(
        self,
        store: RepositoryStore,
        retriever: HybridRetriever,
        llm: LLMGateway,
        *,
        query_max_characters: int = 2000,
    ):
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.query_max_characters = query_max_characters

    def ask(
        self,
        question: str,
        profile: dict[str, Any],
        *,
        actor_id: str = "",
        actor_role: str = "",
        source_ip: str = "",
        include_trace: bool = False,
        include_superseded: bool = False,
    ) -> dict[str, Any]:
        started = perf_counter()
        request_id = str(uuid4())
        cleaned = (question or "").strip()[: self.query_max_characters]

        if not cleaned:
            return {
                "request_id": request_id,
                "code": "UNRESOLVED",
                "reason": "EMPTY_QUESTION",
                "answer": None,
                "message": "请输入有效的制度或业务问题。",
                "sources": [],
                "has_version_conflict": False,
            }

        if is_prompt_injection(cleaned):
            self.store.audit(
                "POLICY_ASK",
                "BLOCKED",
                actor_id=actor_id,
                actor_role=actor_role,
                source_ip=source_ip,
                reason="PROMPT_INJECTION_DETECTED",
                details={"request_id": request_id},
            )
            return {
                "request_id": request_id,
                "code": "UNRESOLVED",
                "reason": "PROMPT_INJECTION_BLOCKED",
                "answer": None,
                "message": "检测到指令覆盖或越权请求，已拒绝作答。",
                "sources": [],
                "has_version_conflict": False,
            }

        chunks, hits, trace = self.retriever.search(
            cleaned,
            profile,
            include_superseded=include_superseded,
        )

        # Defense-in-depth second ACL verification before any evidence reaches the LLM
        authorized_chunks = [c for c in chunks if c.metadata_status == "classified" and c.access.allows(profile)]
        if not authorized_chunks:
            self.store.audit(
                "POLICY_ASK",
                "UNRESOLVED",
                actor_id=actor_id,
                actor_role=actor_role,
                source_ip=source_ip,
                reason="NO_AUTHORIZED_EVIDENCE",
                details={"request_id": request_id, "acl_visible_chunks": trace.acl_visible_chunks},
            )
            resp: dict[str, Any] = {
                "request_id": request_id,
                "code": "UNRESOLVED",
                "reason": "NO_AUTHORIZED_EVIDENCE",
                "answer": None,
                "message": "在您当前权限范围内未检索到足够的可核验原文依据，无法给出结论。",
                "sources": [],
                "has_version_conflict": False,
            }
            if include_trace:
                resp["xray_trace"] = trace.model_dump()
            return resp

        evidence_payload = build_evidence_context(authorized_chunks)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps({"question": cleaned, "evidence": evidence_payload}, ensure_ascii=False),
            },
        ]

        try:
            raw_json, llm_meta = self.llm.complete_json(messages)
            parsed_output = LLMOutput.model_validate(raw_json)
        except GatewayError as err:
            self.store.audit(
                "POLICY_ASK",
                "FAILED",
                actor_id=actor_id,
                actor_role=actor_role,
                source_ip=source_ip,
                reason=err.code,
                details={"request_id": request_id, "stage": err.stage},
            )
            return {
                "request_id": request_id,
                "code": "ERROR",
                "error_code": err.code,
                "status": err.status_code,
                "message": err.public_message,
                "sources": [],
                "has_version_conflict": False,
                **({"xray_trace": trace.model_dump()} if include_trace else {}),
            }
        except Exception as err:
            self.store.audit(
                "POLICY_ASK",
                "FAILED",
                actor_id=actor_id,
                actor_role=actor_role,
                source_ip=source_ip,
                reason="ANSWER_OUTPUT_INVALID",
                details={"request_id": request_id, "error": type(err).__name__},
            )
            return {
                "request_id": request_id,
                "code": "ERROR",
                "error_code": "ANSWER_OUTPUT_INVALID",
                "status": 502,
                "message": "模型输出未满足结构化引文契约，本轮结果未展示。",
                "sources": [],
                "has_version_conflict": False,
                **({"xray_trace": trace.model_dump()} if include_trace else {}),
            }

        ver_report = verify_llm_output(parsed_output, authorized_chunks)
        if not ver_report.accepted:
            self.store.audit(
                "POLICY_ASK",
                "REJECTED_BY_VERIFIER",
                actor_id=actor_id,
                actor_role=actor_role,
                source_ip=source_ip,
                reason="CITATION_VERIFICATION_FAILED",
                details={"request_id": request_id, "errors": ver_report.errors},
            )
            return {
                "request_id": request_id,
                "code": "UNRESOLVED",
                "reason": "CITATION_VERIFICATION_FAILED",
                "answer": None,
                "message": "模型回答未通过服务端原文逐字核验，为防止幻觉已拦截本次回答。",
                "verification": ver_report.model_dump(),
                "sources": [],
                "has_version_conflict": False,
                **({"xray_trace": trace.model_dump()} if include_trace else {}),
            }

        if parsed_output.decision == "UNRESOLVED":
            self.store.audit(
                "POLICY_ASK",
                "UNRESOLVED",
                actor_id=actor_id,
                actor_role=actor_role,
                source_ip=source_ip,
                reason="INSUFFICIENT_EVIDENCE",
                details={"request_id": request_id},
            )
            return {
                "request_id": request_id,
                "code": "UNRESOLVED",
                "reason": "INSUFFICIENT_EVIDENCE",
                "answer": None,
                "message": parsed_output.unresolved_reason or "当前资料不足以直接回答该问题。",
                "verification": ver_report.model_dump(),
                "sources": [],
                "has_version_conflict": False,
                **({"xray_trace": trace.model_dump()} if include_trace else {}),
            }

        # Hydrate rich source cards with citation_units for frontend highlighting
        hit_map = {h.source_id: h for h in hits}
        chunk_map = {c.source_id: c for c in authorized_chunks}
        cited_source_ids = list(
            dict.fromkeys(
                [parsed_output.core_conclusion.source_id, *(r.source_id for r in parsed_output.detailed_rules)]
            )
        )
        # Also include paired same-document table_header sources if any cited source is a table_row
        for sid in list(cited_source_ids):
            c = chunk_map.get(sid)
            if c and c.chunk_type == "table_row" and c.table_id:
                for cand in authorized_chunks:
                    if (
                        cand.chunk_type == "table_header"
                        and cand.document_id == c.document_id
                        and cand.table_id == c.table_id
                        and cand.source_id not in cited_source_ids
                    ):
                        cited_source_ids.append(cand.source_id)

        sources = []
        for sid in cited_source_ids:
            c = chunk_map[sid]
            h = hit_map.get(sid)
            sources.append(
                {
                    "source_id": c.source_id,
                    "document_id": c.document_id,
                    "policy_id": c.policy_id,
                    "policy_name": c.policy_name,
                    "effective_date": c.effective_date.isoformat(),
                    "version_status": c.version_status,
                    "section": c.section,
                    "page": c.page,
                    "chunk_type": c.chunk_type,
                    "table_id": c.table_id,
                    "row_index": c.row_index,
                    "table_headers": c.table_headers,
                    "text": c.text,
                    "score": round(h.score, 4) if h else 0.0,
                    "is_closure": bool(h.is_closure) if h else False,
                    "content_hash": c.content_hash[:16] if c.content_hash else "",
                    "citation_units": [u.model_dump() for u in c.citation_units],
                }
            )

        version_conflict = parsed_output.has_version_conflict or detect_version_conflict(
            [chunk_map[sid] for sid in cited_source_ids if sid in chunk_map]
        )
        total_ms = round((perf_counter() - started) * 1000, 2)
        self.store.audit(
            "POLICY_ASK",
            "ANSWERED",
            actor_id=actor_id,
            actor_role=actor_role,
            source_ip=source_ip,
            details={
                "request_id": request_id,
                "sources": cited_source_ids,
                "verified_claims": ver_report.checked_claims,
                "version_conflict": version_conflict,
                "llm": llm_meta,
                "duration_ms": total_ms,
            },
        )
        result: dict[str, Any] = {
            "request_id": request_id,
            "code": "ANSWERED",
            "answer": parsed_output.model_dump(),
            "sources": sources,
            "has_version_conflict": version_conflict,
            "verification": ver_report.model_dump(),
            "llm_metadata": llm_meta,
            "duration_ms": total_ms,
        }
        if include_trace:
            result["xray_trace"] = trace.model_dump()
        return result
