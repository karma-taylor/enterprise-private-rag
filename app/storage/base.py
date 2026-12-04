from __future__ import annotations

from datetime import date
from typing import Any, Literal, Protocol

from ..chunking import BuiltChunk
from ..domain import AccessMetadata, ChunkRecord, DocumentRecord, IngestJob


class RepositoryStore(Protocol):
    # Documents & Chunks
    def create_document_placeholder(
        self,
        *,
        policy_id: str,
        policy_name: str,
        effective_date: date,
        filename: str,
        content_hash: str,
        access: AccessMetadata,
        index_status: Literal["queued", "parsing", "indexing", "indexed", "failed"] = "queued",
        version_status: Literal["active", "superseded", "archived"] = "active",
    ) -> tuple[str, str]:
        """Return (document_id, job_id)."""
        ...

    def document_for_hash(self, content_hash: str) -> DocumentRecord | None: ...
    def get_document(self, document_id: str) -> DocumentRecord | None: ...
    def list_documents(self) -> list[DocumentRecord]: ...
    def update_document_status(
        self,
        document_id: str,
        *,
        job_id: str | None = None,
        status: Literal["queued", "parsing", "indexing", "indexed", "failed"],
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> None: ...
    def update_document_version_status(
        self,
        document_id: str,
        version_status: Literal["active", "superseded", "archived"],
    ) -> None: ...
    def replace_document_chunks(
        self,
        document_id: str,
        built_chunks: list[BuiltChunk],
        embeddings: list[list[float]],
    ) -> list[ChunkRecord]: ...
    def update_document_access(self, document_id: str, access: AccessMetadata) -> int: ...
    def delete_document(self, document_id: str) -> None: ...

    # Jobs
    def get_job(self, job_id: str) -> IngestJob | None: ...
    def list_jobs(self, limit: int = 50) -> list[IngestJob]: ...

    # Pre-filter ACL Retrieval
    def count_chunks(self, *, include_superseded: bool = False) -> int: ...
    def list_visible_chunks(
        self,
        *,
        profile: dict[str, Any] | None,
        policy_names: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[ChunkRecord]: ...
    def dense_search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        profile: dict[str, Any] | None,
        policy_names: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[tuple[str, float]]: ...

    # Users & Audit
    def bootstrap_users(self, users: list[dict[str, Any]]) -> None: ...
    def get_user(self, employee_id: str) -> dict[str, Any] | None: ...
    def list_users(self) -> list[dict[str, Any]]: ...
    def upsert_user(self, user: dict[str, Any]) -> dict[str, Any]: ...
    def update_user(self, employee_id: str, updates: dict[str, Any]) -> dict[str, Any]: ...
    def bump_token_version(self, employee_id: str) -> int: ...
    def audit(
        self,
        action: str,
        outcome: str,
        *,
        actor_id: str = "",
        actor_role: str = "",
        source_ip: str = "",
        target_type: str = "",
        target_id: str = "",
        reason: str = "",
        details: dict[str, Any] | None = None,
    ) -> None: ...
    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]: ...
