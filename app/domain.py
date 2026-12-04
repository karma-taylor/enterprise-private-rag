from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AccessMetadata(BaseModel):
    """Five-dimensional ABAC allow-list; empty list means unrestricted on that dimension."""

    model_config = ConfigDict(extra="forbid")

    eligible_departments: list[str] = Field(default_factory=list)
    eligible_positions: list[str] = Field(default_factory=list)
    eligible_employee_types: list[str] = Field(default_factory=list)
    eligible_projects: list[str] = Field(default_factory=list)
    eligible_locations: list[str] = Field(default_factory=list)

    @field_validator(
        "eligible_departments",
        "eligible_positions",
        "eligible_employee_types",
        "eligible_projects",
        "eligible_locations",
    )
    @classmethod
    def _clean(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip()))

    def allows(self, profile: dict[str, Any]) -> bool:
        mapping = (
            ("eligible_departments", "department"),
            ("eligible_positions", "position"),
            ("eligible_employee_types", "employee_type"),
            ("eligible_locations", "current_location"),
        )
        for allow_field, profile_key in mapping:
            allowed = getattr(self, allow_field)
            if allowed and profile.get(profile_key) not in allowed:
                return False
        if self.eligible_projects:
            if profile.get("project_scope") != "ALL" and profile.get("current_project") not in self.eligible_projects:
                return False
        return True


class CitationUnit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_unit_id: str
    kind: Literal["paragraph", "table_header", "table_row"]
    start: int
    end: int
    text: str
    content_sha256: str
    source_sha256: str
    page: int | None = None
    section: str = "正文"
    table_id: str | None = None
    row_index: int | None = None
    headers: list[str] = Field(default_factory=list)
    cells: dict[str, str] = Field(default_factory=dict)
    extraction_mode: Literal["text", "table", "ocr"] = "text"


class ChunkRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_id: str
    document_id: str
    policy_id: str
    policy_name: str
    effective_date: date
    version_status: Literal["active", "superseded", "archived"] = "active"
    ordinal: int
    section: str = "正文"
    page: int | None = None
    chunk_type: Literal["paragraph", "table_header", "table_row"] = "paragraph"
    table_id: str | None = None
    row_index: int | None = None
    table_headers: list[str] = Field(default_factory=list)
    cells: dict[str, str] = Field(default_factory=dict)
    text: str
    citation_units: list[CitationUnit] = Field(default_factory=list)
    metadata_status: Literal["classified", "unclassified"] = "classified"
    access: AccessMetadata = Field(default_factory=AccessMetadata)
    content_hash: str = ""
    filename: str = ""
    extraction_mode: Literal["text", "table", "ocr"] = "text"


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    policy_id: str
    policy_name: str
    effective_date: date
    version_status: Literal["active", "superseded", "archived"] = "active"
    filename: str
    content_hash: str
    chunk_count: int = 0
    index_status: Literal["queued", "parsing", "indexing", "indexed", "failed"] = "indexed"
    error_message: str | None = None
    metadata_status: Literal["classified", "unclassified"] = "classified"
    access: AccessMetadata = Field(default_factory=AccessMetadata)
    created_at: datetime | None = None


class IngestJob(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: str
    document_id: str
    filename: str
    policy_id: str
    policy_name: str
    effective_date: str
    status: Literal["queued", "parsing", "indexing", "indexed", "failed"]
    chunk_count: int = 0
    error_message: str | None = None
    created_at: str
    updated_at: str


class RetrievalHit(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_id: str
    score: float
    stage: Literal["dense", "lexical", "exact", "rrf", "rerank", "closure"]
    channel_ranks: dict[str, int] = Field(default_factory=dict)
    dense_score: float | None = None
    lexical_score: float | None = None
    exact_score: float | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None
    reranker_probability: float | None = None
    is_closure: bool = False
    closure_for: str | None = None


class RetrievalTrace(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Literal["dense", "hybrid"]
    acl_strategy: Literal["pre_filter", "post_filter"]
    total_corpus_chunks: int = 0
    acl_visible_chunks: int = 0
    explicit_sources: list[str] = Field(default_factory=list)
    query_variants: list[str] = Field(default_factory=list)
    dense_hits: list[dict[str, Any]] = Field(default_factory=list)
    lexical_hits: list[dict[str, Any]] = Field(default_factory=list)
    exact_hits: list[dict[str, Any]] = Field(default_factory=list)
    fused_candidates: int = 0
    reranker_used: bool = False
    reranker_model: str | None = None
    threshold_applied: dict[str, Any] = Field(default_factory=dict)
    closure_added_ids: list[str] = Field(default_factory=list)
    selected_hits: list[dict[str, Any]] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class AnswerClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    citation_unit_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class LLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["ANSWERED", "UNRESOLVED"]
    core_conclusion: AnswerClaim | None = None
    detailed_rules: list[AnswerClaim] = Field(default_factory=list)
    has_version_conflict: bool = False
    version_note: str = ""
    unresolved_reason: str = ""


class VerificationReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    accepted: bool
    checked_claims: int = 0
    errors: list[str] = Field(default_factory=list)
    verified_unit_ids: list[str] = Field(default_factory=list)
