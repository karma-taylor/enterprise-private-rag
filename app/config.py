from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


KNOWN_INSECURE_SECRETS = {
    "replace-with-a-random-32-plus-char-secret-key-before-prod",
    "change-me",
    "changeme",
    "your-secret-key",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Runtime & security
    app_env: Literal["development", "staging", "production"] = "development"
    secret_key: str = "dev-only-random-secret-key-at-least-32-chars-9x8k7m"
    token_expire_minutes: int = Field(default=60, ge=5, le=1440)
    seed_demo_users: bool = True

    # Storage
    storage_backend: Literal["postgres", "sqlite"] = "sqlite"
    database_url: str = "postgresql://rag_user:rag_password@localhost:5432/enterprise_rag"
    sqlite_path: Path = Path("./data/enterprise_rag.db")
    source_storage_dir: Path = Path("./data/sources")

    # Redis & async ingest
    redis_url: str = ""
    async_ingest_enabled: bool = False

    # Identity provider
    identity_provider: Literal["local", "oidc"] = "local"
    oidc_issuer: str = ""
    oidc_client_id: str = ""
    oidc_client_secret: str = ""
    oidc_redirect_uri: str = "http://localhost:8000/api/auth/oidc/callback"

    # Model gateway
    llm_provider: Literal["deepseek", "openai_compatible", "mock"] = "openai_compatible"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    external_llm_approved: bool = False

    embedding_backend: Literal["local", "http", "hash"] = "local"
    embedding_model: str = "BAAI/bge-m3"
    embedding_endpoint: str = ""
    embedding_dim: int = Field(default=1024, ge=32)
    embedding_device: str = "cpu"

    reranker_backend: Literal["local", "http", "lexical"] = "local"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_endpoint: str = ""
    reranker_max_length: int = Field(default=2048, ge=128)
    reranker_device: str = "cpu"

    # Retrieval
    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    retrieval_candidate_k: int = Field(default=60, ge=1)
    retrieval_rerank_k: int = Field(default=12, ge=1)
    retrieval_top_k: int = Field(default=6, ge=1)
    dense_min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    reranker_min_score: float = Field(default=0.15, ge=0.0, le=1.0)
    hybrid_dense_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    hybrid_lexical_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    hybrid_exact_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    hybrid_rrf_k: int = Field(default=60, ge=1)
    enable_table_closure: bool = True
    domain_schema_path: Path | None = None
    query_max_characters: int = Field(default=2000, ge=64)

    # Chunking & parsing
    chunk_size: int = Field(default=500, ge=100)
    chunk_overlap: int = Field(default=100, ge=0)
    ocr_provider: Literal["none", "rapidocr", "http"] = "none"
    ocr_endpoint: str = ""

    @model_validator(mode="after")
    def validate_invariants(self) -> "Settings":
        if len(self.secret_key.strip()) < 32:
            raise ValueError("SECRET_KEY 长度必须不少于 32 位")
        if self.app_env == "production" and self.secret_key.strip().lower() in KNOWN_INSECURE_SECRETS:
            raise ValueError("生产环境禁止使用示例 SECRET_KEY")
        weight_sum = self.hybrid_dense_weight + self.hybrid_lexical_weight + self.hybrid_exact_weight
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(f"混合检索权重之和必须为 1.0，当前为 {weight_sum:.4f}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        return self
