"""Enterprise Private RAG — FastAPI Application Entrypoint."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .auth import AuthService, CurrentUser, LocalIdentityProvider, LoginRequest, OIDCIdentityProvider
from .config import Settings
from .domain import AccessMetadata
from .gateway import (
    DeterministicHashEmbedder,
    ExtractiveMockLLMGateway,
    HttpEmbedder,
    HttpReranker,
    LexicalFallbackReranker,
    LocalSentenceTransformerEmbedder,
    OpenAICompatibleLLMGateway,
    StrictLocalReranker,
)
from .parsers import HttpOCRProvider, NullOCRProvider
from .queue import InMemoryIngestQueue, InMemorySecurityState, RedisIngestQueue, RedisSecurityState
from .retrieval import DomainSchema, HybridRetriever
from .services import IngestionService, QuestionService
from .storage.memory_sqlite import SQLiteStore
from .storage.postgres import PostgresStore


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    include_trace: bool = False
    include_superseded: bool = False


class VersionStatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_status: Literal["active", "superseded", "archived"]


class UserUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    role: Literal["staff", "manager", "admin"] | None = None
    active: bool | None = None
    department: str | None = None
    position: str | None = None
    employee_type: str | None = None
    current_project: str | None = None
    current_location: str | None = None
    project_scope: Literal["CURRENT", "ALL"] | None = None


def build_components(settings: Settings) -> dict[str, Any]:
    if settings.storage_backend == "postgres":
        store = PostgresStore(settings.database_url, embedding_dim=settings.embedding_dim)
    else:
        store = SQLiteStore(settings.sqlite_path)

    if settings.redis_url:
        security_state = RedisSecurityState(settings.redis_url)
        queue = RedisIngestQueue(settings.redis_url)
    else:
        security_state = InMemorySecurityState()
        queue = InMemoryIngestQueue()

    if settings.embedding_backend == "http":
        embedder = HttpEmbedder(
            endpoint=settings.embedding_endpoint,
            model_name=settings.embedding_model,
            api_key=settings.llm_api_key,
            dim=settings.embedding_dim,
        )
    elif settings.embedding_backend == "hash":
        embedder = DeterministicHashEmbedder(dim=settings.embedding_dim)
    else:
        embedder = LocalSentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            device=settings.embedding_device,
            dim=settings.embedding_dim,
        )

    if settings.reranker_backend == "http":
        reranker = HttpReranker(
            endpoint=settings.reranker_endpoint,
            model_name=settings.reranker_model,
            api_key=settings.llm_api_key,
        )
    elif settings.reranker_backend == "lexical":
        reranker = LexicalFallbackReranker()
    else:
        reranker = StrictLocalReranker(
            model_name=settings.reranker_model,
            device=settings.reranker_device,
            max_length=settings.reranker_max_length,
        )

    if settings.llm_provider == "mock":
        llm = ExtractiveMockLLMGateway()
    else:
        llm = OpenAICompatibleLLMGateway(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            external_llm_approved=settings.external_llm_approved,
            provider_label=settings.llm_provider,
        )

    ocr_provider = HttpOCRProvider(settings.ocr_endpoint) if settings.ocr_provider == "http" and settings.ocr_endpoint else NullOCRProvider()
    schema = DomainSchema.from_yaml(settings.domain_schema_path)

    retriever = HybridRetriever(
        store=store,
        embedder=embedder,
        reranker=reranker,
        mode=settings.retrieval_mode,
        candidate_k=settings.retrieval_candidate_k,
        rerank_k=settings.retrieval_rerank_k,
        top_k=settings.retrieval_top_k,
        dense_min_score=settings.dense_min_score,
        reranker_min_score=settings.reranker_min_score,
        dense_weight=settings.hybrid_dense_weight,
        lexical_weight=settings.hybrid_lexical_weight,
        exact_weight=settings.hybrid_exact_weight,
        rrf_k=settings.hybrid_rrf_k,
        enable_table_closure=settings.enable_table_closure,
        domain_schema=schema,
    )

    idp = (
        OIDCIdentityProvider(
            settings.oidc_issuer,
            settings.oidc_client_id,
            settings.oidc_client_secret,
            settings.oidc_redirect_uri,
        )
        if settings.identity_provider == "oidc"
        else LocalIdentityProvider()
    )

    auth = AuthService(
        store=store,
        secret_key=settings.secret_key,
        expires_minutes=settings.token_expire_minutes,
        security_state=security_state,
        idp=idp,
        seed_demo_users=settings.seed_demo_users,
    )

    ingestion = IngestionService(
        store=store,
        embedder=embedder,
        source_dir=settings.source_storage_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        queue=queue,
        async_enabled=settings.async_ingest_enabled,
        ocr_provider=ocr_provider,
    )

    qa = QuestionService(
        store=store,
        retriever=retriever,
        llm=llm,
        query_max_characters=settings.query_max_characters,
    )

    return {
        "settings": settings,
        "store": store,
        "security_state": security_state,
        "queue": queue,
        "embedder": embedder,
        "reranker": reranker,
        "llm": llm,
        "retriever": retriever,
        "auth": auth,
        "ingestion": ingestion,
        "qa": qa,
    }


def _parse_json_list(raw: str, field_name: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field_name} 必须是合法 JSON 字符串数组") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{field_name} 必须是 JSON 数组")
    return [str(v) for v in parsed]


def create_app(settings: Settings | None = None, components_override: dict[str, Any] | None = None) -> FastAPI:
    cfg = settings or Settings()
    comp = components_override or build_components(cfg)
    store = comp["store"]
    auth: AuthService = comp["auth"]
    ingestion: IngestionService = comp["ingestion"]
    qa: QuestionService = comp["qa"]

    app = FastAPI(
        title="Enterprise Private RAG",
        version="2.0.0",
        description="Single-tenant on-premise enterprise RAG with Pre-filter ACL, row-level table citations, and X-Ray observability.",
    )
    app.state.components = comp

    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def root_index():
        index_file = static_dir / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return {"service": "Enterprise Private RAG", "status": "ok"}

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    def health_ready() -> dict[str, Any]:
        return {
            "status": "ready",
            "storage_backend": cfg.storage_backend,
            "retrieval_mode": cfg.retrieval_mode,
            "redis_enabled": bool(cfg.redis_url),
            "async_ingest_enabled": cfg.async_ingest_enabled,
            "identity_provider": cfg.identity_provider,
            "llm_provider": cfg.llm_provider,
            "active_chunks": store.count_chunks(),
        }

    # --- Auth & SSO ---
    @app.post("/api/login")
    def login(body: LoginRequest, request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else "unknown"
        return auth.login_local(body, client_ip)

    @app.post("/api/logout")
    def logout(user: CurrentUser = Depends(auth.get_current_user)) -> dict[str, str]:
        auth.logout(user)
        return {"status": "logged_out"}

    @app.get("/api/auth/sso/info")
    def sso_info() -> dict[str, Any]:
        return {
            "provider": auth.idp.provider_name,
            "authorize_url": auth.idp.authorize_url(state="enterprise-rag-sso"),
        }

    @app.get("/api/auth/oidc/callback")
    def oidc_callback(code: str, request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else "unknown"
        return auth.login_oidc_callback(code, client_ip)

    @app.get("/api/me")
    def me(user: CurrentUser = Depends(auth.get_current_user)) -> dict[str, Any]:
        return {
            "username": user.username,
            "name": user.name,
            "role": user.role,
            "auth_provider": user.auth_provider,
            **user.profile,
        }

    # --- Documents & Async Ingest Jobs ---
    @app.get("/api/documents")
    def list_documents(_: CurrentUser = Depends(auth.require_roles("admin", "manager"))) -> list[dict[str, Any]]:
        return [doc.model_dump(mode="json") for doc in store.list_documents()]

    @app.post("/api/documents")
    async def upload_document(
        file: UploadFile = File(...),
        policy_id: str = Form(...),
        policy_name: str = Form(...),
        effective_date: date = Form(...),
        eligible_departments: str = Form("[]"),
        eligible_positions: str = Form("[]"),
        eligible_employee_types: str = Form("[]"),
        eligible_projects: str = Form("[]"),
        eligible_locations: str = Form("[]"),
        supersede_older_versions: bool = Form(False),
        user: CurrentUser = Depends(auth.require_roles("admin")),
    ):
        try:
            access = AccessMetadata(
                eligible_departments=_parse_json_list(eligible_departments, "eligible_departments"),
                eligible_positions=_parse_json_list(eligible_positions, "eligible_positions"),
                eligible_employee_types=_parse_json_list(eligible_employee_types, "eligible_employee_types"),
                eligible_projects=_parse_json_list(eligible_projects, "eligible_projects"),
                eligible_locations=_parse_json_list(eligible_locations, "eligible_locations"),
            )
            payload = await file.read()
            result = ingestion.submit_document(
                filename=file.filename or "document.pdf",
                payload=payload,
                policy_id=policy_id,
                policy_name=policy_name,
                effective_date=effective_date,
                access=access,
                supersede_older_versions=supersede_older_versions,
            )
            store.audit(
                "DOCUMENT_INGEST",
                "SUCCESS",
                actor_id=user.username,
                actor_role=user.role,
                target_type="document",
                target_id=result["document_id"],
                details={"job_id": result["job_id"], "status": result["status"], "chunks": result["chunk_count"]},
            )
            status_code = 202 if result["status"] == "queued" else 201
            return JSONResponse(status_code=status_code, content=result)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @app.patch("/api/documents/{document_id}/version-status")
    def update_version_status(
        document_id: str,
        body: VersionStatusUpdate,
        user: CurrentUser = Depends(auth.require_roles("admin")),
    ) -> dict[str, str]:
        if store.get_document(document_id) is None:
            raise HTTPException(404, "文档不存在")
        store.update_document_version_status(document_id, body.version_status)
        store.audit(
            "DOCUMENT_VERSION_STATUS",
            "SUCCESS",
            actor_id=user.username,
            actor_role=user.role,
            target_type="document",
            target_id=document_id,
            details={"version_status": body.version_status},
        )
        return {"document_id": document_id, "version_status": body.version_status}

    @app.patch("/api/documents/{document_id}/access")
    def update_document_access(
        document_id: str,
        access: AccessMetadata,
        user: CurrentUser = Depends(auth.require_roles("admin")),
    ) -> dict[str, Any]:
        try:
            updated_chunks = store.update_document_access(document_id, access)
        except ValueError as err:
            raise HTTPException(404, str(err)) from err
        store.audit(
            "DOCUMENT_ACCESS_UPDATE",
            "SUCCESS",
            actor_id=user.username,
            actor_role=user.role,
            target_type="document",
            target_id=document_id,
            details={"updated_chunks": updated_chunks, "access": access.model_dump()},
        )
        return {"document_id": document_id, "updated_chunks": updated_chunks}

    @app.get("/api/jobs")
    def list_jobs(_: CurrentUser = Depends(auth.require_roles("admin", "manager"))) -> list[dict[str, Any]]:
        return [job.model_dump() for job in store.list_jobs()]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, _: CurrentUser = Depends(auth.require_roles("admin", "manager"))) -> dict[str, Any]:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(404, "入库任务不存在")
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str, user: CurrentUser = Depends(auth.require_roles("admin"))) -> dict[str, Any]:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(404, "入库任务不存在")
        result = ingestion.process_job(job_id=job.job_id, document_id=job.document_id)
        store.audit("JOB_RETRY", "SUCCESS", actor_id=user.username, actor_role=user.role, target_id=job_id)
        return result

    # --- Grounded QA & X-Ray ---
    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request, user: CurrentUser = Depends(auth.get_current_user)):
        # Allow X-Ray trace for admin/manager or in development environment for demos
        allow_trace = body.include_trace and (user.role in {"admin", "manager"} or cfg.app_env == "development")
        result = qa.ask(
            body.question,
            user.profile,
            actor_id=user.username,
            actor_role=user.role,
            source_ip=request.client.host if request.client else "unknown",
            include_trace=allow_trace,
            include_superseded=body.include_superseded,
        )
        status_code = int(result.get("status", 200)) if result.get("code") == "ERROR" else 200
        return JSONResponse(status_code=status_code, content=result)

    # --- Admin Users, Revocation & Audit ---
    @app.get("/api/admin/users")
    def list_users(_: CurrentUser = Depends(auth.require_roles("admin"))) -> list[dict[str, Any]]:
        return store.list_users()

    @app.patch("/api/admin/users/{employee_id}")
    def update_user(
        employee_id: str,
        body: UserUpdateRequest,
        admin_user: CurrentUser = Depends(auth.require_roles("admin")),
    ) -> dict[str, Any]:
        updates = {k: v for k, v in body.model_dump().items() if v is not None}
        try:
            updated = store.update_user(employee_id, updates)
        except ValueError as err:
            raise HTTPException(404, str(err)) from err
        auth.security.set_min_token_version(employee_id, int(updated["token_version"]))
        store.audit(
            "USER_UPDATE",
            "SUCCESS",
            actor_id=admin_user.username,
            actor_role=admin_user.role,
            target_type="user",
            target_id=employee_id,
            details={"token_version": updated["token_version"], "active": updated["active"]},
        )
        updated.pop("password_hash", None)
        return updated

    @app.post("/api/admin/users/{employee_id}/revoke")
    def revoke_user(employee_id: str, admin_user: CurrentUser = Depends(auth.require_roles("admin"))) -> dict[str, Any]:
        try:
            new_ver = auth.revoke_user_sessions(employee_id, actor_id=admin_user.username)
        except ValueError as err:
            raise HTTPException(404, str(err)) from err
        return {"employee_id": employee_id, "revoked": True, "new_token_version": new_ver}

    @app.get("/api/admin/audit")
    def list_audit(_: CurrentUser = Depends(auth.require_roles("admin"))) -> list[dict[str, Any]]:
        return store.list_audit_events(limit=100)

    return app


app = create_app()
