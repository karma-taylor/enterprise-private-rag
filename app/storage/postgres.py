"""PostgreSQL + pgvector + Pre-filter ACL Enterprise Storage Backend.

Features:
- Single transactional authority for documents, chunks, citation_units (JSONB),
  ABAC allow-lists (TEXT[] with GIN indexes), ingest_jobs, users, and audit_events.
- Native pgvector cosine search WITH SQL-level Pre-filter ACL pushdown so
  unauthorized chunks never enter Top-K candidates or crowd out authorized evidence.
- Persistent PostgreSQL full-text search (tsvector) channel alongside Python BM25.
"""
from __future__ import annotations

from datetime import UTC, date, datetime
import json
from typing import Any, Literal
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

from ..chunking import BuiltChunk
from ..domain import AccessMetadata, ChunkRecord, CitationUnit, DocumentRecord, IngestJob


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _pg_vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


class PostgresStore:
    def __init__(self, database_url: str, embedding_dim: int = 1024):
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self._init_schema()

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.database_url, row_factory=dict_row, autocommit=False)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY,
                        policy_id TEXT NOT NULL,
                        policy_name TEXT NOT NULL,
                        effective_date DATE NOT NULL,
                        version_status TEXT NOT NULL DEFAULT 'active',
                        filename TEXT NOT NULL,
                        content_hash TEXT NOT NULL UNIQUE,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        index_status TEXT NOT NULL DEFAULT 'queued',
                        error_message TEXT,
                        metadata_status TEXT NOT NULL DEFAULT 'classified',
                        eligible_departments TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_positions TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_employee_types TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_projects TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_locations TEXT[] NOT NULL DEFAULT '{{}}',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE TABLE IF NOT EXISTS chunks (
                        source_id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        ordinal INTEGER NOT NULL,
                        policy_id TEXT NOT NULL,
                        policy_name TEXT NOT NULL,
                        effective_date DATE NOT NULL,
                        version_status TEXT NOT NULL DEFAULT 'active',
                        section TEXT NOT NULL,
                        page INTEGER,
                        chunk_type TEXT NOT NULL DEFAULT 'paragraph',
                        table_id TEXT,
                        row_index INTEGER,
                        table_headers JSONB NOT NULL DEFAULT '[]'::jsonb,
                        cells JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        text TEXT NOT NULL,
                        citation_units JSONB NOT NULL DEFAULT '[]'::jsonb,
                        extraction_mode TEXT NOT NULL DEFAULT 'text',
                        embedding vector({self.embedding_dim}),
                        tsv tsvector GENERATED ALWAYS AS (
                            to_tsvector('simple', coalesce(policy_name, '') || ' ' || coalesce(section, '') || ' ' || coalesce(text, ''))
                        ) STORED,
                        metadata_status TEXT NOT NULL DEFAULT 'classified',
                        eligible_departments TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_positions TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_employee_types TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_projects TEXT[] NOT NULL DEFAULT '{{}}',
                        eligible_locations TEXT[] NOT NULL DEFAULT '{{}}'
                    );

                    CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id);
                    CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);
                    CREATE INDEX IF NOT EXISTS idx_chunks_dept ON chunks USING GIN (eligible_departments);
                    CREATE INDEX IF NOT EXISTS idx_chunks_proj ON chunks USING GIN (eligible_projects);
                    CREATE INDEX IF NOT EXISTS idx_chunks_version ON chunks(version_status, metadata_status);

                    CREATE TABLE IF NOT EXISTS ingest_jobs (
                        job_id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        filename TEXT NOT NULL,
                        policy_id TEXT NOT NULL,
                        policy_name TEXT NOT NULL,
                        effective_date TEXT NOT NULL,
                        status TEXT NOT NULL,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        error_message TEXT,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE TABLE IF NOT EXISTS users (
                        employee_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'staff',
                        active BOOLEAN NOT NULL DEFAULT TRUE,
                        must_change_password BOOLEAN NOT NULL DEFAULT FALSE,
                        token_version INTEGER NOT NULL DEFAULT 1,
                        department TEXT NOT NULL DEFAULT '',
                        position TEXT NOT NULL DEFAULT '',
                        employee_type TEXT NOT NULL DEFAULT '',
                        current_project TEXT NOT NULL DEFAULT '',
                        current_location TEXT NOT NULL DEFAULT '',
                        project_scope TEXT NOT NULL DEFAULT 'CURRENT',
                        auth_provider TEXT NOT NULL DEFAULT 'local',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE TABLE IF NOT EXISTS audit_events (
                        id TEXT PRIMARY KEY,
                        occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        actor_id TEXT NOT NULL DEFAULT '',
                        actor_role TEXT NOT NULL DEFAULT '',
                        source_ip TEXT NOT NULL DEFAULT '',
                        action TEXT NOT NULL,
                        target_type TEXT NOT NULL DEFAULT '',
                        target_id TEXT NOT NULL DEFAULT '',
                        outcome TEXT NOT NULL,
                        reason TEXT NOT NULL DEFAULT '',
                        details JSONB NOT NULL DEFAULT '{{}}'::jsonb
                    );
                    CREATE INDEX IF NOT EXISTS idx_audit_lookup ON audit_events(occurred_at DESC, action, actor_id);
                    """
                )
            conn.commit()

    @staticmethod
    def _acl_where_clause(
        profile: dict[str, Any] | None,
        policy_names: list[str] | None,
        include_superseded: bool,
    ) -> tuple[str, list[Any]]:
        clauses = ["d.index_status = 'indexed'"]
        params: list[Any] = []
        if include_superseded:
            clauses.append("c.version_status != 'archived'")
        else:
            clauses.append("c.version_status = 'active'")
        if policy_names:
            clauses.append("c.policy_name = ANY(%s)")
            params.append(policy_names)
        if profile is not None:
            clauses.append("c.metadata_status = 'classified'")
            clauses.append("(cardinality(c.eligible_departments) = 0 OR %s = ANY(c.eligible_departments))")
            params.append(str(profile.get("department") or ""))
            clauses.append("(cardinality(c.eligible_positions) = 0 OR %s = ANY(c.eligible_positions))")
            params.append(str(profile.get("position") or ""))
            clauses.append("(cardinality(c.eligible_employee_types) = 0 OR %s = ANY(c.eligible_employee_types))")
            params.append(str(profile.get("employee_type") or ""))
            clauses.append("(cardinality(c.eligible_locations) = 0 OR %s = ANY(c.eligible_locations))")
            params.append(str(profile.get("current_location") or ""))
            if profile.get("project_scope") != "ALL":
                clauses.append("(cardinality(c.eligible_projects) = 0 OR %s = ANY(c.eligible_projects))")
                params.append(str(profile.get("current_project") or ""))
        return " AND ".join(clauses), params

    @staticmethod
    def _access_from_row(row: dict[str, Any]) -> AccessMetadata:
        return AccessMetadata(
            eligible_departments=list(row.get("eligible_departments") or []),
            eligible_positions=list(row.get("eligible_positions") or []),
            eligible_employee_types=list(row.get("eligible_employee_types") or []),
            eligible_projects=list(row.get("eligible_projects") or []),
            eligible_locations=list(row.get("eligible_locations") or []),
        )

    def _doc_from_row(self, row: dict[str, Any]) -> DocumentRecord:
        eff = row["effective_date"]
        return DocumentRecord(
            id=row["id"],
            policy_id=row["policy_id"],
            policy_name=row["policy_name"],
            effective_date=eff if isinstance(eff, date) else date.fromisoformat(str(eff)),
            version_status=row["version_status"],
            filename=row["filename"],
            content_hash=row["content_hash"],
            chunk_count=int(row["chunk_count"]),
            index_status=row["index_status"],
            error_message=row["error_message"],
            metadata_status=row["metadata_status"],
            access=self._access_from_row(row),
            created_at=row.get("created_at"),
        )

    def _chunk_from_row(self, row: dict[str, Any]) -> ChunkRecord:
        eff = row["effective_date"]
        raw_units = row["citation_units"] if isinstance(row["citation_units"], list) else json.loads(row["citation_units"] or "[]")
        raw_headers = row["table_headers"] if isinstance(row["table_headers"], list) else json.loads(row["table_headers"] or "[]")
        raw_cells = row["cells"] if isinstance(row["cells"], dict) else json.loads(row["cells"] or "{}")
        return ChunkRecord(
            source_id=row["source_id"],
            document_id=row["document_id"],
            policy_id=row["policy_id"],
            policy_name=row["policy_name"],
            effective_date=eff if isinstance(eff, date) else date.fromisoformat(str(eff)),
            version_status=row["version_status"],
            ordinal=int(row["ordinal"]),
            section=row["section"],
            page=row["page"],
            chunk_type=row["chunk_type"],
            table_id=row["table_id"],
            row_index=row["row_index"],
            table_headers=list(raw_headers),
            cells=dict(raw_cells),
            text=row["text"],
            citation_units=[CitationUnit.model_validate(u) for u in raw_units],
            metadata_status=row["metadata_status"],
            access=self._access_from_row(row),
            content_hash=str(row.get("content_hash") or ""),
            filename=str(row.get("filename") or ""),
            extraction_mode=row["extraction_mode"],
        )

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
        doc_id = str(uuid4())
        job_id = str(uuid4())
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (
                        id, policy_id, policy_name, effective_date, version_status, filename, content_hash,
                        chunk_count, index_status, metadata_status,
                        eligible_departments, eligible_positions, eligible_employee_types, eligible_projects, eligible_locations
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, 0, %s, 'classified', %s, %s, %s, %s, %s)
                    """,
                    (
                        doc_id,
                        policy_id,
                        policy_name,
                        effective_date,
                        version_status,
                        filename,
                        content_hash,
                        index_status,
                        access.eligible_departments,
                        access.eligible_positions,
                        access.eligible_employee_types,
                        access.eligible_projects,
                        access.eligible_locations,
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO ingest_jobs (
                        job_id, document_id, filename, policy_id, policy_name, effective_date, status, chunk_count
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, 0)
                    """,
                    (job_id, doc_id, filename, policy_id, policy_name, effective_date.isoformat(), index_status),
                )
            conn.commit()
        return doc_id, job_id

    def document_for_hash(self, content_hash: str) -> DocumentRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM documents WHERE content_hash = %s", (content_hash,))
            row = cur.fetchone()
            return self._doc_from_row(row) if row else None

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM documents WHERE id = %s", (document_id,))
            row = cur.fetchone()
            return self._doc_from_row(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM documents ORDER BY created_at DESC")
            return [self._doc_from_row(r) for r in cur.fetchall()]

    def update_document_status(
        self,
        document_id: str,
        *,
        job_id: str | None = None,
        status: Literal["queued", "parsing", "indexing", "indexed", "failed"],
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                if chunk_count is not None:
                    cur.execute(
                        "UPDATE documents SET index_status = %s, chunk_count = %s, error_message = %s WHERE id = %s",
                        (status, chunk_count, error_message, document_id),
                    )
                else:
                    cur.execute(
                        "UPDATE documents SET index_status = %s, error_message = %s WHERE id = %s",
                        (status, error_message, document_id),
                    )
                if job_id:
                    if chunk_count is not None:
                        cur.execute(
                            "UPDATE ingest_jobs SET status = %s, chunk_count = %s, error_message = %s, updated_at = NOW() WHERE job_id = %s",
                            (status, chunk_count, error_message, job_id),
                        )
                    else:
                        cur.execute(
                            "UPDATE ingest_jobs SET status = %s, error_message = %s, updated_at = NOW() WHERE job_id = %s",
                            (status, error_message, job_id),
                        )
            conn.commit()

    def update_document_version_status(
        self,
        document_id: str,
        version_status: Literal["active", "superseded", "archived"],
    ) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE documents SET version_status = %s WHERE id = %s", (version_status, document_id))
                cur.execute("UPDATE chunks SET version_status = %s WHERE document_id = %s", (version_status, document_id))
            conn.commit()

    def replace_document_chunks(
        self,
        document_id: str,
        built_chunks: list[BuiltChunk],
        embeddings: list[list[float]],
    ) -> list[ChunkRecord]:
        doc = self.get_document(document_id)
        if doc is None:
            raise ValueError(f"文档不存在：{document_id}")
        if len(built_chunks) != len(embeddings):
            raise ValueError("切片数量与向量数量不一致")

        records: list[ChunkRecord] = []
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
                for built, vec in zip(built_chunks, embeddings):
                    source_id = f"S-{document_id[:8]}-{built.ordinal:04d}"
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            source_id, document_id, ordinal, policy_id, policy_name, effective_date, version_status,
                            section, page, chunk_type, table_id, row_index, table_headers, cells, text,
                            citation_units, extraction_mode, embedding, metadata_status,
                            eligible_departments, eligible_positions, eligible_employee_types, eligible_projects, eligible_locations
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s::jsonb, %s, %s::vector, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            source_id,
                            document_id,
                            built.ordinal,
                            doc.policy_id,
                            doc.policy_name,
                            doc.effective_date,
                            doc.version_status,
                            built.section,
                            built.page,
                            built.chunk_type,
                            built.table_id,
                            built.row_index,
                            json.dumps(built.table_headers, ensure_ascii=False),
                            json.dumps(built.cells, ensure_ascii=False),
                            built.text,
                            json.dumps([u.model_dump() for u in built.citation_units], ensure_ascii=False),
                            built.extraction_mode,
                            _pg_vector_literal(vec),
                            doc.metadata_status,
                            doc.access.eligible_departments,
                            doc.access.eligible_positions,
                            doc.access.eligible_employee_types,
                            doc.access.eligible_projects,
                            doc.access.eligible_locations,
                        ),
                    )
                    records.append(
                        ChunkRecord(
                            source_id=source_id,
                            document_id=document_id,
                            policy_id=doc.policy_id,
                            policy_name=doc.policy_name,
                            effective_date=doc.effective_date,
                            version_status=doc.version_status,
                            ordinal=built.ordinal,
                            section=built.section,
                            page=built.page,
                            chunk_type=built.chunk_type,
                            table_id=built.table_id,
                            row_index=built.row_index,
                            table_headers=built.table_headers,
                            cells=built.cells,
                            text=built.text,
                            citation_units=built.citation_units,
                            metadata_status=doc.metadata_status,
                            access=doc.access,
                            content_hash=doc.content_hash,
                            filename=doc.filename,
                            extraction_mode=built.extraction_mode,
                        )
                    )
                cur.execute("UPDATE documents SET chunk_count = %s WHERE id = %s", (len(records), document_id))
            conn.commit()
        return records

    def update_document_access(self, document_id: str, access: AccessMetadata) -> int:
        params = (
            access.eligible_departments,
            access.eligible_positions,
            access.eligible_employee_types,
            access.eligible_projects,
            access.eligible_locations,
            document_id,
        )
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE documents SET metadata_status = 'classified',
                        eligible_departments = %s, eligible_positions = %s, eligible_employee_types = %s,
                        eligible_projects = %s, eligible_locations = %s
                    WHERE id = %s
                    """,
                    params,
                )
                if cur.rowcount == 0:
                    raise ValueError("文档不存在")
                cur.execute(
                    """
                    UPDATE chunks SET metadata_status = 'classified',
                        eligible_departments = %s, eligible_positions = %s, eligible_employee_types = %s,
                        eligible_projects = %s, eligible_locations = %s
                    WHERE document_id = %s
                    """,
                    params,
                )
                updated = cur.rowcount
            conn.commit()
        return updated

    def delete_document(self, document_id: str) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            conn.commit()

    def get_job(self, job_id: str) -> IngestJob | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM ingest_jobs WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            if not row:
                return None
            return IngestJob(
                **{
                    **row,
                    "created_at": row["created_at"].isoformat(),
                    "updated_at": row["updated_at"].isoformat(),
                }
            )

    def list_jobs(self, limit: int = 50) -> list[IngestJob]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM ingest_jobs ORDER BY created_at DESC LIMIT %s", (limit,))
            return [
                IngestJob(
                    **{
                        **row,
                        "created_at": row["created_at"].isoformat(),
                        "updated_at": row["updated_at"].isoformat(),
                    }
                )
                for row in cur.fetchall()
            ]

    def count_chunks(self, *, include_superseded: bool = False) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            if include_superseded:
                cur.execute("SELECT count(*) AS cnt FROM chunks WHERE version_status != 'archived'")
            else:
                cur.execute("SELECT count(*) AS cnt FROM chunks WHERE version_status = 'active'")
            return int(cur.fetchone()["cnt"])

    def list_visible_chunks(
        self,
        *,
        profile: dict[str, Any] | None,
        policy_names: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[ChunkRecord]:
        where_sql, params = self._acl_where_clause(profile, policy_names, include_superseded)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT c.*, d.content_hash, d.filename
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE {where_sql}
                ORDER BY c.document_id, c.ordinal
                """,
                params,
            )
            return [self._chunk_from_row(r) for r in cur.fetchall()]

    def dense_search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        profile: dict[str, Any] | None,
        policy_names: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[tuple[str, float]]:
        where_sql, params = self._acl_where_clause(profile, policy_names, include_superseded)
        vec_lit = _pg_vector_literal(query_vector)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT c.source_id, 1 - (c.embedding <=> %s::vector) AS similarity
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE {where_sql} AND c.embedding IS NOT NULL
                ORDER BY c.embedding <=> %s::vector ASC
                LIMIT %s
                """,
                [vec_lit, *params, vec_lit, limit],
            )
            return [(row["source_id"], float(row["similarity"])) for row in cur.fetchall()]

    def lexical_search(
        self,
        query: str,
        *,
        limit: int,
        profile: dict[str, Any] | None,
        policy_names: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[tuple[str, float]]:
        where_sql, params = self._acl_where_clause(profile, policy_names, include_superseded)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT c.source_id, ts_rank_cd(c.tsv, plainto_tsquery('simple', %s)) AS rank_score
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE {where_sql} AND c.tsv @@ plainto_tsquery('simple', %s)
                ORDER BY rank_score DESC
                LIMIT %s
                """,
                [query, *params, query, limit],
            )
            return [(row["source_id"], float(row["rank_score"])) for row in cur.fetchall()]

    # Users & Audit
    @staticmethod
    def _user_dict(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "employee_id": row["employee_id"],
            "name": row["name"],
            "password_hash": row["password_hash"],
            "role": row["role"],
            "active": bool(row["active"]),
            "must_change_password": bool(row["must_change_password"]),
            "token_version": int(row["token_version"]),
            "auth_provider": row["auth_provider"],
            "profile": {
                "department": row["department"],
                "position": row["position"],
                "employee_type": row["employee_type"],
                "current_project": row["current_project"],
                "current_location": row["current_location"],
                "project_scope": row["project_scope"],
            },
        }

    def bootstrap_users(self, users: list[dict[str, Any]]) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                for u in users:
                    cur.execute(
                        """
                        INSERT INTO users (
                            employee_id, name, password_hash, role, active, must_change_password, token_version,
                            department, position, employee_type, current_project, current_location, project_scope, auth_provider
                        ) VALUES (%s, %s, %s, %s, TRUE, FALSE, 1, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (employee_id) DO NOTHING
                        """,
                        (
                            u["employee_id"],
                            u["name"],
                            u["password_hash"],
                            u.get("role", "staff"),
                            u.get("department", ""),
                            u.get("position", ""),
                            u.get("employee_type", ""),
                            u.get("current_project", ""),
                            u.get("current_location", ""),
                            u.get("project_scope", "CURRENT"),
                            u.get("auth_provider", "local"),
                        ),
                    )
            conn.commit()

    def get_user(self, employee_id: str) -> dict[str, Any] | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE employee_id = %s", (employee_id,))
            row = cur.fetchone()
            return self._user_dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM users ORDER BY employee_id")
            out = []
            for r in cur.fetchall():
                d = self._user_dict(r)
                d.pop("password_hash", None)
                out.append(d)
            return out

    def upsert_user(self, user: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO users (
                        employee_id, name, password_hash, role, active, must_change_password, token_version,
                        department, position, employee_type, current_project, current_location, project_scope, auth_provider
                    ) VALUES (%s, %s, %s, %s, %s, %s, 1, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (employee_id) DO UPDATE SET
                        name=EXCLUDED.name, role=EXCLUDED.role, active=EXCLUDED.active,
                        department=EXCLUDED.department, position=EXCLUDED.position,
                        employee_type=EXCLUDED.employee_type, current_project=EXCLUDED.current_project,
                        current_location=EXCLUDED.current_location, project_scope=EXCLUDED.project_scope,
                        updated_at=NOW()
                    """,
                    (
                        user["employee_id"],
                        user["name"],
                        user.get("password_hash", "!sso-managed!"),
                        user.get("role", "staff"),
                        bool(user.get("active", True)),
                        bool(user.get("must_change_password", False)),
                        user.get("department", ""),
                        user.get("position", ""),
                        user.get("employee_type", ""),
                        user.get("current_project", ""),
                        user.get("current_location", ""),
                        user.get("project_scope", "CURRENT"),
                        user.get("auth_provider", "local"),
                    ),
                )
            conn.commit()
        return self.get_user(user["employee_id"])  # type: ignore[return-value]

    def update_user(self, employee_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        existing = self.get_user(employee_id)
        if existing is None:
            raise ValueError("用户不存在")
        bump = (
            updates.get("active") is False
            or updates.get("role") != existing["role"]
            or updates.get("department") != existing["profile"]["department"]
            or updates.get("current_project") != existing["profile"]["current_project"]
        )
        new_version = existing["token_version"] + (1 if bump else 0)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE users SET name=%s, role=%s, active=%s, token_version=%s,
                        department=%s, position=%s, employee_type=%s, current_project=%s,
                        current_location=%s, project_scope=%s, updated_at=NOW()
                    WHERE employee_id=%s
                    """,
                    (
                        updates.get("name", existing["name"]),
                        updates.get("role", existing["role"]),
                        bool(updates.get("active", existing["active"])),
                        new_version,
                        updates.get("department", existing["profile"]["department"]),
                        updates.get("position", existing["profile"]["position"]),
                        updates.get("employee_type", existing["profile"]["employee_type"]),
                        updates.get("current_project", existing["profile"]["current_project"]),
                        updates.get("current_location", existing["profile"]["current_location"]),
                        updates.get("project_scope", existing["profile"]["project_scope"]),
                        employee_id,
                    ),
                )
            conn.commit()
        updated = self.get_user(employee_id)
        assert updated is not None
        return updated

    def bump_token_version(self, employee_id: str) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE users SET token_version = token_version + 1, updated_at = NOW() WHERE employee_id = %s RETURNING token_version",
                    (employee_id,),
                )
                row = cur.fetchone()
                if not row:
                    raise ValueError("用户不存在")
                version = int(row["token_version"])
            conn.commit()
        return version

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
    ) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO audit_events (
                        id, actor_id, actor_role, source_ip, action, target_type, target_id, outcome, reason, details
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    (
                        str(uuid4()),
                        actor_id,
                        actor_role,
                        source_ip,
                        action,
                        target_type,
                        target_id,
                        outcome,
                        reason,
                        json.dumps(details or {}, ensure_ascii=False),
                    ),
                )
            conn.commit()

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM audit_events ORDER BY occurred_at DESC LIMIT %s", (limit,))
            return [
                {
                    **r,
                    "occurred_at": r["occurred_at"].isoformat(),
                }
                for r in cur.fetchall()
            ]
