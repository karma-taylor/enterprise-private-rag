"""SQLite storage backend with Pre-filter ACL & cosine vector search for local dev and CI tests."""
from __future__ import annotations

from datetime import UTC, date, datetime
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Literal
from uuid import uuid4

from ..chunking import BuiltChunk
from ..domain import AccessMetadata, ChunkRecord, CitationUnit, DocumentRecord, IngestJob


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class SQLiteStore:
    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    policy_name TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    version_status TEXT NOT NULL DEFAULT 'active',
                    filename TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    index_status TEXT NOT NULL DEFAULT 'queued',
                    error_message TEXT,
                    metadata_status TEXT NOT NULL DEFAULT 'classified',
                    eligible_departments TEXT NOT NULL DEFAULT '[]',
                    eligible_positions TEXT NOT NULL DEFAULT '[]',
                    eligible_employee_types TEXT NOT NULL DEFAULT '[]',
                    eligible_projects TEXT NOT NULL DEFAULT '[]',
                    eligible_locations TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    source_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    policy_id TEXT NOT NULL,
                    policy_name TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    version_status TEXT NOT NULL DEFAULT 'active',
                    section TEXT NOT NULL,
                    page INTEGER,
                    chunk_type TEXT NOT NULL DEFAULT 'paragraph',
                    table_id TEXT,
                    row_index INTEGER,
                    table_headers TEXT NOT NULL DEFAULT '[]',
                    cells TEXT NOT NULL DEFAULT '{}',
                    text TEXT NOT NULL,
                    citation_units TEXT NOT NULL DEFAULT '[]',
                    extraction_mode TEXT NOT NULL DEFAULT 'text',
                    embedding TEXT NOT NULL DEFAULT '[]',
                    metadata_status TEXT NOT NULL DEFAULT 'classified',
                    eligible_departments TEXT NOT NULL DEFAULT '[]',
                    eligible_positions TEXT NOT NULL DEFAULT '[]',
                    eligible_employee_types TEXT NOT NULL DEFAULT '[]',
                    eligible_projects TEXT NOT NULL DEFAULT '[]',
                    eligible_locations TEXT NOT NULL DEFAULT '[]'
                );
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
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS users (
                    employee_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'staff',
                    active INTEGER NOT NULL DEFAULT 1,
                    must_change_password INTEGER NOT NULL DEFAULT 0,
                    token_version INTEGER NOT NULL DEFAULT 1,
                    department TEXT NOT NULL DEFAULT '',
                    position TEXT NOT NULL DEFAULT '',
                    employee_type TEXT NOT NULL DEFAULT '',
                    current_project TEXT NOT NULL DEFAULT '',
                    current_location TEXT NOT NULL DEFAULT '',
                    project_scope TEXT NOT NULL DEFAULT 'CURRENT',
                    auth_provider TEXT NOT NULL DEFAULT 'local',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    occurred_at TEXT NOT NULL,
                    actor_id TEXT NOT NULL DEFAULT '',
                    actor_role TEXT NOT NULL DEFAULT '',
                    source_ip TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL,
                    target_type TEXT NOT NULL DEFAULT '',
                    target_id TEXT NOT NULL DEFAULT '',
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    details TEXT NOT NULL DEFAULT '{}'
                );
                """
            )

    @staticmethod
    def _access_from_row(row: sqlite3.Row) -> AccessMetadata:
        return AccessMetadata(
            eligible_departments=json.loads(row["eligible_departments"] or "[]"),
            eligible_positions=json.loads(row["eligible_positions"] or "[]"),
            eligible_employee_types=json.loads(row["eligible_employee_types"] or "[]"),
            eligible_projects=json.loads(row["eligible_projects"] or "[]"),
            eligible_locations=json.loads(row["eligible_locations"] or "[]"),
        )

    def _doc_from_row(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            policy_id=row["policy_id"],
            policy_name=row["policy_name"],
            effective_date=date.fromisoformat(row["effective_date"]),
            version_status=row["version_status"],
            filename=row["filename"],
            content_hash=row["content_hash"],
            chunk_count=row["chunk_count"],
            index_status=row["index_status"],
            error_message=row["error_message"],
            metadata_status=row["metadata_status"],
            access=self._access_from_row(row),
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
        )

    def _chunk_from_row(self, row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            source_id=row["source_id"],
            document_id=row["document_id"],
            policy_id=row["policy_id"],
            policy_name=row["policy_name"],
            effective_date=date.fromisoformat(row["effective_date"]),
            version_status=row["version_status"],
            ordinal=row["ordinal"],
            section=row["section"],
            page=row["page"],
            chunk_type=row["chunk_type"],
            table_id=row["table_id"],
            row_index=row["row_index"],
            table_headers=json.loads(row["table_headers"] or "[]"),
            cells=json.loads(row["cells"] or "{}"),
            text=row["text"],
            citation_units=[CitationUnit.model_validate(u) for u in json.loads(row["citation_units"] or "[]")],
            metadata_status=row["metadata_status"],
            access=self._access_from_row(row),
            content_hash=row["content_hash"] if "content_hash" in row.keys() else "",
            filename=row["filename"] if "filename" in row.keys() else "",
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
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, policy_id, policy_name, effective_date, version_status, filename, content_hash,
                    chunk_count, index_status, metadata_status,
                    eligible_departments, eligible_positions, eligible_employee_types, eligible_projects, eligible_locations,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, 'classified', ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    policy_id,
                    policy_name,
                    effective_date.isoformat(),
                    version_status,
                    filename,
                    content_hash,
                    index_status,
                    json.dumps(access.eligible_departments, ensure_ascii=False),
                    json.dumps(access.eligible_positions, ensure_ascii=False),
                    json.dumps(access.eligible_employee_types, ensure_ascii=False),
                    json.dumps(access.eligible_projects, ensure_ascii=False),
                    json.dumps(access.eligible_locations, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO ingest_jobs (
                    job_id, document_id, filename, policy_id, policy_name, effective_date,
                    status, chunk_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (job_id, doc_id, filename, policy_id, policy_name, effective_date.isoformat(), index_status, now, now),
            )
        return doc_id, job_id

    def document_for_hash(self, content_hash: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE content_hash = ?", (content_hash,)).fetchone()
            return self._doc_from_row(row) if row else None

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
            return self._doc_from_row(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            return [self._doc_from_row(r) for r in rows]

    def update_document_status(
        self,
        document_id: str,
        *,
        job_id: str | None = None,
        status: Literal["queued", "parsing", "indexing", "indexed", "failed"],
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            if chunk_count is not None:
                conn.execute(
                    "UPDATE documents SET index_status = ?, chunk_count = ?, error_message = ? WHERE id = ?",
                    (status, chunk_count, error_message, document_id),
                )
            else:
                conn.execute(
                    "UPDATE documents SET index_status = ?, error_message = ? WHERE id = ?",
                    (status, error_message, document_id),
                )
            if job_id:
                if chunk_count is not None:
                    conn.execute(
                        "UPDATE ingest_jobs SET status = ?, chunk_count = ?, error_message = ?, updated_at = ? WHERE job_id = ?",
                        (status, chunk_count, error_message, now, job_id),
                    )
                else:
                    conn.execute(
                        "UPDATE ingest_jobs SET status = ?, error_message = ?, updated_at = ? WHERE job_id = ?",
                        (status, error_message, now, job_id),
                    )

    def update_document_version_status(
        self,
        document_id: str,
        version_status: Literal["active", "superseded", "archived"],
    ) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE documents SET version_status = ? WHERE id = ?", (version_status, document_id))
            conn.execute("UPDATE chunks SET version_status = ? WHERE document_id = ?", (version_status, document_id))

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
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            rows_to_insert = []
            for built, vec in zip(built_chunks, embeddings):
                source_id = f"S-{document_id[:8]}-{built.ordinal:04d}"
                rows_to_insert.append(
                    (
                        source_id,
                        document_id,
                        built.ordinal,
                        doc.policy_id,
                        doc.policy_name,
                        doc.effective_date.isoformat(),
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
                        json.dumps(vec),
                        doc.metadata_status,
                        json.dumps(doc.access.eligible_departments, ensure_ascii=False),
                        json.dumps(doc.access.eligible_positions, ensure_ascii=False),
                        json.dumps(doc.access.eligible_employee_types, ensure_ascii=False),
                        json.dumps(doc.access.eligible_projects, ensure_ascii=False),
                        json.dumps(doc.access.eligible_locations, ensure_ascii=False),
                    )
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
            conn.executemany(
                """
                INSERT INTO chunks (
                    source_id, document_id, ordinal, policy_id, policy_name, effective_date, version_status,
                    section, page, chunk_type, table_id, row_index, table_headers, cells, text,
                    citation_units, extraction_mode, embedding, metadata_status,
                    eligible_departments, eligible_positions, eligible_employee_types, eligible_projects, eligible_locations
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.execute("UPDATE documents SET chunk_count = ? WHERE id = ?", (len(records), document_id))
        return records

    def update_document_access(self, document_id: str, access: AccessMetadata) -> int:
        vals = (
            json.dumps(access.eligible_departments, ensure_ascii=False),
            json.dumps(access.eligible_positions, ensure_ascii=False),
            json.dumps(access.eligible_employee_types, ensure_ascii=False),
            json.dumps(access.eligible_projects, ensure_ascii=False),
            json.dumps(access.eligible_locations, ensure_ascii=False),
            document_id,
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE documents SET metadata_status = 'classified',
                    eligible_departments = ?, eligible_positions = ?, eligible_employee_types = ?,
                    eligible_projects = ?, eligible_locations = ?
                WHERE id = ?
                """,
                vals,
            )
            if cur.rowcount == 0:
                raise ValueError("文档不存在")
            cur_chunks = conn.execute(
                """
                UPDATE chunks SET metadata_status = 'classified',
                    eligible_departments = ?, eligible_positions = ?, eligible_employee_types = ?,
                    eligible_projects = ?, eligible_locations = ?
                WHERE document_id = ?
                """,
                vals,
            )
            return cur_chunks.rowcount

    def delete_document(self, document_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    def get_job(self, job_id: str) -> IngestJob | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return IngestJob(**dict(row)) if row else None

    def list_jobs(self, limit: int = 50) -> list[IngestJob]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM ingest_jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [IngestJob(**dict(r)) for r in rows]

    def count_chunks(self, *, include_superseded: bool = False) -> int:
        with self._connect() as conn:
            if include_superseded:
                return conn.execute("SELECT count(*) FROM chunks WHERE version_status != 'archived'").fetchone()[0]
            return conn.execute("SELECT count(*) FROM chunks WHERE version_status = 'active'").fetchone()[0]

    def list_visible_chunks(
        self,
        *,
        profile: dict[str, Any] | None,
        policy_names: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[ChunkRecord]:
        sql = """
            SELECT c.*, d.content_hash, d.filename
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE d.index_status = 'indexed'
        """
        params: list[Any] = []
        if include_superseded:
            sql += " AND c.version_status != 'archived'"
        else:
            sql += " AND c.version_status = 'active'"
        if profile is not None:
            sql += " AND c.metadata_status = 'classified'"
        if policy_names:
            placeholders = ",".join("?" for _ in policy_names)
            sql += f" AND c.policy_name IN ({placeholders})"
            params.extend(policy_names)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        records = [self._chunk_from_row(r) for r in rows]
        if profile is not None:
            records = [r for r in records if r.access.allows(profile)]
        return records

    def dense_search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        profile: dict[str, Any] | None,
        policy_names: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[tuple[str, float]]:
        sql = """
            SELECT c.source_id, c.embedding, c.metadata_status,
                   c.eligible_departments, c.eligible_positions, c.eligible_employee_types,
                   c.eligible_projects, c.eligible_locations
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE d.index_status = 'indexed'
        """
        params: list[Any] = []
        if include_superseded:
            sql += " AND c.version_status != 'archived'"
        else:
            sql += " AND c.version_status = 'active'"
        if profile is not None:
            sql += " AND c.metadata_status = 'classified'"
        if policy_names:
            placeholders = ",".join("?" for _ in policy_names)
            sql += f" AND c.policy_name IN ({placeholders})"
            params.extend(policy_names)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        scored: list[tuple[str, float]] = []
        for row in rows:
            if profile is not None:
                access = self._access_from_row(row)
                if not access.allows(profile):
                    continue
            vec = json.loads(row["embedding"] or "[]")
            score = _cosine(query_vector, vec)
            scored.append((row["source_id"], score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]

    # Users & Audit
    @staticmethod
    def _user_dict(row: sqlite3.Row) -> dict[str, Any]:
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
        now = _utc_now()
        with self._connect() as conn:
            for u in users:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO users (
                        employee_id, name, password_hash, role, active, must_change_password, token_version,
                        department, position, employee_type, current_project, current_location, project_scope,
                        auth_provider, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 1, 0, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        now,
                        now,
                    ),
                )

    def get_user(self, employee_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE employee_id = ?", (employee_id,)).fetchone()
            return self._user_dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY employee_id").fetchall()
            out = []
            for r in rows:
                d = self._user_dict(r)
                d.pop("password_hash", None)
                out.append(d)
            return out

    def upsert_user(self, user: dict[str, Any]) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    employee_id, name, password_hash, role, active, must_change_password, token_version,
                    department, position, employee_type, current_project, current_location, project_scope,
                    auth_provider, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(employee_id) DO UPDATE SET
                    name=excluded.name, role=excluded.role, active=excluded.active,
                    department=excluded.department, position=excluded.position,
                    employee_type=excluded.employee_type, current_project=excluded.current_project,
                    current_location=excluded.current_location, project_scope=excluded.project_scope,
                    updated_at=excluded.updated_at
                """,
                (
                    user["employee_id"],
                    user["name"],
                    user.get("password_hash", "!sso-managed!"),
                    user.get("role", "staff"),
                    1 if user.get("active", True) else 0,
                    1 if user.get("must_change_password", False) else 0,
                    user.get("department", ""),
                    user.get("position", ""),
                    user.get("employee_type", ""),
                    user.get("current_project", ""),
                    user.get("current_location", ""),
                    user.get("project_scope", "CURRENT"),
                    user.get("auth_provider", "local"),
                    now,
                    now,
                ),
            )
        return self.get_user(user["employee_id"])  # type: ignore[return-value]

    def update_user(self, employee_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        existing = self.get_user(employee_id)
        if existing is None:
            raise ValueError("用户不存在")
        now = _utc_now()
        bump = (
            updates.get("active") is False
            or updates.get("role") != existing["role"]
            or updates.get("department") != existing["profile"]["department"]
            or updates.get("current_project") != existing["profile"]["current_project"]
        )
        new_version = existing["token_version"] + (1 if bump else 0)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE users SET name=?, role=?, active=?, token_version=?,
                    department=?, position=?, employee_type=?, current_project=?, current_location=?,
                    project_scope=?, updated_at=?
                WHERE employee_id=?
                """,
                (
                    updates.get("name", existing["name"]),
                    updates.get("role", existing["role"]),
                    1 if updates.get("active", existing["active"]) else 0,
                    new_version,
                    updates.get("department", existing["profile"]["department"]),
                    updates.get("position", existing["profile"]["position"]),
                    updates.get("employee_type", existing["profile"]["employee_type"]),
                    updates.get("current_project", existing["profile"]["current_project"]),
                    updates.get("current_location", existing["profile"]["current_location"]),
                    updates.get("project_scope", existing["profile"]["project_scope"]),
                    now,
                    employee_id,
                ),
            )
        updated = self.get_user(employee_id)
        assert updated is not None
        return updated

    def bump_token_version(self, employee_id: str) -> int:
        with self._connect() as conn:
            conn.execute(
                "UPDATE users SET token_version = token_version + 1, updated_at = ? WHERE employee_id = ?",
                (_utc_now(), employee_id),
            )
            row = conn.execute("SELECT token_version FROM users WHERE employee_id = ?", (employee_id,)).fetchone()
            if not row:
                raise ValueError("用户不存在")
            return int(row["token_version"])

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
            conn.execute(
                """
                INSERT INTO audit_events (
                    id, occurred_at, actor_id, actor_role, source_ip,
                    action, target_type, target_id, outcome, reason, details
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    _utc_now(),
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

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_events ORDER BY occurred_at DESC LIMIT ?", (limit,)).fetchall()
            return [{**dict(r), "details": json.loads(r["details"] or "{}")} for r in rows]
