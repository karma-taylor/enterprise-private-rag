"""Structured chunking & verbatim citation_unit builder.

Preserves table_header and table_row as atomic structured chunks so table rows
carry exact headers, cell maps, and row-level citation_units for verification
and table closure expansion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Literal

from .domain import CitationUnit
from .parsers import ParsedUnit


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class BuiltChunk:
    ordinal: int
    text: str
    section: str
    page: int | None
    chunk_type: Literal["paragraph", "table_header", "table_row"]
    table_id: str | None = None
    row_index: int | None = None
    table_headers: list[str] = field(default_factory=list)
    cells: dict[str, str] = field(default_factory=dict)
    extraction_mode: Literal["text", "table", "ocr"] = "text"
    citation_units: list[CitationUnit] = field(default_factory=list)


def _split_oversized_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        segment = text[start:end].strip()
        if segment:
            parts.append(segment)
        if end >= len(text):
            break
        start += step
    return parts


def build_chunks_with_citations(
    units: list[ParsedUnit],
    source_sha256: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    doc_prefix: str = "DOC",
) -> list[BuiltChunk]:
    """Pack paragraphs into semantic chunks and emit atomic table_header/table_row chunks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    built: list[BuiltChunk] = []
    buf_units: list[ParsedUnit] = []
    buf_section: str | None = None
    buf_page: int | None = None
    buf_mode: Literal["text", "table", "ocr"] = "text"

    def flush_paragraphs() -> None:
        nonlocal buf_units, buf_section, buf_page, buf_mode
        if not buf_units:
            return
        ordinal = len(built) + 1
        chunk_text = "\n".join(u.text.strip() for u in buf_units)
        citations: list[CitationUnit] = []
        cursor = 0
        for idx, u in enumerate(buf_units, start=1):
            t = u.text.strip()
            pos = chunk_text.find(t, cursor)
            if pos < 0:
                pos = cursor
            end = pos + len(t)
            cursor = end
            if u.citable:
                citations.append(
                    CitationUnit(
                        citation_unit_id=f"{doc_prefix}-C{ordinal:04d}-U{idx:02d}",
                        kind="paragraph",
                        start=pos,
                        end=end,
                        text=t,
                        content_sha256=_sha256(t),
                        source_sha256=source_sha256,
                        page=u.page,
                        section=u.section,
                        extraction_mode=u.extraction_mode,
                    )
                )
        built.append(
            BuiltChunk(
                ordinal=ordinal,
                text=chunk_text,
                section=buf_section or "正文",
                page=buf_page,
                chunk_type="paragraph",
                extraction_mode=buf_mode,
                citation_units=citations,
            )
        )
        buf_units, buf_section, buf_page, buf_mode = [], None, None, "text"

    for unit in units:
        text = unit.text.strip()
        if not text:
            continue

        # Table headers and table rows stay atomic so row-level citations and closures remain exact
        if unit.kind in {"table_header", "table_row"}:
            flush_paragraphs()
            ordinal = len(built) + 1
            cid = f"{doc_prefix}-C{ordinal:04d}-U01"
            c_units = (
                [
                    CitationUnit(
                        citation_unit_id=cid,
                        kind=unit.kind,
                        start=0,
                        end=len(text),
                        text=text,
                        content_sha256=_sha256(text),
                        source_sha256=source_sha256,
                        page=unit.page,
                        section=unit.section,
                        table_id=unit.table_id,
                        row_index=unit.row_index,
                        headers=list(unit.headers),
                        cells=dict(unit.cells),
                        extraction_mode="table",
                    )
                ]
                if unit.citable
                else []
            )
            built.append(
                BuiltChunk(
                    ordinal=ordinal,
                    text=text,
                    section=unit.section,
                    page=unit.page,
                    chunk_type=unit.kind,
                    table_id=unit.table_id,
                    row_index=unit.row_index,
                    table_headers=list(unit.headers),
                    cells=dict(unit.cells),
                    extraction_mode="table",
                    citation_units=c_units,
                )
            )
            continue

        # Oversized single paragraph: split into overlapping windows with verbatim unit per window
        if len(text) > chunk_size:
            flush_paragraphs()
            for part in _split_oversized_text(text, chunk_size, chunk_overlap):
                ordinal = len(built) + 1
                c_units = (
                    [
                        CitationUnit(
                            citation_unit_id=f"{doc_prefix}-C{ordinal:04d}-U01",
                            kind="paragraph",
                            start=0,
                            end=len(part),
                            text=part,
                            content_sha256=_sha256(part),
                            source_sha256=source_sha256,
                            page=unit.page,
                            section=unit.section,
                            extraction_mode=unit.extraction_mode,
                        )
                    ]
                    if unit.citable
                    else []
                )
                built.append(
                    BuiltChunk(
                        ordinal=ordinal,
                        text=part,
                        section=unit.section,
                        page=unit.page,
                        chunk_type="paragraph",
                        extraction_mode=unit.extraction_mode,
                        citation_units=c_units,
                    )
                )
            continue

        same_group = (
            buf_section in (None, unit.section)
            and buf_page in (None, unit.page)
            and (not buf_units or buf_mode == unit.extraction_mode)
        )
        proposed_len = sum(len(u.text.strip()) for u in buf_units) + len(buf_units) + len(text)
        if buf_units and (not same_group or proposed_len > chunk_size):
            flush_paragraphs()

        if not buf_units:
            buf_section = unit.section
            buf_page = unit.page
            buf_mode = unit.extraction_mode
        buf_units.append(unit)

    flush_paragraphs()
    return built
