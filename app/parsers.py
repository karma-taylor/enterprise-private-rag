"""Enterprise Document Parsers for DOCX and PDF with row-level table provenance.

Upgrades over legacy parsers:
- DOCX tables are parsed in reading order into paired table_header + table_row units
  with explicit table_id, row_index, headers, and cell key-value mapping (citable=True!).
- PDF documents are parsed with pdfplumber to extract structured tables (row-level)
  and surrounding page text, preserving page numbers.
- Pluggable OCRProvider hook for scanned PDFs with explicit extraction_mode="ocr".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
from typing import Literal, Protocol

import httpx


@dataclass(frozen=True)
class ParsedUnit:
    text: str
    section: str = "正文"
    page: int | None = None
    kind: Literal["paragraph", "table_header", "table_row"] = "paragraph"
    table_id: str | None = None
    row_index: int | None = None
    headers: tuple[str, ...] = ()
    cells: dict[str, str] = field(default_factory=dict)
    citable: bool = True
    extraction_mode: Literal["text", "table", "ocr"] = "text"


class OCRProvider(Protocol):
    def extract_page_text(self, pdf_bytes: bytes, page_number: int) -> str: ...


class NullOCRProvider:
    def extract_page_text(self, pdf_bytes: bytes, page_number: int) -> str:
        return ""


class HttpOCRProvider:
    """Optional remote OCR microservice adapter (e.g. PaddleOCR / MinerU / RapidOCR HTTP)."""

    def __init__(self, endpoint: str, timeout: float = 30.0):
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def extract_page_text(self, pdf_bytes: bytes, page_number: int) -> str:
        if not self.endpoint:
            return ""
        resp = httpx.post(
            f"{self.endpoint}/ocr/pdf-page",
            files={"file": ("page.pdf", pdf_bytes, "application/pdf")},
            data={"page": str(page_number)},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return str(resp.json().get("text") or "").strip()


def _clean_cell(value: object) -> str:
    text = str(value or "").replace("\r", "\n")
    return re.sub(r"\s+", " ", text).strip()


def _heading_level(style_name: str) -> int:
    digits = "".join(ch for ch in (style_name or "") if ch.isdigit())
    return max(1, int(digits)) if digits else 1


def _build_table_units(
    rows: list[list[str]],
    *,
    table_id: str,
    section: str,
    page: int | None,
) -> list[ParsedUnit]:
    cleaned_rows = [[_clean_cell(c) for c in row] for row in rows]
    cleaned_rows = [r for r in cleaned_rows if any(cell for cell in r)]
    if not cleaned_rows:
        return []

    raw_headers = cleaned_rows[0]
    headers = tuple(h if h else f"列{idx + 1}" for idx, h in enumerate(raw_headers))
    units: list[ParsedUnit] = [
        ParsedUnit(
            text=" | ".join(headers),
            section=section,
            page=page,
            kind="table_header",
            table_id=table_id,
            row_index=0,
            headers=headers,
            cells={},
            citable=True,
            extraction_mode="table",
        )
    ]

    for r_idx, row in enumerate(cleaned_rows[1:], start=1):
        # Pad or trim row to match header length
        padded = row + [""] * max(0, len(headers) - len(row))
        cells: dict[str, str] = {}
        pairs: list[str] = []
        for col_name, val in zip(headers, padded[: len(headers)]):
            if val:
                cells[col_name] = val
                pairs.append(f"{col_name}: {val}")
        if not pairs:
            continue
        units.append(
            ParsedUnit(
                text=" | ".join(pairs),
                section=section,
                page=page,
                kind="table_row",
                table_id=table_id,
                row_index=r_idx,
                headers=headers,
                cells=cells,
                citable=True,
                extraction_mode="table",
            )
        )
    return units


def parse_docx(payload: bytes) -> list[ParsedUnit]:
    """Parse DOCX in true document reading order (paragraphs & row-level tables)."""
    from docx import Document
    from docx.document import Document as _Doc
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc: _Doc = Document(BytesIO(payload))
    headings: list[str] = []
    units: list[ParsedUnit] = []
    table_seq = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading") or re.match(r"^标题\s*\d+$", style_name):
                level = _heading_level(style_name)
                headings[level - 1 :] = [text]
            else:
                units.append(
                    ParsedUnit(
                        text=text,
                        section=" / ".join(headings) or "正文",
                        page=None,
                        kind="paragraph",
                        citable=True,
                        extraction_mode="text",
                    )
                )
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            table_seq += 1
            table_id = f"DOCX-T{table_seq:02d}"
            raw_rows = [[cell.text for cell in row.cells] for row in table.rows]
            units.extend(
                _build_table_units(
                    raw_rows,
                    table_id=table_id,
                    section=" / ".join(headings) or "正文",
                    page=None,
                )
            )

    if not units:
        raise ValueError("DOCX 中未提取到可入库文本或表格")
    return units


def _split_text_blocks(raw_text: str) -> list[str]:
    blocks: list[str] = []
    for raw_block in re.split(r"\n\s*\n", raw_text or ""):
        lines = [
            line.strip()
            for line in raw_block.splitlines()
            if line.strip() and not re.fullmatch(r"[-—–]\s*\d+\s*[-—–]", line.strip())
        ]
        if not lines:
            continue
        merged = "\n".join(lines)
        # Split long paragraphs at clear sentence boundaries while preserving short lines
        if len(merged) <= 450:
            blocks.append(merged)
        else:
            for sentence in re.split(r"(?<=[。！？])", merged):
                s = sentence.strip()
                if s:
                    blocks.append(s)
    return blocks


def parse_pdf(payload: bytes, ocr_provider: OCRProvider | None = None) -> list[ParsedUnit]:
    """Parse PDF with pdfplumber (row-level tables + page text) and optional OCR fallback."""
    import pdfplumber

    ocr = ocr_provider or NullOCRProvider()
    units: list[ParsedUnit] = []
    table_seq = 0
    current_section = "正文"
    heading_re = re.compile(r"^(?:第[一二三四五六七八九十百0-9]+章\s+\S+)")

    with pdfplumber.open(BytesIO(payload)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            found_tables = page.find_tables() or []
            table_bboxes = [t.bbox for t in found_tables]

            # 1. Extract non-table text on this page
            if table_bboxes:
                def _outside_tables(obj: dict) -> bool:
                    x0, top = obj.get("x0", 0), obj.get("top", 0)
                    for bx0, btop, bx1, bbottom in table_bboxes:
                        if bx0 - 1 <= x0 <= bx1 + 1 and btop - 1 <= top <= bbottom + 1:
                            return False
                    return True

                filtered_page = page.filter(_outside_tables)
                page_text = filtered_page.extract_text() or ""
            else:
                page_text = page.extract_text() or ""

            extraction_mode: Literal["text", "ocr"] = "text"
            if not page_text.strip() and not found_tables:
                ocr_text = ocr.extract_page_text(payload, page_num)
                if ocr_text.strip():
                    page_text = ocr_text
                    extraction_mode = "ocr"

            for block in _split_text_blocks(page_text):
                first_line = block.splitlines()[0].strip()
                if heading_re.match(first_line) and len(first_line) <= 40:
                    current_section = first_line
                units.append(
                    ParsedUnit(
                        text=block,
                        section=current_section,
                        page=page_num,
                        kind="paragraph",
                        citable=True,
                        extraction_mode=extraction_mode,
                    )
                )

            # 2. Extract structured row-level tables on this page
            for table_obj in found_tables:
                raw_rows = table_obj.extract() or []
                if not raw_rows:
                    continue
                table_seq += 1
                table_id = f"PDF-P{page_num:03d}-T{table_seq:02d}"
                units.extend(
                    _build_table_units(
                        [[_clean_cell(c) for c in row] for row in raw_rows],
                        table_id=table_id,
                        section=current_section,
                        page=page_num,
                    )
                )

    if not units:
        raise ValueError("PDF 中未提取到文本或表格；若为扫描件请启用 OCR 服务")
    return units


def parse_document(
    filename: str,
    payload: bytes,
    ocr_provider: OCRProvider | None = None,
) -> list[ParsedUnit]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".docx":
        return parse_docx(payload)
    if suffix == ".pdf":
        return parse_pdf(payload, ocr_provider=ocr_provider)
    raise ValueError(f"不支持的文件类型：{suffix}（仅支持 .docx 与 .pdf）")
