from collections import Counter
import concurrent.futures
import multiprocessing
import os
import pathlib
import re

import pymupdf

from compliance_agent.ingest.ocr import extract_low_text_page_ocr, extract_patch_ocr_items
from compliance_agent.ingest.redlines import is_char_struck, strikethrough_rects
from compliance_agent.ingest.types import ExtractedPage

_TOC_DOT_RE = re.compile(r"(?:\.{4,}|…{2,})\s*\d+\s*$")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_PAGE_FURNITURE_RE = re.compile(r"^(?:page\s+\d+\s+of\s+\d+|\d{1,3}|non-confidential)$", re.IGNORECASE)

# Trailing footnote band detected purely by layout font size and vertical page position.
FOOTNOTE_SIZE_GAP = 1.0
FOOTNOTE_MIN_TOP = 0.4


def _dominant_line_size(line_dict: dict) -> float:
    size_counts: Counter[float] = Counter()
    for span in line_dict.get("spans", []):
        size_counts[round(span["size"], 1)] += len(span.get("text", "").strip()) or len(span.get("chars", []))
    return size_counts.most_common(1)[0][0] if size_counts else 0.0


def document_body_size(pdf_doc: pymupdf.Document) -> float:
    """Compute the modal body text font size across all pages."""
    size_counts: Counter[float] = Counter()
    for page in pdf_doc:
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []) if block.get("type") == 0 else []:
                for span in line.get("spans", []):
                    size_counts[round(span["size"], 1)] += len(span["text"].strip())
    return size_counts.most_common(1)[0][0] if size_counts else 0.0


def footnote_start(lines: list[tuple[float, float]], body_size: float) -> int:
    """Return the index where trailing smaller-font footnotes begin."""
    cutoff = len(lines)
    for idx in range(len(lines) - 1, -1, -1):
        top_frac, font_size = lines[idx]
        if font_size and font_size <= body_size - FOOTNOTE_SIZE_GAP and top_frac >= FOOTNOTE_MIN_TOP:
            cutoff = idx
        else:
            break
    return cutoff


def _extract_tables(page: pymupdf.Page) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    try:
        detected = page.find_tables()
    except Exception:
        return tables
    for tbl in detected.tables:
        cleaned_rows = [
            [re.sub(r"\s+", " ", cell or "").strip() for cell in row]
            for row in tbl.extract()
            if any((cell or "").strip() for cell in row)
        ]
        if len(cleaned_rows) >= 2:
            tables.append(cleaned_rows)
    return tables


def _extract_single_pdf_page(page: pymupdf.Page, page_no: int, body_size: float = 0.0) -> ExtractedPage:
    strike_boxes = strikethrough_rects(page)
    word_boxes = page.get_text("words")
    text_items: list[tuple[float, float, str]] = []
    sized_lines: list[tuple[float, float, float, str]] = []

    raw_dict = page.get_text("rawdict")
    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            kept_chars = [
                ch["c"]
                for span in line.get("spans", [])
                for ch in span.get("chars", [])
                if not is_char_struck(ch["bbox"], strike_boxes)
            ]
            line_text = _MULTI_SPACE_RE.sub(" ", "".join(kept_chars)).strip()
            if line_text:
                bbox = line["bbox"]
                sized_lines.append((bbox[1], bbox[0], _dominant_line_size(line), line_text))

    sized_lines.sort(key=lambda item: (round(item[0], 1), item[1]))
    page_height = page.rect.height or 1.0
    while sized_lines and sized_lines[-1][0] / page_height >= 0.85 and _PAGE_FURNITURE_RE.match(sized_lines[-1][3]):
        sized_lines.pop()
    if body_size:
        cut_idx = footnote_start([(top / page_height, sz) for top, _, sz, _ in sized_lines], body_size)
        sized_lines = sized_lines[:cut_idx]
    text_items.extend((top, left, txt) for top, left, _, txt in sized_lines)

    ocr_items, ocr_patches = extract_patch_ocr_items(page, word_boxes)
    text_items.extend(ocr_items)
    text_items.sort(key=lambda item: (round(item[0], 1), item[1]))

    lines = [item[2] for item in text_items]
    content_lines = [ln for ln in lines if not re.fullmatch(r"\d{1,3}", ln)]
    if sum(len(ln) for ln in content_lines) < 300:
        fallback_lines = extract_low_text_page_ocr(page)
        if fallback_lines:
            ocr_patches += 1
            lines.extend(ln for ln in fallback_lines if ln not in lines)
            content_lines = [ln for ln in lines if not re.fullmatch(r"\d{1,3}", ln)]

    is_deleted = len(content_lines) == 0
    is_toc = sum(1 for ln in lines if _TOC_DOT_RE.search(ln)) >= 3
    tables = [] if is_deleted or is_toc else _extract_tables(page)

    return ExtractedPage(
        page=page_no,
        text="\n".join(lines),
        tables=tables,
        ocr_patches=ocr_patches,
        is_toc=is_toc,
        is_deleted=is_deleted,
    )


def _init_pdf_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _extract_pdf_slice(args: tuple[str, int, int, float]) -> list[ExtractedPage]:
    path_str, start_idx, end_idx, body_size = args
    pdf_doc = pymupdf.open(path_str)
    try:
        return [_extract_single_pdf_page(pdf_doc[idx], idx + 1, body_size) for idx in range(start_idx, end_idx)]
    finally:
        pdf_doc.close()


def extract_pdf_pages(path: pathlib.Path) -> list[ExtractedPage]:
    pdf_doc = pymupdf.open(path)
    try:
        total_pages = len(pdf_doc)
        body_size = document_body_size(pdf_doc)
        workers = min(4, max(1, (os.cpu_count() or 2) // 2))
        if total_pages < 16 or workers <= 1:
            return [_extract_single_pdf_page(pdf_doc[idx], idx + 1, body_size) for idx in range(total_pages)]
    finally:
        if "total_pages" in locals() and total_pages >= 16 and workers > 1:
            pdf_doc.close()

    # Keep large-PDF parallel workers closed in the parent handle and fall back cleanly if pools are disallowed.
    batch = 12
    tasks = [
        (str(path), start, min(start + batch, total_pages), body_size)
        for start in range(0, total_pages, batch)
    ]
    try:
        ctx = multiprocessing.get_context("spawn")
        pages: list[ExtractedPage] = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_pdf_worker,
        ) as pool:
            for chunk in pool.map(_extract_pdf_slice, tasks):
                pages.extend(chunk)
        return pages
    except (PermissionError, OSError, BrokenPipeError):
        pdf_doc = pymupdf.open(path)
        try:
            return [_extract_single_pdf_page(pdf_doc[idx], idx + 1, body_size) for idx in range(total_pages)]
        finally:
            pdf_doc.close()
