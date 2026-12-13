import pathlib
import re

import docx

from compliance_agent.ingest.types import ExtractedPage

_MULTI_SPACE_RE = re.compile(r" {2,}")
_BREAK_TYPE_ATTR = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type"


def _is_page_break(xml_node: object) -> bool:
    return xml_node.tag.endswith("}lastRenderedPageBreak") or (
        xml_node.tag.endswith("}br") and xml_node.get(_BREAK_TYPE_ATTR) == "page"
    )


def _split_paragraph_on_breaks(element: object) -> list[str | None]:
    """Split paragraph text at explicit or rendered page breaks (`None` marks a break)."""
    segments: list[str | None] = []
    buf: list[str] = []
    for node in element.iter():
        if _is_page_break(node):
            segments.append("".join(buf))
            segments.append(None)
            buf = []
        elif node.tag.endswith("}t") and node.text:
            buf.append(node.text)
        elif node.tag.endswith("}tab"):
            buf.append("\t")
        elif node.tag.endswith("}br") or node.tag.endswith("}cr"):
            buf.append("\n")
    segments.append("".join(buf))
    return segments


def extract_docx_pages(path: pathlib.Path) -> list[ExtractedPage]:
    document = docx.Document(path)
    lines_by_page: dict[int, list[str]] = {1: []}
    tables_by_page: dict[int, list[list[list[str]]]] = {}
    page_num = 1

    para_lookup = {p._element: p for p in document.paragraphs}
    table_lookup = {t._element: t for t in document.tables}

    for body_node in document.element.body:
        if body_node in para_lookup:
            for fragment in _split_paragraph_on_breaks(body_node):
                if fragment is None:
                    if lines_by_page.get(page_num):
                        page_num += 1
                        lines_by_page.setdefault(page_num, [])
                    continue
                cleaned = _MULTI_SPACE_RE.sub(" ", fragment).strip()
                if cleaned:
                    lines_by_page.setdefault(page_num, []).append(cleaned)
        elif body_node in table_lookup:
            table_rows = [
                [_MULTI_SPACE_RE.sub(" ", cell.text).strip() for cell in row.cells]
                for row in table_lookup[body_node].rows
            ]
            table_rows = [row for row in table_rows if any(row)]
            if table_rows:
                tables_by_page.setdefault(page_num, []).append(table_rows)
                for row in table_rows:
                    lines_by_page.setdefault(page_num, []).append(" | ".join(row))

    return [
        ExtractedPage(
            page=pno,
            text="\n".join(lines_by_page[pno]),
            tables=tables_by_page.get(pno, []),
            ocr_patches=0,
            is_toc=False,
            is_deleted=len(lines_by_page[pno]) == 0,
        )
        for pno in sorted(lines_by_page)
    ]
