import json
import re

from compliance_agent.ingest.types import ClauseSegment, ExtractedPage

_CLAUSE_START_RE = re.compile(
    r"^(?:"
    r"(?:Section|CHAPTER|Annexure|Reg(?:ulation)?\.?)\s+[A-Z0-9IVX]+(?:\.[0-9]+)*\b"
    r"|[A-Z]\.\d+(?:\.\d+)*\.?(?=\s|$)"
    r"|\d+(?:\.\d+){1,5}\.?(?=\s|$)"
    r"|Q\d+\b"
    r"|\((?:[ivx]{1,5}|[a-z]{1,2}|\d{1,2})\)(?=\s)"
    r"|(?:\d{1,2}|[a-z]|[ivx]{1,5})[.)](?=\s)"
    r")",
    re.IGNORECASE,
)
_SENTENCE_END = (".", ";", ":")
MIN_CLAUSE_CHARS = 500


def starts_clause(line: str) -> bool:
    """Return True if `line` opens a numbered or lettered regulatory clause."""
    return bool(_CLAUSE_START_RE.match(line.strip()))


def _format_table_markdown(table: list[list[str]], max_chars: int = 1600) -> list[str]:
    """Render a table as bounded markdown block(s), repeating the header when split."""
    if not table:
        return []
    header = " | ".join(table[0])
    divider = " | ".join("---" for _ in table[0])
    body_rows = [" | ".join(row) for row in table[1:]]
    if not body_rows:
        return [f"{header}\n{divider}"]
    blocks: list[str] = []
    prefix = f"{header}\n{divider}"
    cur_rows: list[str] = []
    cur_len = len(prefix)
    for row in body_rows:
        if cur_rows and cur_len + 1 + len(row) > max_chars:
            blocks.append("\n".join([prefix, *cur_rows]))
            cur_rows = [row]
            cur_len = len(prefix) + 1 + len(row)
        else:
            cur_rows.append(row)
            cur_len += 1 + len(row)
    if cur_rows:
        blocks.append("\n".join([prefix, *cur_rows]))
    return blocks


def segment_page_clauses(
    doc_id: str,
    page_ext: ExtractedPage,
    max_chars: int = 1600,
    min_chars: int = MIN_CLAUSE_CHARS,
    min_lines: int = 0,
) -> list[ClauseSegment]:
    if page_ext.is_deleted:
        return [
            ClauseSegment(
                clause_id=f"{doc_id}:p{page_ext.page}:c0",
                doc_id=doc_id,
                page=page_ext.page,
                seq=0,
                section_ref="",
                text="",
                tables_json="[]",
                ocr_patches=page_ext.ocr_patches,
                is_toc=page_ext.is_toc,
                is_deleted=True,
            )
        ]

    lines = [ln for ln in page_ext.text.splitlines() if ln.strip()]
    buckets: list[tuple[str, list[str]]] = []
    cur_ref = f"p{page_ext.page}"
    cur_lines: list[str] = []

    for ln in lines:
        match = _CLAUSE_START_RE.match(ln)
        cur_len = sum(len(item) + 1 for item in cur_lines)
        if match and cur_lines and (cur_len >= min_chars or (min_lines and len(cur_lines) >= min_lines)):
            buckets.append((cur_ref, cur_lines))
            cur_ref = match.group(0).rstrip(".")
            cur_lines = [ln]
        else:
            if match and not cur_lines:
                cur_ref = match.group(0).rstrip(".")
            if cur_len + len(ln) > max_chars and cur_lines:
                split_at = len(cur_lines)
                for idx in range(len(cur_lines) - 1, len(cur_lines) // 2 - 1, -1):
                    if cur_lines[idx].rstrip().endswith(_SENTENCE_END):
                        split_at = idx + 1
                        break
                buckets.append((cur_ref, cur_lines[:split_at]))
                cur_lines = [*cur_lines[split_at:], ln]
            else:
                cur_lines.append(ln)

    if cur_lines:
        buckets.append((cur_ref, cur_lines))

    if not buckets:
        buckets.append((f"p{page_ext.page}", [page_ext.text.strip()]))

    tables_json = json.dumps(page_ext.tables, ensure_ascii=False)
    table_blocks: list[str] = []
    if page_ext.tables and not page_ext.is_toc:
        for tbl in page_ext.tables:
            table_blocks.extend(_format_table_markdown(tbl, max_chars=max_chars))

    segments: list[ClauseSegment] = []
    for seq_idx, (sec_ref, chunk_lines) in enumerate(buckets):
        body = "\n".join(chunk_lines)
        inline_table = (
            seq_idx == len(buckets) - 1
            and len(table_blocks) == 1
            and len(body) + len(f"\n\n[TABLES]\n{table_blocks[0]}") <= max_chars
        )
        if inline_table:
            body = f"{body}\n\n[TABLES]\n{table_blocks[0]}"
        segments.append(
            ClauseSegment(
                clause_id=f"{doc_id}:p{page_ext.page}:c{seq_idx}",
                doc_id=doc_id,
                page=page_ext.page,
                seq=seq_idx,
                section_ref=sec_ref,
                text=body,
                tables_json=tables_json if inline_table else "[]",
                ocr_patches=page_ext.ocr_patches if seq_idx == 0 else 0,
                is_toc=page_ext.is_toc,
                is_deleted=False,
            )
        )
    if table_blocks and not (len(table_blocks) == 1 and segments and "[TABLES]" in segments[-1].text):
        trailing_ref = buckets[-1][0]
        for t_idx, block in enumerate(table_blocks):
            seq_idx = len(segments)
            segments.append(
                ClauseSegment(
                    clause_id=f"{doc_id}:p{page_ext.page}:c{seq_idx}",
                    doc_id=doc_id,
                    page=page_ext.page,
                    seq=seq_idx,
                    section_ref=trailing_ref,
                    text=f"[TABLES]\n{block}",
                    tables_json=tables_json if t_idx == 0 else "[]",
                    ocr_patches=0,
                    is_toc=page_ext.is_toc,
                    is_deleted=False,
                )
            )
    return segments
