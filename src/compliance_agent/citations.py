"""Deterministic quote matching against indexed regulatory passages."""

import re

from rapidfuzz import fuzz

_QUOTE_TRANSLATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_WHITESPACE_RE = re.compile(r"\s+")
_ELLIPSIS_RE = re.compile(r"\s*(?:\.{3,}|…)\s*")

MIN_QUOTE_CHARS = 12
MIN_PART_CHARS = 4
FUZZY_THRESHOLD = 90


def _normalize_text(raw: str) -> str:
    return _WHITESPACE_RE.sub(" ", raw.translate(_QUOTE_TRANSLATION)).strip()


def _locate_segment(fragment: str, source_lower: str, offset: int) -> tuple[int, int] | None:
    """Find a quote fragment in `source_lower` at or after `offset`, allowing minor OCR noise."""
    hit_idx = source_lower.find(fragment, offset)
    if hit_idx != -1:
        return hit_idx, hit_idx + len(fragment)
    window = source_lower[offset:]
    if len(window) < len(fragment) * 0.9:
        return None
    alignment = fuzz.partial_ratio_alignment(fragment, window, score_cutoff=FUZZY_THRESHOLD)
    if alignment is None:
        return None
    return offset + alignment.dest_start, offset + alignment.dest_end


def _flatten_with_index_map(raw: str) -> tuple[str, list[int]]:
    """Collapse whitespace while retaining a character map back to indices in `raw`."""
    out_chars: list[str] = []
    index_map: list[int] = []
    saw_space = False
    for idx, ch in enumerate(raw):
        if ch.isspace():
            saw_space = bool(out_chars)
            continue
        if saw_space:
            out_chars.append(" ")
            index_map.append(idx - 1)
            saw_space = False
        out_chars.append(ch.translate(_QUOTE_TRANSLATION))
        index_map.append(idx)
    return "".join(out_chars), index_map


def locate_quote(quote: str, source_text: str) -> tuple[str, int] | None:
    """Return `(verbatim_span, source_start_index)` if `quote` matches `source_text`, else None."""
    segments = [seg.lower().strip(" .\"'") for seg in _ELLIPSIS_RE.split(_normalize_text(quote))]
    segments = [seg for seg in segments if len(seg) >= MIN_PART_CHARS]
    if not segments or sum(len(seg) for seg in segments) < MIN_QUOTE_CHARS:
        return None

    flattened, index_map = _flatten_with_index_map(source_text)
    lowered = flattened.lower()

    matched_spans: list[str] = []
    first_idx: int | None = None
    cursor = 0
    for seg in segments:
        span_bounds = _locate_segment(seg, lowered, cursor)
        if span_bounds is None:
            return None
        start_pos, end_pos = span_bounds
        excerpt = flattened[start_pos:end_pos]
        leading_ws = len(excerpt) - len(excerpt.lstrip())
        if first_idx is None:
            first_idx = index_map[min(start_pos + leading_ws, len(index_map) - 1)]
        matched_spans.append(excerpt.strip())
        cursor = end_pos
    return " … ".join(matched_spans), first_idx if first_idx is not None else 0


def match_quote(quote: str, source_text: str) -> str | None:
    """Return the matched verbatim text from `source_text` or None if not present."""
    match = locate_quote(quote, source_text)
    return match[0] if match else None
