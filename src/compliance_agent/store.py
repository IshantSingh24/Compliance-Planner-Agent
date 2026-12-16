"""Local passage store (`chunks.jsonl` + `embeddings.npy`) with hybrid BM25 + vector search."""

from dataclasses import asdict, dataclass
import collections
import dataclasses
import hashlib
import json
import pathlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

from compliance_agent.ingest import (
    PassageEmbedder,
    extract_docx_pages,
    extract_pdf_pages,
    segment_page_clauses,
)
from compliance_agent.ingest.chunker import starts_clause
from compliance_agent.manifest import RuleManifest

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEADING_RE = re.compile(
    r"^(?:[A-H]\.|[IVX]{1,4}\.|CHAPTER\s+[IVXLC0-9]+|PART\s+[A-Z0-9IVX]+|Section\s+\d+(?:\.\d+)*[:\-–]?)\s+\S"
)
_NUM_HEADING_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)\.\s+([A-Z]\S.*)$")
_NUM_ONLY_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)\.$")
_NON_TITLE_RE = re.compile(
    r"\b(?:shall|must|will|may|is|are|was|were|has|have|had|can|could|should|would|does|do|did|"
    r"wishes|desirous|receives|exceeding|requires|required|mandated)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TextPassage:
    id: str
    doc: str
    page: int
    section: str
    text: str
    page_starts: tuple[tuple[int, int], ...] = ()
    heading: str = ""
    path: str = ""

    @property
    def pages(self) -> list[int]:
        return [self.page, *(p for _, p in self.page_starts)]

    def page_at(self, index: int) -> int:
        """Return the page number corresponding to character offset `index`."""
        current_page = self.page
        for start_offset, pno in self.page_starts:
            if index >= start_offset:
                current_page = pno
        return current_page


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def passage_text(passage: TextPassage, manifest: RuleManifest) -> str:
    """Assemble searchable text combining document title, section heading, parent path, and body."""
    heading_part = f"{passage.heading} | " if passage.heading else ""
    path_part = f"{passage.path} | " if passage.path else ""
    return f"{manifest.docs[passage.doc].title} | {heading_part}{path_part}{passage.section}\n{passage.text}"


_CLAUSE_NUM_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.(?:\s+(.*))?$")
PATH_TITLE_CHARS = 90


def _with_paths(passages: list[TextPassage]) -> list[TextPassage]:
    """Attach parent clause titles to deeply nested numbered passages for search context."""
    enriched: list[TextPassage] = []
    parent_titles: dict[tuple[str, str], str] = {}
    for item in passages:
        lines = [ln.strip() for ln in item.text.split("[TABLES]")[0].splitlines() if ln.strip()]
        for idx, line in enumerate(lines):
            match = _CLAUSE_NUM_RE.match(line)
            if match is None:
                continue
            rest = match.group(2) or (lines[idx + 1] if idx + 1 < len(lines) and not _CLAUSE_NUM_RE.match(lines[idx + 1]) else "")
            if rest:
                parent_titles[(item.doc, match.group(1))] = rest[:PATH_TITLE_CHARS]
        head = _CLAUSE_NUM_RE.match(lines[0]) if lines else None
        if head is None or "." not in head.group(1):
            enriched.append(item)
            continue
        segments = head.group(1).split(".")
        ancestors = [".".join(segments[:n]) for n in range(1, len(segments))]
        full_path = " > ".join(f"{anc} {parent_titles[(item.doc, anc)]}" for anc in ancestors if (item.doc, anc) in parent_titles)
        enriched.append(dataclasses.replace(item, path=full_path) if full_path else item)
    return enriched


def _headings(lines: list[str]) -> list[str | None]:
    """Identify section heading titles across lines."""
    detected: list[str | None] = []
    for idx, line in enumerate(lines):
        cur = line.strip()
        nxt = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
        if (
            _HEADING_RE.match(cur) is not None
            and len(cur) < 100
            and not cur.endswith((".", ";", ","))
            and not nxt[:1].islower()
        ):
            detected.append(cur.rstrip(":–- "))
        elif _NUM_ONLY_RE.match(cur) and nxt and nxt[0].isupper():
            title_head = re.split(r"\s[-–]\s+(?:As per|For )", nxt)[0].strip()
            if (
                len(title_head) < 95
                and not title_head.endswith((".", ";", ","))
                and not _NON_TITLE_RE.search(title_head)
            ):
                detected.append(f"{cur} {title_head}".rstrip(":–- "))
            else:
                detected.append(None)
        elif (
            (match := _NUM_HEADING_RE.match(cur)) is not None
            and len(cur) < 95
            and not cur.endswith((".", ";", ","))
            and not nxt[:1].islower()
            and (cur.endswith(":") or not _NON_TITLE_RE.search(match.group(2)))
        ):
            detected.append(cur.rstrip(":–- "))
        else:
            detected.append(None)
    return detected


def _with_headings(passages: list[TextPassage]) -> list[TextPassage]:
    """Propagate active section headings across consecutive passages."""
    updated: list[TextPassage] = []
    active_heading = ""
    for item in passages:
        lines = [ln for ln in item.text.split("[TABLES]")[0].splitlines() if ln.strip()]
        titles = _headings(lines)
        opening_title = titles[0] if titles and titles[0] else active_heading
        updated.append(dataclasses.replace(item, heading=opening_title))
        for title in titles:
            if title:
                active_heading = title
    return updated


_SENTENCE_END = (".", ";", ":", "?")


def _running_header(pages_lines: list[list[str]]) -> str | None:
    """Detect repeated top-of-page running header text when present on most pages."""
    top_counts = collections.Counter(lines[0].strip() for lines in pages_lines if lines)
    if not top_counts:
        return None
    candidate, freq = top_counts.most_common(1)[0]
    return candidate if freq >= 3 and freq >= len(pages_lines) / 2 else None


def _join_page_breaks(passages: list[TextPassage], running_hdr: str | None) -> list[TextPassage]:
    """Merge clauses split across page boundaries while preserving per-page character offsets."""
    merged: list[TextPassage] = []
    for item in passages:
        prev = merged[-1] if merged else None
        if prev is not None and prev.doc == item.doc and item.page == prev.pages[-1] + 1 and item.id.endswith(":c0"):
            lines = [ln for ln in item.text.splitlines() if ln.strip()]
            if lines and running_hdr and lines[0].strip() == running_hdr:
                lines = lines[1:]
            tail_text = prev.text.split("[TABLES]")[0].rstrip()
            if lines and "[TABLES]" not in prev.text and not tail_text.endswith(_SENTENCE_END) and not starts_clause(lines[0]):
                continuation = "\n".join(lines)
                start_idx = len(prev.text) + 1
                merged[-1] = dataclasses.replace(
                    prev,
                    text=f"{prev.text}\n{continuation}",
                    page_starts=(*prev.page_starts, (start_idx, item.page)),
                )
                continue
        merged.append(item)
    return merged


def extract_passages(docs_dir: pathlib.Path, manifest: RuleManifest) -> list[TextPassage]:
    """Extract, segment, and enrich passages across all manifest documents."""
    all_passages: list[TextPassage] = []
    for filename in sorted(manifest.docs):
        doc_path = docs_dir / filename
        pages = extract_pdf_pages(doc_path) if doc_path.suffix.lower() == ".pdf" else extract_docx_pages(doc_path)
        header = _running_header([[ln for ln in p.text.splitlines() if ln.strip()] for p in pages])
        doc_passages: list[TextPassage] = []
        for page in pages:
            for seg in segment_page_clauses(doc_path.stem, page):
                if seg.is_deleted or seg.is_toc or not seg.text.strip():
                    continue
                doc_passages.append(TextPassage(id=seg.clause_id, doc=filename, page=seg.page, section=seg.section_ref, text=seg.text))
        all_passages.extend(_with_paths(_with_headings(_join_page_breaks(doc_passages, header))))
    return all_passages


_INDEX_FORMAT_VERSION = "2"


def _current_ocr_engine() -> str:
    import shutil

    return "tesseract" if shutil.which("tesseract") is not None else "none"


def _manifest_digest(docs_dir: pathlib.Path, manifest: RuleManifest) -> str:
    hasher = hashlib.sha256()
    manifest_file = docs_dir / "manifest.yaml"
    if manifest_file.is_file():
        hasher.update(manifest_file.read_bytes())
    else:
        for fn in sorted(manifest.docs):
            entry = manifest.docs[fn]
            hasher.update(f"{fn}:{entry.status}:{entry.date}:{entry.amended_by}:{entry.subordinate_to}\x00".encode())
    return hasher.hexdigest()


def corpus_fingerprint(docs_dir: pathlib.Path, manifest: RuleManifest, embedding_model: str) -> str:
    """Compute a deterministic digest of the corpus files, manifest rules, and embedder name."""
    hasher = hashlib.sha256()
    hasher.update(f"fmt={_INDEX_FORMAT_VERSION}\x00model={embedding_model}\x00".encode())
    hasher.update(b"manifest\x00" + _manifest_digest(docs_dir, manifest).encode() + b"\x00")
    for fn in sorted(manifest.docs):
        doc_path = docs_dir / fn
        hasher.update(fn.encode("utf-8") + b"\x00")
        with doc_path.open("rb") as fp:
            while block := fp.read(65536):
                hasher.update(block)
    return hasher.hexdigest()


def _reuse_unchanged_vectors(
    out_dir: pathlib.Path,
    target_texts: list[str],
    manifest: RuleManifest,
    manifest_sha256: str,
    embedder: PassageEmbedder,
) -> np.ndarray:
    chunks_path = out_dir / "chunks.jsonl"
    vectors_path = out_dir / "embeddings.npy"
    meta_path = out_dir / "meta.json"
    cached_vecs: dict[str, np.ndarray] = {}
    if chunks_path.is_file() and vectors_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("embedding_model") == embedder.model_name
                and meta.get("manifest_sha256") in (None, manifest_sha256)
            ):
                old_passages = [_passage_from_json(json.loads(ln)) for ln in chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                old_matrix = np.load(vectors_path, mmap_mode="r")
                if old_matrix.ndim == 2 and old_matrix.shape == (len(old_passages), embedder.dimensions):
                    cached_vecs = {
                        passage_text(old_p, manifest): np.asarray(old_matrix[idx], dtype=np.float32)
                        for idx, old_p in enumerate(old_passages)
                    }
        except (OSError, ValueError):
            cached_vecs = {}

    if not cached_vecs:
        return np.asarray(embedder.embed_passages(target_texts), dtype=np.float32)

    missing_idx = [i for i, txt in enumerate(target_texts) if txt not in cached_vecs]
    fresh_vecs = embedder.embed_passages([target_texts[i] for i in missing_idx]) if missing_idx else []
    fresh_map = dict(zip(missing_idx, fresh_vecs))
    rows = [
        np.asarray(fresh_map[i], dtype=np.float32) if i in fresh_map else cached_vecs[txt]
        for i, txt in enumerate(target_texts)
    ]
    return np.asarray(rows, dtype=np.float32)


def _load_valid_cached_passages(
    out_dir: pathlib.Path,
    expected_sha256: str,
    embedding_model: str,
    expected_dim: int,
) -> list[TextPassage] | None:
    chunks_path = out_dir / "chunks.jsonl"
    vectors_path = out_dir / "embeddings.npy"
    meta_path = out_dir / "meta.json"
    if not (chunks_path.is_file() and vectors_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if meta.get("embedding_model") != embedding_model:
        return None
    if meta.get("corpus_sha256") != expected_sha256:
        return None
    # Never treat a no-OCR index as current when Tesseract is installed in this environment.
    if _current_ocr_engine() == "tesseract" and meta.get("ocr_engine") != "tesseract":
        return None
    try:
        passages = [_passage_from_json(json.loads(ln)) for ln in chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        vectors = np.load(vectors_path, mmap_mode="r")
    except (OSError, ValueError):
        return None
    if not passages or len(passages) != int(meta.get("chunks", -1)):
        return None
    if vectors.ndim != 2 or vectors.shape != (len(passages), expected_dim):
        return None
    return passages


def write_store(
    out_dir: pathlib.Path,
    passages: list[TextPassage],
    vectors: np.ndarray,
    embedding_model: str,
    *,
    corpus_sha256: str = "",
    manifest_sha256: str = "",
    ocr_engine: str = "none",
) -> None:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape[0] != len(passages):
        raise ValueError(f"{len(passages)} chunks but {matrix.shape[0]} vectors")
    if len(passages):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as fp:
        for item in passages:
            fp.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    np.save(out_dir / "embeddings.npy", matrix)
    meta = {
        "embedding_model": embedding_model,
        "chunks": len(passages),
        "corpus_sha256": corpus_sha256,
        "manifest_sha256": manifest_sha256,
        "ocr_engine": ocr_engine,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))


def build_store(
    docs_dir: pathlib.Path,
    out_dir: pathlib.Path,
    manifest: RuleManifest,
    embedder: PassageEmbedder,
    *,
    force: bool = False,
) -> list[TextPassage]:
    sha256 = corpus_fingerprint(docs_dir, manifest, embedder.model_name)
    manifest_sha = _manifest_digest(docs_dir, manifest)
    if not force:
        cached = _load_valid_cached_passages(out_dir, sha256, embedder.model_name, embedder.dimensions)
        if cached is not None:
            return cached
    passages = extract_passages(docs_dir, manifest)
    texts = [passage_text(p, manifest) for p in passages]
    if force:
        vectors = np.asarray(embedder.embed_passages(texts), dtype=np.float32)
    else:
        vectors = _reuse_unchanged_vectors(out_dir, texts, manifest, manifest_sha, embedder)
    write_store(
        out_dir,
        passages,
        vectors,
        embedder.model_name,
        corpus_sha256=sha256,
        manifest_sha256=manifest_sha,
        ocr_engine=_current_ocr_engine(),
    )
    return passages


def _passage_from_json(row: dict) -> TextPassage:
    row["page_starts"] = tuple(tuple(pair) for pair in row.get("page_starts", ()))
    return TextPassage(**row)


class PassageStore:
    def __init__(self, passages: list[TextPassage], vectors: np.ndarray, embedder: PassageEmbedder, manifest: RuleManifest) -> None:
        self.chunks = passages
        self.by_id = {p.id: p for p in passages}
        hasher = hashlib.sha256()
        for item in passages:
            hasher.update(f"{item.id}\x00{item.text}\x00{item.page_starts}\x00{item.heading}\x00{item.path}\x00".encode())
        self.fingerprint = hasher.hexdigest()[:16]
        self._vectors = vectors
        self._embedder = embedder
        self._bm25 = BM25Okapi([_tokenize(passage_text(p, manifest)) for p in passages])
        doc_rows: dict[str, list[int]] = {}
        for idx, item in enumerate(passages):
            doc_rows.setdefault(item.doc, []).append(idx)
        self._doc_rows = {doc: np.asarray(indices) for doc, indices in doc_rows.items()}

    @classmethod
    def load(cls, index_dir: pathlib.Path, embedder: PassageEmbedder, manifest: RuleManifest) -> "PassageStore":
        meta = json.loads((index_dir / "meta.json").read_text())
        if meta["embedding_model"] != embedder.model_name:
            raise ValueError(
                f"index built with {meta['embedding_model']} but embedder is {embedder.model_name}; re-run ingest"
            )
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as fp:
            passages = [_passage_from_json(json.loads(line)) for line in fp]
        vectors = np.load(index_dir / "embeddings.npy")
        return cls(passages, vectors, embedder, manifest)

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.asarray(self._embedder.embed_query(query), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def catalog(self, manifest: RuleManifest) -> str:
        """Build a concise overview of in-force documents and major section headings."""
        headings_by_doc: dict[str, list[str]] = collections.defaultdict(list)
        seen: dict[str, set[str]] = collections.defaultdict(set)

        def record_heading(doc: str, raw: str) -> None:
            cand = raw.strip()
            if not cand or len(cand) > 85:
                return
            if re.search(r"(?:circular\s+no\.|dated\s+\w+\s+\d+|check$)", cand, re.I):
                return
            if re.search(r"\b(?:by|of|who|to|and|the|for|in|with|from|as|a|an|shall|must|may|will|is|are)$", cand, re.I):
                return
            major = bool(
                re.match(r"^(?:Section\s+\d+:|CHAPTER\s+[IVX]+|[A-H]\.\s+[A-Z]|[IVX]{1,4}\.\s+[A-Z])", cand)
                or (re.match(r"^\d{1,2}\.\s+[A-Z]", cand) and not re.match(r"^\d+\.\d+", cand))
            )
            if not major:
                return
            short_title = re.split(r"\s[-–]\s", cand)[0].rstrip(":–- ")[:48].strip()
            if short_title and short_title not in seen[doc]:
                seen[doc].add(short_title)
                headings_by_doc[doc].append(short_title)

        for item in self.chunks:
            if not manifest.in_force(item.doc):
                continue
            if item.heading:
                record_heading(item.doc, item.heading)
            for line in item.text.split("[TABLES]")[0].splitlines():
                record_heading(item.doc, line)

        summary_lines = []
        for fname in sorted(manifest.docs):
            if not manifest.in_force(fname):
                continue
            meta = manifest.docs[fname]
            top_sections = headings_by_doc[fname][:8]
            sec_str = f" ({'; '.join(top_sections)})" if top_sections else ""
            summary_lines.append(f"- {meta.issuer} {meta.date}: {meta.title[:58]}{sec_str}")
        return "\n".join(summary_lines)

    def search(self, query: str, allowed_docs: set[str], k: int = 8, pool: int = 200) -> list[TextPassage]:
        """Hybrid search over allowed documents fusing normalized BM25 and cosine similarity."""
        doc_mask = np.array([item.doc in allowed_docs for item in self.chunks])
        if not doc_mask.any():
            return []
        bm25_scores = np.where(doc_mask, self._bm25.get_scores(_tokenize(query)), -np.inf)
        cos_scores = np.where(doc_mask, self._vectors @ self.embed_query(query), -np.inf)

        bm25_top = np.argsort(-bm25_scores)[:pool]
        cos_top = np.argsort(-cos_scores)[:pool]
        bm25_peak = max(float(bm25_scores[bm25_top[0]]), 1e-6) if np.isfinite(bm25_scores[bm25_top[0]]) else 1.0
        cos_valid = [int(idx) for idx in cos_top if np.isfinite(cos_scores[idx])]
        cos_floor = float(cos_scores[cos_valid[-1]]) if cos_valid else 0.0
        cos_span = max((float(cos_scores[cos_valid[0]]) - cos_floor) if cos_valid else 1.0, 1e-6)

        blended: dict[int, float] = {}
        for idx in bm25_top:
            if np.isfinite(bm25_scores[idx]) and bm25_scores[idx] > 0:
                blended[int(idx)] = blended.get(int(idx), 0.0) + 0.45 * (float(bm25_scores[idx]) / bm25_peak)
        for idx in cos_valid:
            blended[idx] = blended.get(idx, 0.0) + 0.55 * ((float(cos_scores[idx]) - cos_floor) / cos_span)
        top_indices = sorted(blended, key=blended.__getitem__, reverse=True)[:k]
        return [self.chunks[idx] for idx in top_indices]

    def nearest_in_doc(self, doc: str, query_vec: np.ndarray, k: int = 2) -> list[TextPassage]:
        rows = self._doc_rows.get(doc)
        if rows is None:
            return []
        sims = self._vectors[rows] @ query_vec
        return [self.chunks[int(rows[idx])] for idx in np.argsort(-sims)[:k]]
