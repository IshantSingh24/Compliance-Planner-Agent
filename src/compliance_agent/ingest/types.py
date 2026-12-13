from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedPage:
    page: int
    text: str
    tables: list[list[list[str]]]
    ocr_patches: int
    is_toc: bool
    is_deleted: bool


@dataclass(frozen=True)
class ClauseSegment:
    clause_id: str
    doc_id: str
    page: int
    seq: int
    section_ref: str
    text: str
    tables_json: str
    ocr_patches: int
    is_toc: bool
    is_deleted: bool
