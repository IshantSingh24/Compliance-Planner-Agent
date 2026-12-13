"""Regulatory corpus precedence rules loaded from documents/manifest.yaml."""

from dataclasses import dataclass, replace
import datetime as dt
import pathlib

import yaml


@dataclass(frozen=True)
class AmendmentRef:
    by: str
    scope: str


@dataclass(frozen=True)
class DocumentMeta:
    file: str
    issuer: str
    kind: str
    ref: str
    date: str
    title: str
    status: str
    superseded_by: str | None
    amended_by: tuple[AmendmentRef, ...]
    subordinate_to: tuple[str, ...]
    note: str


class RuleManifest:
    def __init__(self, as_of: str, docs: dict[str, DocumentMeta]) -> None:
        self.as_of = as_of
        self.docs = docs

    def __contains__(self, filename: str) -> bool:
        return filename in self.docs

    def in_force(self, filename: str) -> bool:
        """Return True when `filename` is issued on/before `self.as_of` and not yet superseded."""
        entry = self.docs[filename]
        if entry.date > self.as_of or entry.status not in {"in_force", "uncertain", "superseded"}:
            return False
        if entry.status == "superseded":
            return bool(entry.superseded_by and self.docs[entry.superseded_by].date > self.as_of)
        return True

    def uncertain(self, filename: str) -> bool:
        return self.docs[filename].status == "uncertain"

    def annotation(self, filename: str) -> str:
        """Build a concise precedence annotation attached to each retrieved source header."""
        entry = self.docs[filename]
        details = [f"{entry.issuer} {entry.kind.replace('_', ' ')} dated {entry.date}"]
        for amend in entry.amended_by:
            if self.in_force(amend.by):
                details.append(f"amended by {amend.by} ({amend.scope}); the amending document prevails on conflict")
        for parent_doc in entry.subordinate_to:
            if self.docs[parent_doc].date <= self.as_of:
                details.append(f"lower authority than {parent_doc}")
        if entry.status == "uncertain":
            details.append(
                "STATUS UNCERTAIN: never prevails over an in-force circular or regulation; if a point "
                "rests on this document alone, say so in the answer"
            )
        if entry.note:
            details.append(entry.note)
        return "; ".join(details)

    def _display_name(self, filename: str) -> str:
        entry = self.docs[filename]
        return f"{entry.issuer} {entry.kind.replace('_', ' ')} {entry.ref} dated {entry.date}"

    def relied_on(self, filename: str) -> str | None:
        """Return a summary note explaining what `filename` supersedes or amends."""
        if not self.in_force(filename):
            return None
        relations = [f"replaces {self._display_name(item.file)}" for item in self.docs.values() if item.superseded_by == filename]
        relations += [
            f"amends {self._display_name(item.file)} ({amend.scope})"
            for item in self.docs.values()
            for amend in item.amended_by
            if amend.by == filename
        ]
        if not relations:
            return None
        return f"Relied on {self._display_name(filename)}, which {' and '.join(relations)}; it prevails where they differ."


def load_manifest(path: str | pathlib.Path, as_of_date: str | None = None) -> RuleManifest:
    manifest_file = pathlib.Path(path)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"manifest not found at {manifest_file}; check MANIFEST_PATH / DOCUMENTS_DIR")
    try:
        payload = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in manifest {manifest_file}: {exc}") from exc
    if not isinstance(payload, dict) or "as_of" not in payload or not isinstance(payload.get("documents"), list):
        raise ValueError(f"manifest {manifest_file} must define 'as_of' and a 'documents' list")

    effective_date = as_of_date or (
        payload["as_of"].isoformat() if isinstance(payload["as_of"], dt.date) else str(payload["as_of"])
    )
    try:
        effective_date = dt.datetime.strptime(effective_date, "%Y-%m-%d").date().isoformat()
    except ValueError as exc:
        raise ValueError(f"manifest {manifest_file}: invalid as_of date {effective_date!r} (expected YYYY-MM-DD)") from exc

    catalog: dict[str, DocumentMeta] = {}
    for row in payload["documents"]:
        status = row.get("status", "in_force")
        if status not in {"in_force", "uncertain", "superseded"}:
            raise ValueError(f"{row['file']}: unknown status {status!r}")
        catalog[row["file"]] = DocumentMeta(
            file=row["file"],
            issuer=row["issuer"],
            kind=row["kind"],
            ref=row.get("ref", ""),
            date=str(row["date"]),
            title=row["title"],
            status=status,
            superseded_by=row.get("superseded_by"),
            amended_by=tuple(AmendmentRef(item["file"], item["scope"]) for item in row.get("amended_by", [])),
            subordinate_to=tuple(row.get("subordinate_to", [])),
            note=row.get("note", ""),
        )

    for row in payload["documents"]:
        for source_file in row.get("reproduces", []):
            if source_file not in catalog:
                raise ValueError(f"{row['file']}: reproduces unknown document {source_file}")
        catalog[row["file"]] = _inherit_reproduced_amendments(catalog[row["file"]], row.get("reproduces", []), catalog)

    for entry in catalog.values():
        linked = [amend.by for amend in entry.amended_by] + list(entry.subordinate_to)
        if entry.superseded_by:
            linked.append(entry.superseded_by)
        for target in linked:
            if target not in catalog:
                raise ValueError(f"{entry.file}: references unknown document {target}")
        if (entry.status == "superseded") != bool(entry.superseded_by):
            raise ValueError(f"{entry.file}: status 'superseded' and superseded_by must go together")
    return RuleManifest(as_of=effective_date, docs=catalog)


def _inherit_reproduced_amendments(
    doc_entry: DocumentMeta, reproduces: list[str], catalog: dict[str, DocumentMeta]
) -> DocumentMeta:
    """Propagate post-publication amendments from reproduced circulars onto consolidated documents."""
    existing_amenders = {amend.by for amend in doc_entry.amended_by}
    inherited: list[AmendmentRef] = []
    for source_file in reproduces:
        for amend in catalog[source_file].amended_by:
            if amend.by in catalog and catalog[amend.by].date > doc_entry.date and amend.by not in existing_amenders:
                existing_amenders.add(amend.by)
                inherited.append(
                    AmendmentRef(amend.by, f"{amend.scope} (in the text this document repeats from {source_file})")
                )
    if not inherited:
        return doc_entry
    return replace(doc_entry, amended_by=doc_entry.amended_by + tuple(inherited))
