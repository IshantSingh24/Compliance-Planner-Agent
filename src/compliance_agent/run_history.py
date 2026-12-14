"""SQLite persistence for compliance answers saved from the web UI."""

from contextlib import closing
import datetime as dt
import pathlib
import sqlite3
import uuid

from compliance_agent.contracts import HistoryEntry, HistoryItem, PlanResponse

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    id         TEXT PRIMARY KEY,
    scenario   TEXT NOT NULL,
    response   TEXT NOT NULL,
    cached     INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_created_at ON runs (created_at DESC);
"""


class HistoryStore:
    def __init__(self, db_path: pathlib.Path) -> None:
        self.path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as conn, conn:
            conn.executescript(_DDL)

    def _open(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, scenario: str, response: PlanResponse, cached: bool = False) -> HistoryItem:
        record = HistoryItem(
            id=uuid.uuid4().hex,
            scenario=scenario,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        )
        with closing(self._open()) as conn, conn:
            conn.execute(
                "INSERT INTO runs (id, scenario, response, cached, created_at) VALUES (?, ?, ?, ?, ?)",
                (record.id, scenario, response.model_dump_json(), int(cached), record.created_at),
            )
        return record

    def list(self, limit: int = 200) -> list[HistoryItem]:
        with closing(self._open()) as conn:
            rows = conn.execute(
                "SELECT id, scenario, created_at FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [HistoryItem(id=row[0], scenario=row[1], created_at=row[2]) for row in rows]

    def get(self, run_id: str) -> HistoryEntry | None:
        with closing(self._open()) as conn:
            row = conn.execute(
                "SELECT id, scenario, created_at, response, cached FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return HistoryEntry(
            id=row[0],
            scenario=row[1],
            created_at=row[2],
            response=PlanResponse.model_validate_json(row[3]),
            cached=bool(row[4]),
        )

    def delete(self, run_id: str) -> bool:
        with closing(self._open()) as conn, conn:
            return conn.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0
