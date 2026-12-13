"""SQLite storage for sessions, raw turns, and workflow state."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT,
    active_document_ids_json TEXT,
    context_limit_tokens INTEGER NOT NULL DEFAULT 256000,
    buffer_ratio REAL NOT NULL DEFAULT 0.15,
    status TEXT NOT NULL DEFAULT 'active',
    metadata_json TEXT,
    created_at TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS conversation_turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    seq INTEGER NOT NULL,
    request_ref TEXT,
    job_id TEXT,
    question TEXT NOT NULL,
    answer_text TEXT,
    route TEXT,
    mode TEXT NOT NULL,
    document_scope_json TEXT,
    final_review_json TEXT,
    comparison_memory_json TEXT,
    evidence_report_json TEXT,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error_message TEXT,
    notice TEXT,
    created_at TEXT,
    finished_at TEXT,
    UNIQUE (session_id, seq)
);
CREATE TABLE IF NOT EXISTS session_compactions (
    compaction_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    through_seq INTEGER NOT NULL,
    trigger_reason TEXT NOT NULL,
    context_limit_tokens INTEGER NOT NULL,
    buffer_ratio REAL NOT NULL,
    threshold_tokens INTEGER NOT NULL,
    tokens_before INTEGER NOT NULL,
    tokens_after INTEGER NOT NULL,
    summary_text TEXT NOT NULL,
    handoff_items_json TEXT NOT NULL,
    model_used TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS workflow_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    session_id TEXT REFERENCES sessions(session_id),
    request_ref TEXT,
    workflow_name TEXT NOT NULL,
    step_name TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    status TEXT NOT NULL,
    state_json TEXT NOT NULL,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS job_snapshots (
    job_id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES sessions(session_id),
    status TEXT NOT NULL,
    job_json TEXT NOT NULL,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS sessions_by_status ON sessions(status, updated_at DESC);
CREATE INDEX IF NOT EXISTS compactions_by_session ON session_compactions(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS checkpoints_by_job ON workflow_checkpoints(job_id, created_at DESC);
CREATE INDEX IF NOT EXISTS checkpoints_by_session ON workflow_checkpoints(session_id, created_at DESC);

-- Raw turns stay immutable. Only delete_session() may remove them, after it marks the whole
-- session 'deleting' in the same transaction. Recreated on every init so older stores upgrade.
DROP TRIGGER IF EXISTS protect_turn_delete;
CREATE TRIGGER protect_turn_delete
BEFORE DELETE ON conversation_turns
WHEN NOT EXISTS (SELECT 1 FROM sessions WHERE session_id = OLD.session_id AND status = 'deleting')
BEGIN
    SELECT RAISE(ABORT, 'conversation turns cannot be deleted');
END;

CREATE TRIGGER IF NOT EXISTS protect_turn_update
BEFORE UPDATE ON conversation_turns
WHEN OLD.status NOT IN ('queued', 'running')
    OR NEW.turn_id IS NOT OLD.turn_id
    OR NEW.session_id IS NOT OLD.session_id
    OR NEW.seq IS NOT OLD.seq
    OR NEW.question IS NOT OLD.question
    OR NEW.created_at IS NOT OLD.created_at
BEGIN
    SELECT RAISE(ABORT, 'conversation turn is immutable');
END;

-- SQLite can bypass DELETE triggers during INSERT OR REPLACE.
CREATE TRIGGER IF NOT EXISTS protect_turn_replace
BEFORE INSERT ON conversation_turns
WHEN EXISTS (SELECT 1 FROM conversation_turns WHERE turn_id = NEW.turn_id)
    OR EXISTS (SELECT 1 FROM conversation_turns WHERE session_id = NEW.session_id AND seq = NEW.seq)
BEGIN
    SELECT RAISE(ABORT, 'conversation turns cannot be replaced');
END;
COMMIT;
"""

_UNCONDITIONAL = object()
_LATEST_COMPACTION = """
SELECT * FROM session_compactions WHERE session_id = ?
ORDER BY created_at DESC, rowid DESC
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _record(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    return {
        name.removesuffix("_json"): json.loads(value) if name.endswith("_json") and value is not None else value
        for name, value in dict(row).items()
    }


def _list_turns(conn: sqlite3.Connection, session_id: str, after_seq: int | None) -> list[dict]:
    sql = "SELECT * FROM conversation_turns WHERE session_id = ?"
    parameters = (session_id,)
    if after_seq is not None:
        sql += " AND seq > ?"
        parameters += (after_seq,)
    return [_record(row) for row in conn.execute(sql + " ORDER BY seq", parameters)]


def _document_items(scope) -> list[dict]:
    if isinstance(scope, dict) and ("documents" in scope or "document_ids" in scope):
        scope = scope.get("documents", scope.get("document_ids"))
    entries = scope if isinstance(scope, (list, tuple)) else [scope]
    documents = []
    for item in entries:
        if isinstance(item, str):
            fields = {"document_id": item}
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            fields = dict(document_id=item[0], version=item[1])
        elif isinstance(item, dict):
            fields = dict(
                document_id=item.get("document_id") or item.get("document_key") or item.get("id") or item.get("doc_id"),
                title=item.get("title") or item.get("document_title"),
                version=item.get("version") or item.get("document_version") or item.get("version_sha256"),
            )
        else:
            continue
        if isinstance(fields["document_id"], str) and fields["document_id"]:
            documents.append({key: value for key, value in fields.items() if isinstance(value, str) and value})
    return documents


def _latest_documents(conn: sqlite3.Connection, session_id: str) -> list[dict]:
    row = conn.execute(
        """SELECT COALESCE((
               SELECT document_scope_json FROM conversation_turns
               WHERE session_id = sessions.session_id AND document_scope_json <> 'null'
               ORDER BY seq DESC LIMIT 1
           ), active_document_ids_json)
           FROM sessions WHERE session_id = ?""",
        (session_id,),
    ).fetchone()
    return _document_items(json.loads(row[0])) if row and row[0] else []


def _finish_turn_row(
    conn, turn_id, *, now, status, answer_text=None, route=None, final_review=None,
    comparison_memory=None, evidence_report=None, error_message=None, notice=None, token_estimate=None,
) -> sqlite3.Row | None:
    return conn.execute(
        """UPDATE conversation_turns SET status = ?, answer_text = ?, route = ?, final_review_json = ?,
               comparison_memory_json = ?, evidence_report_json = ?, error_message = ?, notice = ?,
               token_estimate = COALESCE(?, token_estimate), finished_at = ?
           WHERE turn_id = ? AND status IN ('queued', 'running') RETURNING *""",
        (status, answer_text, route, _json(final_review), _json(comparison_memory), _json(evidence_report),
         error_message, notice, token_estimate, now, turn_id),
    ).fetchone()


def _upsert_job_snapshot(conn, job_id, job: dict, *, session_id, updated_at) -> None:
    conn.execute(
        """INSERT INTO job_snapshots(job_id, session_id, status, job_json, updated_at)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(job_id) DO UPDATE SET session_id = excluded.session_id, status = excluded.status,
               job_json = excluded.job_json, updated_at = excluded.updated_at""",
        (job_id, session_id, job["status"], _json(job), updated_at),
    )


class SessionStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def _write(self):
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            with conn:
                yield conn

    def _one(self, sql: str, parameters: tuple) -> dict | None:
        with closing(self._connect()) as conn:
            return _record(conn.execute(sql, parameters).fetchone())

    def _all(self, sql: str, parameters: tuple) -> list[dict]:
        with closing(self._connect()) as conn:
            return [_record(row) for row in conn.execute(sql, parameters)]

    def init(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)

    def create_session(
        self, *, title=None, active_document_ids=(), context_limit_tokens=256000,
        buffer_ratio=0.15, metadata=None, session_id=None,
    ) -> dict:
        session_id = session_id if session_id is not None else f"s_{uuid4().hex[:24]}"
        with self._write() as conn:
            now = _now()
            row = conn.execute(
                """INSERT INTO sessions(session_id, title, active_document_ids_json, context_limit_tokens,
                                        buffer_ratio, metadata_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?) RETURNING *""",
                (session_id, title, _json(list(active_document_ids)), context_limit_tokens,
                 buffer_ratio, _json(metadata), now, now),
            ).fetchone()
            return _record(row)

    def list_sessions(self, *, status="active", limit=100) -> list[dict]:
        return self._all(
            "SELECT * FROM sessions WHERE status = ? ORDER BY updated_at DESC, rowid DESC LIMIT ?",
            (status, limit),
        )

    def get_session(self, session_id) -> dict | None:
        return self._one("SELECT * FROM sessions WHERE session_id = ?", (session_id,))

    def update_session(
        self, session_id, *, title=None, status=None, active_document_ids=None, metadata=None,
    ) -> dict | None:
        if status is not None and status not in ("active", "archived"):
            raise ValueError(f"invalid session status: {status}")
        if all(value is None for value in (title, status, active_document_ids, metadata)):
            return self.get_session(session_id)
        with self._write() as conn:
            row = conn.execute(
                """UPDATE sessions SET title = COALESCE(?, title), status = COALESCE(?, status),
                       active_document_ids_json = COALESCE(?, active_document_ids_json),
                       metadata_json = COALESCE(?, metadata_json), updated_at = ?
                   WHERE session_id = ? RETURNING *""",
                (title, status, _json(list(active_document_ids)) if active_document_ids is not None else None,
                 _json(metadata) if metadata is not None else None, _now(), session_id),
            ).fetchone()
            return _record(row)

    @staticmethod
    def _session_job_ids(conn, session_id) -> list[str]:
        return sorted({row[0] for row in conn.execute(
            """SELECT job_id FROM conversation_turns WHERE session_id = ? AND job_id IS NOT NULL
               UNION SELECT job_id FROM job_snapshots WHERE session_id = ?
               UNION SELECT job_id FROM workflow_checkpoints WHERE session_id = ?""",
            (session_id, session_id, session_id))})

    def session_job_ids(self, session_id) -> list[str]:
        with closing(self._connect()) as conn:
            return self._session_job_ids(conn, session_id)

    def delete_session(self, session_id) -> bool:
        """Delete a whole session and everything recorded for it in one transaction.

        Returns False when the session does not exist. Individual turns stay undeletable: the
        trigger only lets turns go while their session is marked 'deleting', and that mark never
        outlives this transaction.
        """
        with self._write() as conn:
            if conn.execute("UPDATE sessions SET status = 'deleting' WHERE session_id = ?",
                            (session_id,)).rowcount == 0:
                return False
            job_ids = self._session_job_ids(conn, session_id)
            marks = ",".join("?" * len(job_ids))
            for table in ("workflow_checkpoints", "job_snapshots"):
                conn.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))
                if job_ids:
                    conn.execute(f"DELETE FROM {table} WHERE job_id IN ({marks})", job_ids)
            conn.execute("DELETE FROM session_compactions WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM conversation_turns WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            return True

    def append_turn(
        self, session_id, *, question, mode, request_ref=None, job_id=None,
        document_scope=None, token_estimate=0, status="running",
    ) -> dict:
        with self._write() as conn:
            now = _now()
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM conversation_turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            row = conn.execute(
                """INSERT INTO conversation_turns(turn_id, session_id, seq, request_ref, job_id, question,
                                                  mode, document_scope_json, token_estimate, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *""",
                (f"t_{uuid4().hex[:24]}", session_id, seq, request_ref, job_id, question,
                 mode, _json(document_scope), token_estimate, status, now),
            ).fetchone()
            document_ids = None if document_scope is None else list(dict.fromkeys(
                document["document_id"] for document in _document_items(document_scope)
            ))
            conn.execute(
                """UPDATE sessions SET active_document_ids_json = COALESCE(?, active_document_ids_json), updated_at = ?
                   WHERE session_id = ?""",
                (_json(document_ids) if document_ids is not None else None, now, session_id),
            )
            return _record(row)

    def finish_turn(
        self, turn_id, *, status, answer_text=None, route=None, final_review=None,
        comparison_memory=None, evidence_report=None, error_message=None, notice=None, token_estimate=None,
        job_snapshot: dict | None = None,
    ) -> dict:
        if status in ("queued", "running"):
            raise ValueError(f"invalid finished turn status: {status}")
        with self._write() as conn:
            now = _now()
            row = _finish_turn_row(
                conn, turn_id, now=now, status=status, answer_text=answer_text, route=route, final_review=final_review,
                comparison_memory=comparison_memory, evidence_report=evidence_report, error_message=error_message,
                notice=notice, token_estimate=token_estimate,
            )
            if row is None:
                raise ValueError(f"turn is missing or already finished: {turn_id}")
            if job_snapshot is not None:
                if row["job_id"] is None:
                    raise ValueError(f"turn has no job ID: {turn_id}")
                _upsert_job_snapshot(
                    conn, row["job_id"], job_snapshot, session_id=row["session_id"], updated_at=now,
                )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, row["session_id"]))
            return _record(row)

    def reconcile_unfinished_turns(
        self, *, status: str = "interrupted", error_message: str | None = None,
    ) -> int:
        if status in ("queued", "running"):
            raise ValueError(f"invalid finished turn status: {status}")
        with self._write() as conn:
            now = _now()
            terminal = conn.execute(
                """SELECT turns.turn_id, turns.mode, snapshots.job_json
                   FROM conversation_turns AS turns JOIN job_snapshots AS snapshots ON snapshots.job_id = turns.job_id
                   WHERE turns.status IN ('queued', 'running') AND snapshots.status NOT IN ('queued', 'running')""",
            ).fetchall()
            recovered_sessions = set()
            for turn in terminal:
                snapshot = json.loads(turn["job_json"])
                result = snapshot.get("result")
                review = result if isinstance(result, dict) else {}
                thread_status = review.get("thread_status")
                answer_text = snapshot.get("answer_text", review.get("answer_text"))
                route = review.get("route") or ("search" if turn["mode"] == "search" else None)
                row = _finish_turn_row(
                    conn, turn["turn_id"], now=now,
                    status=thread_status if thread_status in ("error", "clarification") else "completed",
                    answer_text=answer_text if isinstance(answer_text, str) else None,
                    route=route, final_review=result, comparison_memory=review.get("comparison_memory"),
                    evidence_report=review.get("evidence_audit"), error_message=review.get("error_message"),
                    notice=review.get("evidence_notice"),
                )
                recovered_sessions.add(row["session_id"])
            conn.executemany("UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                             ((now, session_id) for session_id in recovered_sessions))
            interrupted = conn.execute(
                """UPDATE conversation_turns SET status = ?, finished_at = ?,
                       error_message = COALESCE(?, error_message)
                   WHERE status IN ('queued', 'running')""",
                (status, now, error_message),
            ).rowcount
            return len(terminal) + interrupted

    def get_turn(self, turn_id) -> dict | None:
        return self._one("SELECT * FROM conversation_turns WHERE turn_id = ?", (turn_id,))

    def list_turns(self, session_id, *, after_seq=None) -> list[dict]:
        with closing(self._connect()) as conn:
            return _list_turns(conn, session_id, after_seq)

    def add_compaction(
        self, session_id, *, through_seq, trigger_reason, context_limit_tokens, buffer_ratio, threshold_tokens,
        tokens_before, tokens_after, summary_text, handoff_items, model_used=None,
    ) -> dict:
        return self._save_compaction(dict(
            session_id=session_id, through_seq=through_seq, trigger_reason=trigger_reason,
            context_limit_tokens=context_limit_tokens, buffer_ratio=buffer_ratio, threshold_tokens=threshold_tokens,
            tokens_before=tokens_before, tokens_after=tokens_after, summary_text=summary_text,
            handoff_items=handoff_items, model_used=model_used,
        ))

    def _save_compaction(
        self, record: dict, *, previous_id=_UNCONDITIONAL, expected_documents: list[dict] | None = None,
        estimate_remaining: Callable[[list[dict]], int] | None = None,
    ) -> dict | None:
        with self._write() as conn:
            # Another compaction may have landed while the model was generating the handoff.
            if previous_id is not _UNCONDITIONAL:
                latest = conn.execute(_LATEST_COMPACTION + " LIMIT 1", (record["session_id"],)).fetchone()
                if (latest["compaction_id"] if latest else None) != previous_id:
                    return None
            if expected_documents is not None and _latest_documents(conn, record["session_id"]) != expected_documents:
                return None
            if estimate_remaining is not None:
                turns = _list_turns(conn, record["session_id"], record["through_seq"])
                record = {**record, "tokens_after": estimate_remaining(turns)}
            row = conn.execute(
                """INSERT INTO session_compactions(compaction_id, session_id, through_seq, trigger_reason,
                       context_limit_tokens, buffer_ratio, threshold_tokens, tokens_before, tokens_after,
                       summary_text, handoff_items_json, model_used, created_at)
                   VALUES (:compaction_id, :session_id, :through_seq, :trigger_reason, :context_limit_tokens,
                       :buffer_ratio, :threshold_tokens, :tokens_before, :tokens_after, :summary_text,
                       :handoff_items_json, :model_used, :created_at) RETURNING *""",
                {**record, "compaction_id": f"c_{uuid4().hex[:24]}",
                 "handoff_items_json": _json(record["handoff_items"]), "created_at": _now()},
            ).fetchone()
            return _record(row)

    def latest_compaction(self, session_id) -> dict | None:
        return self._one(_LATEST_COMPACTION + " LIMIT 1", (session_id,))

    def list_compactions(self, session_id) -> list[dict]:
        return self._all(_LATEST_COMPACTION, (session_id,))

    def _active_context_rows(self, session_id) -> tuple[dict | None, dict | None, int, list[dict]]:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            with conn:
                session = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                latest = conn.execute(_LATEST_COMPACTION + " LIMIT 1", (session_id,)).fetchone()
                count = conn.execute(
                    "SELECT COUNT(*) FROM session_compactions WHERE session_id = ?", (session_id,),
                ).fetchone()[0]
                turns = _list_turns(conn, session_id, latest["through_seq"] if latest else None)
        return _record(session), _record(latest), count, turns

    def _compaction_source_rows(self, session_id, *, previous_seq, topic_limit) -> tuple[list[dict], list[dict]]:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            with conn:
                documents = _latest_documents(conn, session_id)
                topics = conn.execute(
                    """SELECT question, status, route FROM conversation_turns WHERE session_id = ? AND seq <= ?
                       ORDER BY seq DESC LIMIT ?""",
                    (session_id, previous_seq, topic_limit),
                ).fetchall()
        return documents, [dict(row) for row in reversed(topics)]

    def add_checkpoint(
        self, *, job_id, workflow_name, step_name, step_index, status, state, session_id=None, request_ref=None,
    ) -> dict:
        with self._write() as conn:
            row = conn.execute(
                """INSERT INTO workflow_checkpoints(checkpoint_id, job_id, session_id, request_ref,
                       workflow_name, step_name, step_index, status, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *""",
                (f"cp_{uuid4().hex[:24]}", job_id, session_id, request_ref, workflow_name, step_name,
                 step_index, status, _json(state), _now()),
            ).fetchone()
            return _record(row)

    def add_checkpoints(self, rows: list[dict]) -> int:
        """여러 체크포인트를 한 트랜잭션으로 저장한다(노드 보고가 몰릴 때 SQLite 쓰기 경합을 줄인다)."""
        if not rows:
            return 0
        now = _now()
        values = [(f"cp_{uuid4().hex[:24]}", row["job_id"], row.get("session_id"), row.get("request_ref"),
                   row["workflow_name"], row["step_name"], row["step_index"], row["status"], _json(row["state"]), now)
                  for row in rows]
        with self._write() as conn:
            conn.executemany(
                """INSERT INTO workflow_checkpoints(checkpoint_id, job_id, session_id, request_ref,
                       workflow_name, step_name, step_index, status, state_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", values)
        return len(values)

    def list_checkpoints(self, *, job_id=None, session_id=None, limit=50) -> list[dict]:
        clauses = []
        parameters = []
        if job_id is not None:
            clauses.append("job_id = ?")
            parameters.append(job_id)
        if session_id is not None:
            clauses.append("session_id = ?")
            parameters.append(session_id)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        return self._all(
            "SELECT * FROM workflow_checkpoints" + where + " ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (*parameters, limit),
        )

    def count_checkpoints(self, session_id) -> int:
        with closing(self._connect()) as conn:
            return conn.execute("SELECT COUNT(*) FROM workflow_checkpoints WHERE session_id = ?",
                                (session_id,)).fetchone()[0]

    def save_job_snapshot(self, job_id, job: dict, *, session_id=None) -> None:
        with self._write() as conn:
            _upsert_job_snapshot(conn, job_id, job, session_id=session_id, updated_at=_now())

    def get_job_snapshot(self, job_id) -> dict | None:
        record = self._one("SELECT job_json FROM job_snapshots WHERE job_id = ?", (job_id,))
        return record["job"] if record else None
