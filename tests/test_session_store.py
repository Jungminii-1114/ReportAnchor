import json
import re
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

from rag.storage import SessionStore


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db_path = Path(directory.name) / "sessions.sqlite"
        self.store = SessionStore(self.db_path)
        self.store.init()

    def test_wal_pragmas_and_idempotent_init(self):
        session = self.store.create_session(title="세션")
        self.store.init()
        self.assertEqual(self.store.get_session(session["session_id"]), session)
        with closing(self.store._connect()) as conn:
            for name, expected in (
                ("journal_mode", "wal"), ("synchronous", 1), ("busy_timeout", 30000), ("foreign_keys", 1),
            ):
                with self.subTest(pragma=name):
                    self.assertEqual(conn.execute(f"PRAGMA {name}").fetchone()[0], expected)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.append_turn("missing", question="질문", mode="auto")
        self.assertEqual(self.store.list_turns("missing"), [])

    def test_session_turn_and_compaction_survive_restart(self):
        session = self.store.create_session(title="예산", active_document_ids=("d_1",), metadata={"테스트": True})
        session_id = session["session_id"]
        self.assertRegex(session_id, re.compile(r"^s_[a-f0-9]{24}$"))
        turn = self.store.append_turn(
            session_id, question="  두 해를 비교해 주세요.\n", mode="auto", request_ref="req-1", job_id="job-1",
            document_scope=[{"document_id": "d_1", "version": "v1"}], token_estimate=27,
        )
        final_review = {"answer": {"text": "답변\n원문"}}
        finished = self.store.finish_turn(
            turn["turn_id"], status="completed", answer_text="답변\n원문", route="T-03",
            final_review=final_review, comparison_memory={"metric": "사업비"}, evidence_report={"pages": [2]},
            notice="알림",
        )
        compaction = self.store.add_compaction(
            session_id, through_seq=1, trigger_reason="manual", context_limit_tokens=256000, buffer_ratio=0.15,
            threshold_tokens=217600, tokens_before=1000, tokens_after=250, summary_text="요약",
            handoff_items={"active_documents": ["d_1"]}, model_used="test-model",
        )
        restarted = SessionStore(self.db_path)
        restarted.init()
        self.assertEqual(restarted.get_session(session_id)["metadata"], {"테스트": True})
        self.assertEqual(restarted.get_session(session_id)["active_document_ids"], ["d_1"])
        self.assertEqual(restarted.list_turns(session_id), [finished])
        self.assertEqual(restarted.get_turn(turn["turn_id"]), finished)
        self.assertEqual(finished["question"], turn["question"])
        self.assertEqual(finished["final_review"], final_review)
        self.assertEqual(finished["comparison_memory"], {"metric": "사업비"})
        self.assertEqual(finished["evidence_report"], {"pages": [2]})
        self.assertEqual(finished["token_estimate"], 27)
        self.assertIsNotNone(finished["finished_at"])
        self.assertEqual(restarted.latest_compaction(session_id), compaction)
        self.assertEqual(restarted.list_compactions(session_id), [compaction])
        self.assertEqual(restarted.list_turns(session_id, after_seq=1), [])
        json.dumps([restarted.get_session(session_id), finished, compaction], ensure_ascii=False)

    def test_concurrent_appends_allocate_contiguous_session_sequences(self):
        session_id = self.store.create_session()["session_id"]
        other_id = self.store.create_session()["session_id"]
        barrier = Barrier(8)

        def append(index):
            if index < 8:
                barrier.wait(timeout=10)
            return SessionStore(self.db_path).append_turn(session_id, question=f"질문 {index}", mode="auto")

        with ThreadPoolExecutor(max_workers=8) as pool:
            inserted = list(pool.map(append, range(40)))
        self.assertEqual(sorted(turn["seq"] for turn in inserted), list(range(1, 41)))
        self.assertEqual([turn["seq"] for turn in self.store.list_turns(session_id)], list(range(1, 41)))
        self.assertEqual(self.store.append_turn(other_id, question="다른 세션", mode="auto")["seq"], 1)

    def test_append_turn_updates_session_scope_and_clears_explicit_empty_scope(self):
        session_id = self.store.create_session(active_document_ids=["d_old"])["session_id"]
        scope = [{"document_id": "d_new", "document_version": "v2", "title": "보고서"}]
        turn = self.store.append_turn(session_id, question="질문", mode="auto", document_scope=scope)
        self.assertEqual(turn["document_scope"], scope)
        self.assertEqual(self.store.get_session(session_id)["active_document_ids"], ["d_new"])
        self.store.append_turn(session_id, question="범위 정보 없음", mode="auto")
        self.assertEqual(self.store.get_session(session_id)["active_document_ids"], ["d_new"])
        self.store.append_turn(session_id, question="문서 선택 해제", mode="auto", document_scope=[])
        self.assertEqual(self.store.get_session(session_id)["active_document_ids"], [])

    def test_turn_identity_delete_replace_and_finished_updates_are_blocked_by_sql(self):
        session_id = self.store.create_session()["session_id"]
        turn = self.store.append_turn(session_id, question="원본", mode="auto", status="queued")
        identity_edits = {"turn_id": "other", "session_id": "other", "seq": 2, "question": "편집", "created_at": "other"}
        with closing(sqlite3.connect(self.db_path, isolation_level=None)) as conn:
            for column, value in identity_edits.items():
                with self.subTest(column=column), self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(f"UPDATE conversation_turns SET {column} = ?", (value,))
            conn.execute("UPDATE conversation_turns SET status = 'running'")
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("DELETE FROM conversation_turns")
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """INSERT OR REPLACE INTO conversation_turns(turn_id, session_id, seq, question, mode, status)
                       VALUES (?, ?, 1, '편집', 'auto', 'running')""",
                    ("replacement", session_id),
                )
            finished = self.store.finish_turn(turn["turn_id"], status="error", error_message="실패", token_estimate=31)
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("UPDATE conversation_turns SET answer_text = '편집'")
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("DELETE FROM conversation_turns")
        self.assertEqual(self.store.get_turn(turn["turn_id"]), finished)
        with self.assertRaises(ValueError):
            self.store.finish_turn(turn["turn_id"], status="completed")

    def _populated_session(self, label):
        session_id = self.store.create_session(title=label)["session_id"]
        turn = self.store.append_turn(session_id, question=f"{label} 질문", mode="auto", job_id=f"{label}-job",
                                      status="queued")
        self.store.finish_turn(turn["turn_id"], status="completed", answer_text="답", route="T-01",
                               job_snapshot={"job_id": f"{label}-job", "status": "completed"})
        self.store.add_checkpoint(job_id=f"{label}-job", session_id=session_id, workflow_name="query",
                                  step_name="N-10", step_index=1, status="completed", state={})
        # A checkpoint saved without session_id but for this session's job is removed too.
        self.store.add_checkpoint(job_id=f"{label}-job", workflow_name="query", step_name="N-01",
                                  step_index=2, status="completed", state={})
        self.store.add_compaction(session_id, through_seq=1, trigger_reason="manual", context_limit_tokens=256000,
                                  buffer_ratio=0.15, threshold_tokens=217600, tokens_before=10, tokens_after=5,
                                  summary_text="요약", handoff_items=[])
        return session_id

    def _counts(self, session_id, job_id):
        with closing(sqlite3.connect(self.db_path)) as conn:
            return {table: conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (key,)).fetchone()[0]
                    for table, column, key in (
                        ("sessions", "session_id", session_id), ("conversation_turns", "session_id", session_id),
                        ("session_compactions", "session_id", session_id),
                        ("workflow_checkpoints", "job_id", job_id), ("job_snapshots", "job_id", job_id))}

    def test_delete_session_removes_all_session_data_atomically_and_keeps_others(self):
        doomed, kept = self._populated_session("doomed"), self._populated_session("kept")
        before = self._counts(kept, "kept-job")
        self.assertEqual(self.store.session_job_ids(doomed), ["doomed-job"])
        self.assertTrue(self.store.delete_session(doomed))
        self.assertEqual(set(self._counts(doomed, "doomed-job").values()), {0})
        self.assertEqual(self._counts(kept, "kept-job"), before)
        self.assertIsNone(self.store.get_session(doomed))
        self.assertIsNone(self.store.get_job_snapshot("doomed-job"))
        self.assertFalse(self.store.delete_session(doomed))
        self.assertFalse(self.store.delete_session("s_" + "0" * 24))

    def test_turns_stay_undeletable_outside_whole_session_deletion(self):
        session_id = self._populated_session("raw")
        with closing(sqlite3.connect(self.db_path, isolation_level=None)) as conn:
            conn.execute("PRAGMA foreign_keys=ON")
            for status in ("active", "archived"):
                conn.execute("UPDATE sessions SET status = ?", (status,))
                with self.subTest(status=status), self.assertRaises(sqlite3.IntegrityError):
                    conn.execute("DELETE FROM conversation_turns WHERE session_id = ?", (session_id,))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("UPDATE conversation_turns SET answer_text = '편집'")
        self.assertEqual(len(self.store.list_turns(session_id)), 1)

    def test_failed_session_delete_rolls_back_everything(self):
        session_id = self._populated_session("rollback")
        before = self._counts(session_id, "rollback-job")
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""CREATE TRIGGER fail_session_delete BEFORE DELETE ON sessions
                            BEGIN SELECT RAISE(ABORT, 'boom'); END""")
            conn.commit()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.delete_session(session_id)
        self.assertEqual(self._counts(session_id, "rollback-job"), before)
        self.assertEqual(self.store.get_session(session_id)["status"], "active")

    def test_init_upgrades_old_unconditional_delete_trigger(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript("""DROP TRIGGER protect_turn_delete;
                CREATE TRIGGER protect_turn_delete BEFORE DELETE ON conversation_turns
                BEGIN SELECT RAISE(ABORT, 'conversation turns cannot be deleted'); END;""")
        session_id = self._populated_session("legacy")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.delete_session(session_id)
        SessionStore(self.db_path).init()
        self.assertTrue(self.store.delete_session(session_id))

    def test_sessions_order_by_activity_and_filter_archived(self):
        first = self.store.create_session(title="첫 세션")
        second = self.store.create_session(title="둘째 세션")
        self.assertEqual(self.store.list_sessions(), [second, first])
        self.store.append_turn(first["session_id"], question="첫 세션 갱신", mode="auto")
        first_updated = self.store.get_session(first["session_id"])
        self.assertGreater(first_updated["updated_at"], first["updated_at"])
        self.assertEqual(self.store.list_sessions(limit=1), [first_updated])
        archived = self.store.update_session(
            first["session_id"], title="보관", status="archived", active_document_ids=("d_2",), metadata={"pin": True},
        )
        self.assertEqual(archived["title"], "보관")
        self.assertEqual(archived["active_document_ids"], ["d_2"])
        self.assertEqual(archived["metadata"], {"pin": True})
        self.assertEqual(self.store.list_sessions(), [second])
        self.assertEqual(self.store.list_sessions(status="archived"), [archived])
        self.assertIsNone(self.store.update_session("missing", title="누락"))
        with self.assertRaises(ValueError):
            self.store.update_session(first["session_id"], status="other")

    def test_restart_reconciles_unfinished_turns_across_sessions(self):
        first = self.store.create_session()["session_id"]
        second = self.store.create_session()["session_id"]
        pending = [
            self.store.append_turn(
                session_id, question="  원본 질문\n", mode="auto", status=status,
                job_id=f"job-{status}", document_scope=[["d_1", "v1"]], token_estimate=7,
            )
            for session_id, status in ((first, "queued"), (second, "running"))
        ]
        turn = self.store.append_turn(first, question="완료된 질문", mode="auto")
        finished = self.store.finish_turn(turn["turn_id"], status="completed", answer_text="완료된 답변")

        restarted = SessionStore(self.db_path)
        self.assertEqual(restarted.reconcile_unfinished_turns(error_message="작업이 중단되었습니다."), 2)
        for turn in pending:
            reconciled = restarted.get_turn(turn["turn_id"])
            self.assertIsNotNone(reconciled["finished_at"])
            self.assertEqual(reconciled, {
                **turn, "status": "interrupted", "error_message": "작업이 중단되었습니다.",
                "finished_at": reconciled["finished_at"],
            })
            self.assertIsNone(restarted.get_job_snapshot(turn["job_id"]))
        self.assertEqual(restarted.get_turn(finished["turn_id"]), finished)
        self.assertEqual(restarted.reconcile_unfinished_turns(), 0)
        later = restarted.append_turn(first, question="취소할 질문", mode="auto")
        self.assertEqual(restarted.reconcile_unfinished_turns(status="cancelled"), 1)
        self.assertEqual(restarted.get_turn(later["turn_id"])["status"], "cancelled")

    def test_restart_recovers_terminal_snapshots_before_interrupting_unfinished_turns(self):
        session_id = self.store.create_session()["session_id"]
        recovered = []
        for thread_status, expected_status in (("complete", "completed"), ("error", "error"),
                                               ("clarification", "clarification")):
            job_id = f"job-{thread_status}"
            turn = self.store.append_turn(session_id, question="원본 질문", mode="auto", job_id=job_id)
            review = {"thread_status": thread_status, "route": "T-03", "comparison_memory": {"metric": "사업비"},
                      "evidence_audit": {"pages": [2]}, "error_message": "검증 오류" if thread_status == "error" else None}
            snapshot = {"status": "completed", "result": review}
            answer = None if thread_status == "clarification" else "  개별 답변\n계산식\n"
            if answer is not None:
                snapshot["answer_text"] = answer
            self.store.save_job_snapshot(job_id, snapshot, session_id=session_id)
            recovered.append((turn, snapshot, expected_status, answer))
        pending = self.store.append_turn(session_id, question="대기", mode="auto", job_id="job-active")
        self.store.save_job_snapshot("job-active", {"status": "running", "result": {"answer_text": "초안"}})

        restarted = SessionStore(self.db_path)
        self.assertEqual(restarted.reconcile_unfinished_turns(error_message="중단"), 4)
        for turn, snapshot, expected_status, answer in recovered:
            with self.subTest(status=expected_status):
                row = restarted.get_turn(turn["turn_id"])
                review = snapshot["result"]
                self.assertEqual(row["status"], expected_status)
                self.assertEqual(row["answer_text"], answer)
                self.assertEqual(row["route"], "T-03")
                self.assertEqual(row["final_review"], review)
                self.assertEqual(row["comparison_memory"], review["comparison_memory"])
                self.assertEqual(row["evidence_report"], review["evidence_audit"])
                self.assertEqual(row["error_message"], review["error_message"])
                self.assertEqual(row["question"], turn["question"])
                self.assertIsNotNone(row["finished_at"])
                self.assertEqual(restarted.get_job_snapshot(turn["job_id"]), snapshot)
        self.assertEqual(restarted.get_turn(pending["turn_id"])["status"], "interrupted")
        self.assertEqual(restarted.reconcile_unfinished_turns(), 0)

    def test_finish_turn_upserts_snapshot_and_rolls_back_on_snapshot_failure(self):
        session_id = self.store.create_session()["session_id"]
        turn = self.store.append_turn(session_id, question="질문", mode="auto", job_id="job-1")
        running = {"status": "running"}
        completed = {"job_id": "job-1", "status": "completed", "result": {"answer": "답변"}}
        self.store.save_job_snapshot("job-1", running)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""CREATE TRIGGER reject_terminal_snapshot BEFORE UPDATE ON job_snapshots
                            BEGIN SELECT RAISE(ABORT, 'snapshot failed'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "snapshot failed"):
                self.store.finish_turn(
                    turn["turn_id"], status="completed", answer_text="답변", job_snapshot=completed,
                )
            self.assertEqual(self.store.get_turn(turn["turn_id"]), turn)
            self.assertEqual(self.store.get_job_snapshot("job-1"), running)
            conn.execute("DROP TRIGGER reject_terminal_snapshot")

        finished = self.store.finish_turn(turn["turn_id"], status="completed", answer_text="답변", job_snapshot=completed)
        restarted = SessionStore(self.db_path)
        self.assertEqual(restarted.get_turn(turn["turn_id"]), finished)
        self.assertEqual(restarted.get_job_snapshot("job-1"), completed)
        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT session_id FROM job_snapshots WHERE job_id = 'job-1'")
                             .fetchone(), (session_id,))

    def test_checkpoints_and_job_snapshot_round_trip_and_upsert(self):
        session_id = self.store.create_session()["session_id"]
        queued = self.store.add_checkpoint(
            job_id="job-1", session_id=session_id, request_ref="req-1", workflow_name="document_qa",
            step_name="retrieve_evidence", step_index=0, status="queued", state={"문서": ["d_1"]},
        )
        completed = self.store.add_checkpoint(
            job_id="job-1", session_id=session_id, request_ref="req-1", workflow_name="document_qa",
            step_name="draft_answer", step_index=1, status="completed", state={"answer": "완료"},
        )
        stateless = self.store.add_checkpoint(
            job_id="job-2", workflow_name="document_qa", step_name="draft_answer",
            step_index=0, status="completed", state={"answer": None},
        )
        self.store.save_job_snapshot("job-1", {"status": "queued"}, session_id=session_id)
        job = {"job_id": "job-1", "status": "completed", "result": {"answer": "완료"}}
        self.store.save_job_snapshot("job-1", job, session_id=session_id)
        self.store.save_job_snapshot("job-2", {"status": "error"})

        restarted = SessionStore(self.db_path)
        self.assertEqual(restarted.list_checkpoints(job_id="job-1"), [completed, queued])
        self.assertEqual(restarted.list_checkpoints(session_id=session_id, limit=1), [completed])
        self.assertEqual(restarted.list_checkpoints(job_id="job-2", session_id=session_id), [])
        self.assertEqual(restarted.list_checkpoints(), [stateless, completed, queued])
        self.assertEqual(restarted.get_job_snapshot("job-1"), job)
        self.assertEqual(restarted.get_job_snapshot("job-2"), {"status": "error"})
        self.assertIsNone(restarted.get_job_snapshot("missing"))
        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT session_id, status FROM job_snapshots WHERE job_id = 'job-1'")
                             .fetchone(), (session_id, "completed"))
