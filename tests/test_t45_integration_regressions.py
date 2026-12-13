"""T-04/T-05 통합 단계에서 찾은 결함의 회귀 테스트(오프라인)."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from rag.storage import SessionStore
from rag.web.workspace import Workspace
from rag.workflows.summary_writer import GroundedSummaryWriter, LOCAL_SUMMARY_BUDGET
from test_t05_summary_workflow import KEY, Client, Verifier, block, summarize


class NoPeriodSentenceTests(unittest.TestCase):
    """마침표 없이 끝나는 짧은 문단("... 4,532백만원")도 요약 입력과 쪽별 개요에 들어가야 한다."""

    def blocks(self):
        return {"p1": block(1, "2024년 경상운영비 합계 4,532백만원"), "p2": block(2, "정책 사업 계획 및 지침")}

    def test_generated_summary_does_not_omit_pages_without_sentence_end(self):
        blocks = self.blocks()
        result = summarize(blocks, 2)
        client = Client()
        written = GroundedSummaryWriter(client, verifier=Verifier(), budget=LOCAL_SUMMARY_BUDGET).write(
            result, blocks, request_ref="r", cache_key=KEY)
        self.assertEqual(written.omitted_pages, [])
        self.assertEqual(len(client.maps), 1)
        self.assertEqual({row["page"] for row in client.maps[0]}, {1, 2})

    def test_by_page_view_keeps_one_row_per_page(self):
        result = summarize(self.blocks(), 2, view="by_page")
        self.assertEqual([page.status for page in result.pages], ["native", "native"])
        self.assertEqual([[p.text for p in page.passages] for page in result.pages],
                         [["2024년 경상운영비 합계 4,532백만원"], ["정책 사업 계획 및 지침"]])


class PartialVerificationTests(unittest.TestCase):
    def test_one_malformed_check_only_replaces_that_sentence(self):
        blocks = {f"b{i}": block(i, f"자료 {i}건을 공개한다.") for i in range(1, 4)}
        result = summarize(blocks, 3)

        class OneBadCheck(Verifier):
            def run(self, request_ref, draft, evidence_bundle, **options):
                report = super().run(request_ref, draft, evidence_bundle, **options)
                report.data.checks[0].evidence_refs = ["not-a-cited-ref"]
                return report

        written = GroundedSummaryWriter(Client(), verifier=OneBadCheck(), budget=LOCAL_SUMMARY_BUDGET).write(
            result, blocks, request_ref="r", cache_key=KEY)
        self.assertEqual(len(written.failed_checks), 1)
        origins = [sentence.origin for sentence in written.sentences]
        self.assertIn("c2", origins)  # 나머지 검증 통과 문장은 그대로 남는다
        self.assertEqual(origins.count("excerpt"), 1)


class UpdateDocumentTests(unittest.TestCase):
    def test_rejected_alias_leaves_title_unchanged(self):
        workspace = Workspace.__new__(Workspace)
        workspace.lock = threading.RLock()
        row = {"id": "d1", "title": "H5_성과보고.pdf", "active": True}
        workspace._record = lambda key, active=False: row
        workspace._save = Mock()
        with self.assertRaises(ValueError):
            workspace.update_document("d1", title="새 제목", aliases=["  "])
        self.assertEqual(row, {"id": "d1", "title": "H5_성과보고.pdf", "active": True})
        workspace._save.assert_not_called()


class BatchCheckpointTests(unittest.TestCase):
    def test_add_checkpoints_writes_rows_in_order_in_one_call(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SessionStore(Path(directory) / "sessions.sqlite")
            store.init()
            rows = [dict(job_id="j", workflow_name="query", step_name=name, step_index=index, status="success",
                         state={"stage": name}) for index, name in enumerate(("N-01", "N-02", "N-03"), 1)]
            self.assertEqual(store.add_checkpoints(rows), 3)
            self.assertEqual(store.add_checkpoints([]), 0)
            listed = store.list_checkpoints(job_id="j")
            self.assertEqual([row["step_name"] for row in reversed(listed)], ["N-01", "N-02", "N-03"])
            self.assertEqual([row["step_index"] for row in reversed(listed)], [1, 2, 3])


class ModelLockYieldTests(unittest.TestCase):
    def workspace(self):
        workspace = Workspace.__new__(Workspace)
        workspace.lock = threading.RLock()
        workspace.model_lock = threading.Lock()
        workspace._model_waiting = 0
        workspace._update_job = Mock()
        return workspace

    def test_long_summary_lets_a_waiting_short_query_run_first(self):
        workspace = self.workspace()
        order = []
        with workspace._model_turn("summary"):
            order.append("summary-map-1")
            started = threading.Event()

            def short_query():
                started.set()
                with workspace._model_turn("short"):
                    order.append("short")

            thread = threading.Thread(target=short_query)
            thread.start()
            started.wait(2)
            deadline = time.monotonic() + 2
            while workspace._model_waiting == 0 and time.monotonic() < deadline:
                time.sleep(0.005)
            workspace._yield_model_lock("summary")
            order.append("summary-map-2")
        thread.join(2)
        self.assertEqual(order, ["summary-map-1", "short", "summary-map-2"])
        workspace._update_job.assert_any_call("short", stage="앞 작업 처리 중")
        self.assertFalse(workspace.model_lock.locked())
        self.assertEqual(workspace._model_waiting, 0)

    def test_yield_without_waiters_keeps_the_lock(self):
        workspace = self.workspace()
        with workspace._model_turn("summary"):
            workspace._yield_model_lock("summary")
            self.assertTrue(workspace.model_lock.locked())
        workspace._update_job.assert_not_called()


if __name__ == "__main__":
    unittest.main()
