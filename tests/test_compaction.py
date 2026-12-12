import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from rag.storage import SessionStore
from rag.web.compaction import (
    GROUNDING_NOTICE,
    HANDOFF_KEYS,
    buffer_tokens,
    build_active_context,
    compact_session,
    estimate_tokens,
    maybe_auto_compact,
    render_handoff_block,
    threshold_tokens,
)


class CompactionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db_path = Path(directory.name) / "sessions.sqlite"
        self.store = SessionStore(self.db_path)
        self.store.init()

    def add_turn(
        self, session_id, question, *, answer="원문 답변", status="completed", route="T-01",
        document_scope=None, **finish_fields,
    ):
        turn = self.store.append_turn(session_id, question=question, mode="auto", document_scope=document_scope)
        return self.store.finish_turn(
            turn["turn_id"], status=status, answer_text=answer, route=route, **finish_fields,
        )

    def raw_turn_rows(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.text_factory = bytes
            return conn.execute("SELECT * FROM conversation_turns ORDER BY session_id, seq").fetchall()

    def test_threshold_and_context_buffer(self):
        self.assertEqual(threshold_tokens(256000, 0.15), 217600)
        self.assertEqual(buffer_tokens(256000, 0.15), 38400)
        self.assertEqual(threshold_tokens(), 217600)
        self.assertEqual(buffer_tokens(), 38400)
        self.assertEqual(threshold_tokens(20, 0.25), 15)
        self.assertEqual(buffer_tokens(20, 0.25), 5)

    def test_estimator_is_deterministic_and_korean_is_denser(self):
        english, korean = "test plan", "문서 검색 기준표"
        self.assertEqual(len(english), len(korean))
        self.assertGreater(estimate_tokens(korean), estimate_tokens(english))
        self.assertEqual(estimate_tokens("abcd abcde !"), 8)
        self.assertEqual(estimate_tokens("漢字"), 6)
        value = {"질문": ["2025년", "B"]}
        self.assertEqual(estimate_tokens(value), estimate_tokens(value))
        self.assertEqual(estimate_tokens(value), estimate_tokens('{"질문":["2025년","B"]}'))

    def test_auto_compacts_exactly_at_threshold(self):
        session_id = self.store.create_session(context_limit_tokens=10, buffer_ratio=0)["session_id"]
        self.add_turn(session_id, "첫째")

        def estimator(value):
            return 1 if value.startswith((GROUNDING_NOTICE, "둘째")) else 9

        self.assertFalse(build_active_context(self.store, session_id, estimator=estimator)["needs_compaction"])
        self.assertIsNone(maybe_auto_compact(self.store, session_id, estimator=estimator))
        current = self.store.append_turn(session_id, question="둘째", mode="auto")
        active = build_active_context(self.store, session_id, estimator=estimator)
        self.assertEqual(active["active_tokens"], 10)
        self.assertTrue(active["needs_compaction"])
        result = maybe_auto_compact(self.store, session_id, estimator=estimator, exclude_turn_id=current["turn_id"])
        self.assertEqual(result["compaction"]["trigger_reason"], "auto_threshold")
        self.assertEqual(result["compaction"]["tokens_before"], 10)
        self.assertEqual(result["compaction"]["through_seq"], 1)
        self.assertEqual(result["budget"]["active_tokens"], 2)
        self.assertFalse(result["budget"]["needs_compaction"])

    def test_keeps_recent_finished_turns_and_leaves_all_raw_rows_byte_identical(self):
        session_id = self.store.create_session()["session_id"]
        finished = [
            self.add_turn(session_id, f"질문 {index}", answer=f"  원본 답변 {index}\n", final_review={"raw": index})
            for index in range(4)
        ]
        pending = self.store.append_turn(session_id, question="새 질문", mode="auto", status="queued")
        before = self.raw_turn_rows()
        result = compact_session(self.store, session_id)
        active = build_active_context(self.store, session_id, exclude_turn_id=finished[-1]["turn_id"])
        self.assertEqual(result["compaction"]["through_seq"], 2)
        self.assertEqual(active["compaction"], result["compaction"])
        self.assertEqual(active["turns"], finished[2:] + [pending])
        self.assertEqual(active["history"], [{
            "question": finished[2]["question"], "answer": finished[2]["answer_text"], "route": "T-01",
        }])
        self.assertEqual(active["compaction_count"], 1)
        self.assertEqual(active["handoff_block"], render_handoff_block(
            result["compaction"]["summary_text"], result["compaction"]["handoff_items"],
        ))
        self.assertEqual(active["active_tokens"], result["compaction"]["tokens_after"])
        self.assertEqual(self.raw_turn_rows(), before)

    def test_compacts_all_finished_turns_when_handoff_and_recent_turns_exceed_budget(self):
        session_id = self.store.create_session(context_limit_tokens=10, buffer_ratio=0)["session_id"]
        for index in range(4):
            self.add_turn(session_id, f"질문 {index}")

        def estimator(value):
            return 4 if value.startswith(GROUNDING_NOTICE) else 3

        result = compact_session(self.store, session_id, estimator=estimator)
        self.assertEqual(result["compaction"]["through_seq"], 4)
        self.assertEqual(result["budget"]["active_tokens"], 4)
        self.assertIsNone(compact_session(self.store, session_id, estimator=estimator))

    def test_token_budget_counts_question_answer_route_and_handoff(self):
        session_id = self.store.create_session()["session_id"]
        self.add_turn(session_id, "질문", answer="답변", route="T-03", final_review={"trace": "긴 결과" * 500})
        estimator = Mock(wraps=estimate_tokens)
        active = build_active_context(self.store, session_id, estimator=estimator)
        estimator.assert_called_once_with("질문\n답변\nT-03")
        result = compact_session(self.store, session_id, estimator=estimator)
        handoff = render_handoff_block(result["compaction"]["summary_text"], result["compaction"]["handoff_items"])
        self.assertEqual(result["compaction"]["tokens_before"], active["active_tokens"])
        self.assertEqual(result["compaction"]["tokens_after"], estimate_tokens(handoff))
        self.assertEqual(build_active_context(self.store, session_id)["active_tokens"], estimate_tokens(handoff))

    def test_history_filters_document_versions_and_sequence_without_changing_budget(self):
        session_id = self.store.create_session()["session_id"]
        self.add_turn(session_id, "다른 버전", document_scope=[["d_1", "v0"], ["d_2", "v2"]])
        self.add_turn(session_id, "일부 문서만 선택", document_scope=[["d_1", "v1"]])
        self.add_turn(session_id, "범위 없음")
        self.add_turn(session_id, "빈 문서 범위", document_scope=[])
        matching = self.add_turn(session_id, "일치하는 범위", document_scope=[
            {"document_id": "d_2", "document_version": "v2", "title": "보고서"},
            {"document_id": "d_1", "version": "v1"},
            {"document_id": "d_1", "version": "v1"},
        ])
        scope = [("d_1", "v1"), ("d_2", "v2")]
        self.add_turn(session_id, "버전이 없는 문서 포함", document_scope=[*scope, {"document_id": "d_3"}])
        excluded = self.add_turn(session_id, "완료했지만 제외할 질문", document_scope=scope)
        self.store.append_turn(session_id, question="처리 중인 질문", mode="auto", document_scope=scope)
        current = self.add_turn(session_id, "현재 질문", document_scope=scope)
        self.add_turn(session_id, "먼저 완료된 나중 질문", document_scope=scope)

        unfiltered = build_active_context(self.store, session_id)
        filtered = build_active_context(
            self.store, session_id, before_seq=current["seq"], document_scope=scope,
            exclude_turn_id=excluded["turn_id"],
        )
        self.assertEqual(filtered["history"], [
            {"question": matching["question"], "answer": matching["answer_text"], "route": matching["route"]},
        ])
        self.assertEqual(filtered["turns"], unfiltered["turns"])
        self.assertEqual(filtered["active_tokens"], unfiltered["active_tokens"])
        empty = build_active_context(self.store, session_id, document_scope=[])
        self.assertEqual([entry["question"] for entry in empty["history"]], ["빈 문서 범위"])

    def test_valid_model_items_are_bounded_and_memo_masks_numbers(self):
        session_id = self.store.create_session(active_document_ids=["d_1"])["session_id"]
        self.add_turn(
            session_id, "사업비를 비교해 주세요.", route="T-03", answer="결과는 1,234.5원입니다.",
            document_scope=[{"document_id": "d_1", "title": "보고서", "version": "abc"}],
            comparison_memory={"document_key": "d_1", "version": "abc", "metric": "사업비", "years": [2023, 2024]},
        )
        output = {key: [] for key in HANDOFF_KEYS}
        output.update(
            summary_text="  모델 메모 1,234.5원과 42건  ", resolved_entities=["모델 참조", "참조" * 300],
            completed_topics=[{"question": "비교 질문", "status": "completed", "route": "T-03",
                               "note": "1,234.5원과 42건", "answer_text": "원문 수치 1234"}],
            ignored=["임의 항목"],
        )
        llm = Mock(return_value=json.dumps(output, ensure_ascii=False))
        result = compact_session(self.store, session_id, llm=llm, model_used="test-model")["compaction"]
        items = result["handoff_items"]
        self.assertEqual(set(items), set(HANDOFF_KEYS))
        self.assertIn("모델 참조", items["resolved_entities"])
        self.assertIn("참조" * 120, items["resolved_entities"])
        self.assertEqual(items["completed_topics"], [
            {"question": "사업비를 비교해 주세요.", "status": "completed", "route": "T-03"},
        ])
        self.assertEqual(result["summary_text"], "모델 메모 [원문에서 재확인]원과 [원문에서 재확인]건")
        self.assertEqual(result["model_used"], "test-model")
        llm.assert_called_once()
        messages = llm.call_args.args[0]
        self.assertIn(GROUNDING_NOTICE, messages[0]["content"])
        payload = json.loads(messages[1]["content"])
        self.assertIsNone(payload["previous_handoff"])
        self.assertEqual(payload["turns"], [{
            "question": "사업비를 비교해 주세요.", "answer_text": "결과는 1,234.5원입니다.", "route": "T-03",
            "status": "completed", "document_scope": [{"document_id": "d_1", "title": "보고서", "version": "abc"}],
            "comparison_anchors": {"document_key": "d_1", "version": "abc", "metric": "사업비",
                                   "period_labels": ["2023년", "2024년"]},
        }])
        self.assertTrue(render_handoff_block(result["summary_text"], items).startswith(GROUNDING_NOTICE))

    def test_handoff_uses_latest_queued_scope_even_when_compacting_older_turns(self):
        session_id = self.store.create_session(active_document_ids=["d_old"])["session_id"]
        self.add_turn(session_id, "이전 문서 질문", document_scope=[["d_old", "v1"]])
        self.store.append_turn(session_id, question="새 문서 질문", mode="auto", status="queued", document_scope=[
            {"document_id": "d_new", "document_version": "v2", "title": "새 보고서"},
        ])
        output = {**{key: [] for key in HANDOFF_KEYS}, "summary_text": "메모"}
        llm = Mock(return_value=json.dumps(output))
        result = compact_session(self.store, session_id, llm=llm)["compaction"]
        documents = [{"document_id": "d_new", "version": "v2", "title": "새 보고서"}]
        self.assertEqual(result["handoff_items"]["active_documents"], documents)
        payload = json.loads(llm.call_args.args[0][1]["content"])
        self.assertEqual(payload["active_document_ids"], ["d_new"])
        self.assertEqual(payload["active_documents"], documents)
        self.assertEqual(result["through_seq"], 1)

    def test_model_cannot_replace_stored_items_or_fill_slots_with_invalid_entries(self):
        session_id = self.store.create_session()["session_id"]
        self.add_turn(session_id, "‘사업비’ 질문", document_scope=[["d_1", "v1"]])
        output = {**{key: [] for key in HANDOFF_KEYS}, "summary_text": "메모"}
        output["active_documents"] = [f"invented-{i}" for i in range(16)]
        output["completed_topics"] = [{"question": f"invented-{i}", "status": "completed"} for i in range(16)]
        valid_entities = [{"name": f"항목 {i}", "type": "사업"} for i in range(16)]
        output["resolved_entities"] = [42, ["중첩 목록"], {"name": {"name": "중첩 대상"}},
                                       {"name": "잘못된 필드", "answer_text": "원문"}, *valid_entities]
        result = compact_session(self.store, session_id, llm=lambda _: json.dumps(output))["compaction"]
        items = result["handoff_items"]
        self.assertEqual(items["active_documents"], [{"document_id": "d_1", "version": "v1"}])
        self.assertEqual(items["completed_topics"], [{"question": "‘사업비’ 질문", "status": "completed", "route": "T-01"}])
        self.assertEqual(items["resolved_entities"], ["사업비", *valid_entities[:15]])

    def test_missing_model_memo_uses_deterministic_memo_without_model_attribution(self):
        session_id = self.store.create_session(active_document_ids=["d_1"])["session_id"]
        self.add_turn(session_id, "‘사업비’ 질문")
        output = {key: [] for key in HANDOFF_KEYS}
        output["resolved_entities"] = ["모델에서 추가한 대상"]
        result = compact_session(self.store, session_id, llm=lambda _: json.dumps(output),
                                 model_used="test-model")["compaction"]
        self.assertIsNone(result["model_used"])
        self.assertIn("참조할 문서 1개와 참조 대상 1개", result["summary_text"])
        self.assertEqual(result["handoff_items"]["active_documents"], [{"document_id": "d_1"}])
        self.assertEqual(result["handoff_items"]["resolved_entities"], ["사업비"])

    def test_handoff_preserves_all_twenty_active_documents(self):
        session_id = self.store.create_session()["session_id"]
        documents = [{"document_id": f"d_{index}", "title": f"보고서 {index}", "version": f"v{index}"}
                     for index in range(20)]
        self.add_turn(session_id, "문서 비교", document_scope=documents)
        result = compact_session(self.store, session_id)["compaction"]
        self.assertEqual(result["handoff_items"]["active_documents"], documents)

    def test_stored_handoff_fits_budget_at_500_token_threshold(self):
        session_id = self.store.create_session(context_limit_tokens=500, buffer_ratio=0)["session_id"]
        self.add_turn(session_id, "이전 질문 " + "긴 내용 " * 80)
        self.add_turn(session_id, "최근 질문", document_scope=[{"document_id": "d_1", "title": "보고서", "version": "v2"}])
        output = {**{key: [] for key in HANDOFF_KEYS}, "summary_text": "메모" * 120,
                  "resolved_entities": [f"모델 항목 {i} " + "긴 문구 " * 80 for i in range(16)]}
        result = compact_session(self.store, session_id, keep_recent_turns=0, llm=lambda _: json.dumps(output))
        stored = self.store.latest_compaction(session_id)
        handoff_tokens = estimate_tokens(render_handoff_block(stored["summary_text"], stored["handoff_items"]))
        self.assertLessEqual(handoff_tokens, 200)
        self.assertEqual(result["budget"]["active_tokens"], handoff_tokens)
        self.assertFalse(result["budget"]["needs_compaction"])
        self.assertEqual(stored["handoff_items"]["resolved_entities"], [])
        self.assertEqual(stored["handoff_items"]["active_documents"], [
            {"document_id": "d_1", "title": "보고서", "version": "v2"},
        ])
        self.assertEqual([item["question"] for item in stored["handoff_items"]["completed_topics"]], ["최근 질문"])

    def test_short_document_title_brings_handoff_within_budget(self):
        session_id = self.store.create_session(context_limit_tokens=500, buffer_ratio=0)["session_id"]
        title = "정책 보고서 " + "긴 제목 " * 50
        self.add_turn(session_id, "최근 질문", document_scope=[
            {"document_id": "d_1", "title": title, "version": "a" * 64},
        ])
        result = compact_session(self.store, session_id)
        record = result["compaction"]
        document, = record["handoff_items"]["active_documents"]
        self.assertEqual(set(document), {"document_id", "version", "title"})
        self.assertEqual(document["document_id"], "d_1")
        self.assertEqual(document["version"], "a" * 64)
        self.assertTrue(record["summary_text"])
        self.assertTrue(document["title"].startswith("정책 보고서"))
        self.assertLess(len(document["title"]), len(title))
        handoff_tokens = estimate_tokens(render_handoff_block(record["summary_text"], record["handoff_items"]))
        self.assertLessEqual(handoff_tokens, result["handoff_budget"])
        self.assertEqual(result["handoff_tokens"], handoff_tokens)
        self.assertFalse(result["handoff_over_budget"])

    def test_twenty_shortened_documents_are_committed_and_reported_over_budget(self):
        session_id = self.store.create_session(context_limit_tokens=500, buffer_ratio=0)["session_id"]
        documents = [
            {"document_id": f"d_{index:024x}", "title": f"보고서 {index} " + "긴 제목 " * 20,
             "version": f"{index:064x}"}
            for index in range(20)
        ]
        turn = self.add_turn(session_id, "문서 비교", document_scope=documents)
        result = compact_session(self.store, session_id)
        record = self.store.latest_compaction(session_id)
        self.assertEqual(result["compaction"], record)
        self.assertEqual(record["through_seq"], turn["seq"])
        active_documents = record["handoff_items"]["active_documents"]
        self.assertEqual([doc["document_id"] for doc in active_documents], [doc["document_id"] for doc in documents])
        for original, shortened in zip(documents, active_documents):
            self.assertEqual(set(shortened), {"document_id", "version", "title"})
            self.assertEqual(shortened["version"], original["version"])
            self.assertTrue(shortened["title"])
            self.assertTrue(original["title"].startswith(shortened["title"]))
            self.assertLess(len(shortened["title"]), len(original["title"]))
        handoff_tokens = estimate_tokens(render_handoff_block(record["summary_text"], record["handoff_items"]))
        self.assertGreater(handoff_tokens, 200)
        self.assertEqual(record["tokens_after"], handoff_tokens)
        for usage in (result, result["budget"], build_active_context(self.store, session_id)):
            self.assertTrue(usage["handoff_over_budget"])
            self.assertEqual(usage["handoff_tokens"], handoff_tokens)
            self.assertEqual(usage["handoff_budget"], 200)
        self.assertEqual(self.store.get_turn(turn["turn_id"]), turn)
        self.assertIsNone(compact_session(self.store, session_id))

    def test_budget_reports_minimal_handoff_over_threshold(self):
        session_id = self.store.create_session(context_limit_tokens=50, buffer_ratio=0)["session_id"]
        self.add_turn(session_id, "최근 질문", document_scope=[["d_1", "v1"]])
        result = compact_session(self.store, session_id)
        self.assertEqual(result["compaction"], self.store.latest_compaction(session_id))
        self.assertGreater(result["budget"]["active_tokens"], 50)
        self.assertTrue(result["budget"]["needs_compaction"])
        self.assertEqual(result["compaction"]["handoff_items"]["active_documents"], [{"document_id": "d_1", "version": "v1"}])
        self.assertEqual(result["compaction"]["handoff_items"]["completed_topics"][0]["question"], "최근 질문")

    def test_empty_model_lists_keep_known_documents_and_topics(self):
        session_id = self.store.create_session(active_document_ids=["d_1"])["session_id"]
        turn = self.add_turn(session_id, "사업비를 알려 주세요.", document_scope=[["d_1", "v1"]])
        output = {**{key: [] for key in HANDOFF_KEYS}, "summary_text": "  " + "메모" * 130 + "  "}
        result = compact_session(self.store, session_id, llm=lambda _: json.dumps(output))["compaction"]
        self.assertEqual(result["handoff_items"]["active_documents"], [{"document_id": "d_1", "version": "v1"}])
        self.assertEqual(result["handoff_items"]["completed_topics"], [
            {"question": turn["question"], "status": "completed", "route": "T-01"},
        ])
        self.assertEqual(result["summary_text"], "메모" * 120)

    def test_blank_model_memo_uses_fallback_without_model_items_or_attribution(self):
        session_id = self.store.create_session()["session_id"]
        question = "‘사업비’를 알려 주세요."
        self.add_turn(session_id, question)
        output = {**{key: [] for key in HANDOFF_KEYS}, "summary_text": "  ",
                  "resolved_entities": ["사업비", "사업 코드", "사업 코드"]}
        result = compact_session(self.store, session_id, llm=lambda _: json.dumps(output),
                                 model_used="test-model")["compaction"]
        self.assertIsNone(result["model_used"])
        self.assertEqual(result["handoff_items"]["resolved_entities"], ["사업비"])
        self.assertIn("참조 대상 1개", result["summary_text"])

    def test_missing_and_invalid_model_output_use_deterministic_fallback(self):
        invalid_shape = {**{key: [] for key in HANDOFF_KEYS}, "summary_text": "메모", "resolved_entities": {}}
        for llm in (None, Mock(return_value="not JSON"), Mock(return_value=json.dumps(invalid_shape)),
                    Mock(side_effect=RuntimeError("model offline"))):
            with self.subTest(llm=llm):
                session_id = self.store.create_session(active_document_ids=["d_1", "d_2"])["session_id"]
                question = "2024년 ‘청년사업’ 사업비를 항상 표로 답해 주세요."
                self.add_turn(
                    session_id, question, answer="원문 답변에만 있는 수치 8765", status="clarification", route="T-03",
                    document_scope=["d_2", {"document_key": "d_1", "document_version": "abc", "title": "보고서"}],
                    comparison_memory={"document_key": "d_1", "version": "abc", "metric": "사업비",
                                       "period_labels": ["2024년", "2023년"], "programs": ["사업군"]},
                )
                result = compact_session(self.store, session_id, llm=llm, model_used="test-model")["compaction"]
                items = result["handoff_items"]
                block = render_handoff_block(result["summary_text"], items)
                self.assertIsNone(result["model_used"])
                self.assertEqual(items["active_documents"], [
                    {"document_id": "d_2"}, {"document_id": "d_1", "version": "abc", "title": "보고서"},
                ])
                self.assertEqual(set(items["resolved_entities"]), {"2024년", "2023년", "청년사업", "사업군", "사업비"})
                self.assertEqual(items["completed_topics"], [{"question": question, "status": "clarification", "route": "T-03"}])
                self.assertEqual(items["open_questions"], [question])
                self.assertEqual(items["user_constraints"], [question])
                self.assertEqual(items["comparison_anchors"], [{
                    "document_key": "d_1", "version": "abc", "metric": "사업비", "period_labels": ["2024년", "2023년"],
                }])
                self.assertNotIn("8765", block)
                self.assertTrue(block.startswith(GROUNDING_NOTICE))

    def test_second_compaction_carries_previous_items_and_only_new_raw_turns(self):
        session_id = self.store.create_session()["session_id"]
        self.add_turn(session_id, "항상 짧게 답해 주세요.")
        first = compact_session(self.store, session_id)["compaction"]
        self.add_turn(session_id, "이어지는 질문")
        output = {**{key: [] for key in HANDOFF_KEYS}, "summary_text": "후속 메모", "resolved_entities": ["참조"]}
        llm = Mock(return_value=json.dumps(output, ensure_ascii=False))
        second = compact_session(self.store, session_id, llm=llm)["compaction"]
        payload = json.loads(llm.call_args.args[0][1]["content"])
        self.assertEqual([turn["question"] for turn in payload["turns"]], ["이어지는 질문"])
        self.assertEqual(payload["previous_handoff"], {
            "summary_text": first["summary_text"], "handoff_items": first["handoff_items"],
        })
        self.assertEqual(second["handoff_items"]["user_constraints"], ["항상 짧게 답해 주세요."])
        self.assertEqual(second["handoff_items"]["resolved_entities"], ["참조"])
        self.assertEqual(second["through_seq"], 2)
        active = build_active_context(self.store, session_id)
        self.assertEqual(active["compaction"], second)
        self.assertEqual(active["compaction_count"], 2)
        self.assertEqual(active["turns"], [])
        self.assertIsNone(compact_session(self.store, session_id))

    def test_fallback_keeps_questions_with_unresolved_public_review_status(self):
        session_id = self.store.create_session()["session_id"]
        for status in ("clarification", "unsupported", "error", "complete"):
            self.add_turn(session_id, status, final_review={"thread_status": status})
        items = compact_session(self.store, session_id, keep_recent_turns=0)["compaction"]["handoff_items"]
        self.assertEqual(items["open_questions"], ["clarification", "unsupported", "error"])

    def test_unfinished_turn_blocks_boundary_until_finished(self):
        session_id = self.store.create_session()["session_id"]
        self.add_turn(session_id, "첫째")
        queued = self.store.append_turn(session_id, question="둘째", mode="auto", status="queued")
        self.add_turn(session_id, "셋째")
        first = compact_session(self.store, session_id, keep_recent_turns=0)["compaction"]
        self.assertEqual(first["through_seq"], 1)
        self.assertIsNone(compact_session(self.store, session_id, keep_recent_turns=0))
        self.store.finish_turn(queued["turn_id"], status="completed", answer_text="둘째 답변", route="T-01")
        second = compact_session(self.store, session_id, keep_recent_turns=0)["compaction"]
        self.assertEqual(second["through_seq"], 3)
        self.assertEqual([item["question"] for item in second["handoff_items"]["completed_topics"]], ["첫째", "둘째", "셋째"])

    def test_interrupted_and_cancelled_turns_allow_compaction(self):
        session_id = self.store.create_session()["session_id"]
        self.add_turn(session_id, "중단된 질문", answer=None, status="interrupted", route=None)
        self.add_turn(session_id, "취소된 질문", answer=None, status="cancelled", route=None)
        finished = self.add_turn(session_id, "완료된 질문")
        result = compact_session(self.store, session_id, keep_recent_turns=0)["compaction"]
        self.assertEqual(result["through_seq"], finished["seq"])
        self.assertEqual(result["handoff_items"]["open_questions"], ["중단된 질문"])

    def test_compaction_budget_rereads_turns_at_commit_and_after_commit(self):
        def estimator(value):
            return 1 if value.startswith(GROUNDING_NOTICE) else len(value)

        for compact in (compact_session, maybe_auto_compact):
            with self.subTest(compact=compact.__name__):
                session_id = self.store.create_session(context_limit_tokens=10, buffer_ratio=0)["session_id"]
                completed = self.add_turn(session_id, "답변을 마친 질문")
                pending = self.store.append_turn(session_id, question="대기", mode="auto")
                writer = SessionStore(self.db_path)

                def llm(_):
                    writer.finish_turn(pending["turn_id"], status="completed", answer_text="결과", route="T-01")
                    writer.append_turn(session_id, question="저장 전", mode="auto")
                    return json.dumps({**{key: [] for key in HANDOFF_KEYS}, "summary_text": "메모"})

                save_compaction = self.store._save_compaction

                def save_and_append(*args, **kwargs):
                    record = save_compaction(*args, **kwargs)
                    writer.append_turn(session_id, question="저장 후", mode="auto")
                    return record

                with patch.object(self.store, "_save_compaction", side_effect=save_and_append):
                    result = compact(self.store, session_id, llm=llm, estimator=estimator)
                self.assertEqual(result["compaction"]["through_seq"], completed["seq"])
                tokens_at_commit = 1 + len("대기\n결과\nT-01") + len("저장 전\n\n")
                self.assertEqual(self.store.latest_compaction(session_id)["tokens_after"], tokens_at_commit)
                live = build_active_context(self.store, session_id, estimator=estimator)
                self.assertEqual(live["active_tokens"], tokens_at_commit + len("저장 후\n\n"))
                self.assertEqual(result["budget"], {key: live[key] for key in result["budget"]})

    def test_compaction_retries_when_another_checkpoint_is_saved(self):
        session_id = self.store.create_session()["session_id"]
        for question in ("첫째", "둘째", "셋째"):
            self.add_turn(session_id, question)
        prompts = []

        def llm(messages):
            prompts.append(json.loads(messages[1]["content"]))
            if len(prompts) == 1:
                compact_session(SessionStore(self.db_path), session_id, keep_recent_turns=2)
            return json.dumps({**{key: [] for key in HANDOFF_KEYS}, "summary_text": "메모"})

        result = compact_session(self.store, session_id, keep_recent_turns=0, llm=llm)
        latest, first = self.store.list_compactions(session_id)
        self.assertEqual([first["through_seq"], latest["through_seq"]], [1, 3])
        self.assertEqual(result["compaction"], latest)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1]["previous_handoff"]["handoff_items"], first["handoff_items"])
        self.assertEqual([item["question"] for item in latest["handoff_items"]["completed_topics"]], ["첫째", "둘째", "셋째"])

    def test_compaction_retries_when_document_scope_changes_during_summarization(self):
        session_id = self.store.create_session()["session_id"]
        old = self.add_turn(session_id, "이전 문서 질문", document_scope=[["d_old", "v1"]])
        prompts = []

        def llm(messages):
            prompts.append(json.loads(messages[1]["content"]))
            if len(prompts) == 1:
                SessionStore(self.db_path).append_turn(session_id, question="문서 선택 해제", mode="auto", document_scope=[])
            return json.dumps({**{key: [] for key in HANDOFF_KEYS}, "summary_text": "메모"})

        result = compact_session(self.store, session_id, llm=llm)
        self.assertEqual([payload["active_document_ids"] for payload in prompts], [["d_old"], []])
        self.assertEqual(result["compaction"]["handoff_items"]["active_documents"], [])
        self.assertEqual(result["compaction"]["through_seq"], old["seq"])
        self.assertEqual(len(self.store.list_compactions(session_id)), 1)


class CompactBeforeTests(unittest.TestCase):
    def test_boundary_fold_is_safe_when_another_request_already_compacted(self):
        from rag.web.compaction import compact_before
        with tempfile.TemporaryDirectory() as directory:
            store = SessionStore(Path(directory) / "s.db")
            store.init()
            session_id = store.create_session()["session_id"]
            for index in range(9):
                turn = store.append_turn(session_id, question=f"질문 {index}", mode="auto", status="queued")
                store.finish_turn(turn["turn_id"], status="completed", answer_text="답", route="general_chat")
            # Two overlapping requests both want to keep turns 2-9 and fold turn 1.
            first = compact_before(store, session_id, before_seq=2)
            second = compact_before(store, session_id, before_seq=2)
            self.assertEqual(first["compaction"]["through_seq"], 1)
            self.assertIsNone(second)
            active = build_active_context(store, session_id)
            self.assertEqual([turn["question"] for turn in active["history"]], [f"질문 {i}" for i in range(1, 9)])
