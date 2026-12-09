"""자료함 업로드·보존·검색 범위와 웹 T-01을 실제 모델 호출 없이 검사한다."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import json
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rag.nodes.draft_answer import DraftAnswerNode
from rag.web.conversation import comparison_followup, evidence_question
from rag.web.query_router import route_question
from rag.web.workspace import Workspace, MAX_UPLOAD_BYTES, _context_source_spans
from rag.web.chat import is_document_request
from rag.contracts import ContextSpan
from types import SimpleNamespace
from scripts.run_rag_demo import Demo, make_handler

ROOT = Path(__file__).resolve().parents[1]
# The checkout runtime lives in bin/ on macOS·Linux and in Scripts/ on Windows.
PDF_PYTHON = next((path for path in (ROOT / ".venv/bin/python", ROOT / ".venv/Scripts/python.exe")
                   if path.exists()), ROOT / ".venv/bin/python")


def fixture(root):
    text = "2025년 budget 사업비는 120백만원이다."
    locator = dict(type="pdf_page_bbox", pdf_page=1, bbox=[0, 0, 100, 20], units="pt",
                   coordinate_space="pymupdf_unrotated_page")
    block = dict(block_id="b1", doc_id="seed", version_sha256="v1", pdf_page=1, text=text,
                 source_locator=locator, extraction_method="native_text", verification_status="unverified")
    chunk = dict(chunk_id="source", doc_id="seed", version_sha256="v1", text=text, search_text=text,
        pdf_pages=[1], source_block_ids=["b1"], document_title="기본 문서",
        source_spans=[dict(block_id="b1", pdf_page=1, start_char=0, end_char=len(text), source_locator=locator)])
    chunks, blocks = root / "chunks.jsonl", root / "blocks.jsonl"
    chunks.write_text(json.dumps(chunk, ensure_ascii=False) + "\n", encoding="utf-8")
    blocks.write_text(json.dumps(block, ensure_ascii=False) + "\n", encoding="utf-8")
    return Demo(chunks, blocks, None)


class QueryRoutingTests(unittest.TestCase):
    def test_common_questions_choose_the_intended_workflow(self):
        cases = {
            "2025년 경상운영비는 얼마야? 근거 페이지도 알려줘.": "qa",
            "2025년 경상운영비를 확인해줘.": "qa",
            "경상운영비 5,000백만원 이상 기준에 맞아?": "criteria_review",
            "2025년 경상운영비가 5,000백만원 이상이어야 한다는 기준을 충족해?": "criteria_review",
            "출연금이 2,500백만원 이상인지 검토해줘": "criteria_review",
            "4,500백만원을 넘는지 확인해줘": "criteria_review",
            "이 사업계획서가 평가 기준을 충족해?": "criteria_review",
            "2025년 경상운영비는 4,566백만원이 맞아?": "claim_verification",
            "그럼 2024년은?": "qa",
            "112페이지는 왜 근거에 포함되지 않은 거지?": "qa",
            "직전 검색 후보와 최종 인용 보여줘.": "qa",
            "2024년과 2025년 경상운영비를 비교해줘.": "comparison",
            "2024년 대비 2025년 경상운영비 증가액과 증가율을 알려줘.": "comparison",
            "2024년과 2025년 경상운영비 금액을 나란히 보여줘.": "comparison",
            "몇 퍼센트 차이가 나는거지?": "comparison",
            "이 문서 전체를 핵심 위주로 요약해줘.": "summary",
            "이 문서에 대해서 간략히 설명해줘.": "summary",
            "2025년 경상운영비 관련 단락만 요약해줘.": "qa",
            "2025년 경상운영비는 4,566백만원이다. 이 주장을 검증해줘.": "claim_verification",
            "2025년 경상운영비가 2024년보다 34백만원 증가했다는 말이 맞아?": "claim_verification",
            "사업 계획과 예산을 구분해 요약하고, 경상운영비 표의 2024·2025 금액을 따로 적어줘.": "qa",
            "보고서를 요약하고 2024년과 2025년 경상운영비를 비교해줘.": "clarification",
        }
        for query, kind in cases.items():
            with self.subTest(query=query):
                self.assertEqual(route_question(query)[0], kind)

    def test_search_keywords_and_claim_statements_preserve_requested_subject(self):
        self.assertEqual(route_question("조달재원 출연금 관련 원문만 찾아줘."), ("search", "조달재원 출연금"))
        with self.assertRaisesRegex(ValueError, "키워드"):
            route_question("검색만 해줘.")
        self.assertEqual(route_question("2025년 경상운영비가 5,000백만원이라는 말이 맞아? 원문으로 확인해줘."),
                         ("claim_verification", "2025년 경상운영비가 5,000백만원이다."))
        self.assertEqual(route_question("다음 문장 검증:\nA이다.\nB이다."), ("claim_verification", "A이다.\nB이다."))
        self.assertEqual(route_question("경상운영비는 4,566백만원이 맞아?"),
                         ("claim_verification", "경상운영비는 4,566백만원이다."))
        self.assertEqual(route_question("요약은 빼고 출연금 찾아줘"), ("search", "출연금"))

    def test_change_followup_reuses_previous_comparison_metric_and_periods(self):
        previous = dict(kind="comparison", comparison_result=dict(spec=dict(metric="경상운영비",
            baseline_target_id=None, targets=[dict(target_id="t1", period=dict(label="2024년")),
                                              dict(target_id="t2", period=dict(label="2025년"))])))
        self.assertEqual(comparison_followup("몇 퍼센트 차이가 나는거지?", previous),
                         "2024년 대비 2025년 경상운영비 증감률을 알려줘")
        self.assertEqual(comparison_followup("얼마나 늘었어?", previous),
                         "2024년 대비 2025년 경상운영비 증감액을 알려줘")
        self.assertEqual(comparison_followup("증감은?", previous),
                         "2024년 대비 2025년 경상운영비 증감액과 증감률을 알려줘")
        for query in ("2023년과 비교하면 몇 퍼센트야?", "출연금은 얼마야?"):
            with self.subTest(query=query):
                self.assertIsNone(comparison_followup(query, previous))
        self.assertIsNone(comparison_followup("몇 퍼센트 차이야?", dict(kind="workflow")))

    def test_page_content_questions_are_not_evidence_audits(self):
        for query in ("115쪽에서 제외 대상 사업은 뭐야?", "p.40에 누락된 항목이 있어?", "113쪽 표에서 빠진 연도는?"):
            with self.subTest(query=query):
                self.assertIsNone(evidence_question(query))
        for query in ("112쪽 근거가 왜 빠졌어?", "1페이지와 112페이지는 왜 근거에 포함되지 않은거지?",
                      "직전 답변 근거 보여줘", "최종 인용은?"):
            with self.subTest(query=query):
                self.assertIsNotNone(evidence_question(query))


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf_data = None
        if PDF_PYTHON.exists():
            code = """import pymupdf,sys
d=pymupdf.open();p=d.new_page();p.insert_text((60,80),'Project Aurora budget 200 in 2025.');d.new_page();sys.stdout.buffer.write(d.tobytes())
"""
            result = subprocess.run([str(PDF_PYTHON), "-c", code], capture_output=True, check=True)
            cls.pdf_data = result.stdout

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.generator = DraftAnswerNode("mock-model", "http://localhost:11434")
        self.seed = fixture(self.root)
        self.manager = Workspace(self.root/"library", Demo, seed=self.seed,
            pdf_python=str(PDF_PYTHON) if self.pdf_data else None, draft_node=self.generator)
        guard = patch("rag.llm.ollama_client.urlopen", side_effect=AssertionError("No live calls"))
        guard.start(); self.addCleanup(guard.stop)
        self.seed_id = self.manager.list_documents()["documents"][0]["id"]

    def tearDown(self):
        self.manager.close()
        self.temporary.cleanup()

    def wait(self, id):
        limit = time.monotonic() + 25
        while time.monotonic() < limit:
            job = self.manager.job(id)
            if job["status"] in ("completed", "error"):
                return job
            time.sleep(.03)
        self.fail("Job did not finish")

    def upload(self):
        if not self.pdf_data:
            self.skipTest("PyMuPDF runtime not available")
        result = self.wait(self.manager.upload("Aurora.pdf", self.pdf_data)["id"])
        self.assertEqual(result["status"], "completed", result.get("error"))
        return result["result"]["id"]

    @staticmethod
    def model(*, messages, **_):
        payload = json.loads(messages[-1]["content"])
        if "claim" in payload:
            claim = payload["claim"]
            return json.dumps(dict(claim_id=claim["claim_id"], verdict="supported", reason="모의 판정"))
        item = payload["evidence"][0]
        return json.dumps(dict(claims=[dict(claim_text="모의 budget 답변", evidence_refs=[item["chunk_id"]])], unanswered_items=[]))

    def test_standalone_claim_verification_preserves_each_statement_and_anchors_the_conflict(self):
        statements = ["2025년 budget 사업비는 120백만원이다.", "2025년 budget 사업비는 300백만원이다.",
                      "2025년 budget 사업비는 얼마야?"]
        request = self.manager.verify("\n".join(statements), 3, [self.seed_id], "claim-demo")
        job = self.wait(request["id"])
        self.assertEqual(job["status"], "completed", job.get("error"))
        result = job["result"]
        self.assertEqual(result["kind"], "claim_verification")
        self.assertEqual([item["statement"] for item in result["claim_result"]["findings"]], statements)
        self.assertEqual([item["verdict"] for item in result["claim_result"]["findings"]],
                         ["supported", "contradicted", "insufficient"])
        self.assertEqual([source["claim_id"] for source in result["sources"]], ["claim_0001", "claim_0002"])
        anchor, = result["sources"][1]["source_spans"]
        self.assertTrue(anchor["verified_anchor"])
        self.assertIn("120백만원", anchor["text"])

    def test_summary_uses_document_inventory_without_a_model(self):
        self.manager.draft_node = None
        self.seed.page_count_override = 3
        request = self.manager.summary("", 3, [self.seed_id], "summary-demo")
        job = self.wait(request["id"])
        self.assertEqual(job["status"], "completed", job.get("error"))
        result = job["result"]
        self.assertEqual(result["kind"], "summary")
        document, = result["summary_result"]["documents"]
        self.assertEqual((document["page_count"], document["examined_pages"], document["unavailable_pages"]),
                         (3, [1], [2, 3]))
        source, = result["sources"]
        self.assertTrue(source["summary_passage"])
        self.assertEqual(source["pages"], [1])

    def test_initial_catalog_no_paths_and_unknown_id_rejected(self):
        response = self.manager.list_documents()
        self.assertEqual(len(response["documents"]),1)
        self.assertNotIn(str(self.root),json.dumps(response))
        for id in ("../outside", "unknown", None):
            with self.assertRaises(ValueError): self.manager.info(id if id is not None else "none")

    def test_rename_archive_restore_preserves_source_and_persists(self):
        self.manager.update_document(self.seed_id,title="바꾼 자료 이름",active=False)
        self.assertTrue((self.root/"chunks.jsonl").exists())
        with self.assertRaises(ValueError): self.manager.search("budget",3,[self.seed_id])
        other = Workspace(self.root/"library", Demo, seed=self.seed)
        try:
            row = other.list_documents()["documents"][0]
            self.assertEqual((row["title"],row["active"]),("바꾼 자료 이름",False))
            other.update_document(self.seed_id,active=True)
            self.assertEqual(other.search("budget",3,[self.seed_id])["sources"][0]["title"],"바꾼 자료 이름")
        finally: other.close()

    def test_bad_metadata_or_selection_not_used_for_paths(self):
        for title in ("", " ", 42, "x"*121):
            with self.assertRaises(ValueError): self.manager.update_document(self.seed_id,title=title)
        for ids in ([],"string",["unknown"],[{}]):
            with self.assertRaises(ValueError): self.manager.search("budget",3,ids)
        with self.assertRaises(ValueError): self.manager._owned_path("../escape")
        with self.assertRaises(ValueError): self.manager._owned_path("/absolute")

    def test_upload_extracts_indexes_and_previews_original_blank_page(self):
        key=self.upload()
        info=self.manager.info(key)
        self.assertEqual(info["page_count"],2)
        record=self.manager.records[key]
        extraction=self.manager._owned_path(record["blocks"]).parent
        manifest=json.loads((extraction/"manifest.json").read_text())
        self.assertTrue(Path(manifest["local_file"]).is_file())
        report=json.loads((self.manager._owned_path(record["chunks"]).parent/"chunking_report.json").read_text())
        self.assertTrue(Path(report["input_dir"]).is_dir())
        self.assertTrue(Path(report["output_dir"]).is_dir())
        self.assertEqual(self.manager.list_documents()["documents"][-1]["no_native_text_pages"],[2])
        sources=self.manager.search("Aurora budget",3,[key])["sources"]
        self.assertTrue(sources)
        self.assertEqual(sources[0]["document_key"],key)
        self.assertIn("Aurora",sources[0]["text"])
        self.assertEqual(sources[0]["document_version"],info["version"])
        self.assertTrue(self.manager.preview(key,2).startswith(b"\x89PNG"))
        self.assertTrue(self.manager.preview(key,1,sources[0]["chunk_id"]).startswith(b"\x89PNG"))
        self.manager.update_document(key,active=False)
        duplicate=self.wait(self.manager.upload("same-content.pdf",self.pdf_data)["id"])
        self.assertEqual(duplicate["result"]["id"],key)
        self.assertEqual(len(self.manager.list_documents()["documents"]),2)

    def test_uploaded_records_reload_and_keep_source_references(self):
        key=self.upload()
        other=Workspace(self.root/"library",Demo,pdf_python=PDF_PYTHON)
        try:
            result=other.search("Aurora",3,[key])
            self.assertTrue(result["sources"])
            self.assertEqual(result["sources"][0]["source_spans"][0]["pdf_page"],1)
        finally: other.close()

    def test_selection_excludes_other_document(self):
        key=self.upload()
        self.assertFalse(self.manager.search("Aurora",3,[self.seed_id])["sources"])
        combined=self.manager.search("budget",3,[self.seed_id,key])
        self.assertEqual({source["document_key"] for source in combined["sources"]},{self.seed_id,key})

    def test_invalid_upload_is_not_added(self):
        if not self.pdf_data: self.skipTest("PyMuPDF runtime not available")
        for filename,content in (("../bad.pdf",self.pdf_data),("bad.txt",self.pdf_data),("bad.pdf",b"not PDF"),("big.pdf",b"%PDF-"+b"x"*MAX_UPLOAD_BYTES)):
            with self.assertRaises(ValueError): self.manager.upload(filename,content)
        job=self.wait(self.manager.upload("broken.pdf",b"%PDF-invalid file")["id"])
        self.assertEqual(job["status"],"error")
        self.assertEqual(len(self.manager.list_documents()["documents"]),1)

    def test_criteria_review_asks_for_missing_metric_without_running_model(self):
        query = "4,500백만원을 넘는지 확인해줘"
        with patch.object(self.generator.client, "chat") as model:
            routed = self.manager.ask(query, 3, [self.seed_id], "threshold-without-metric")
            data = self.wait(routed["job_id"])["result"]
        self.assertEqual(routed["route"], "criteria_review")
        self.assertEqual(data["criteria_result"]["outcome"], "needs_clarification")
        self.assertEqual(data["criteria_result"]["unprocessed_criteria"][0]["original_text"], query)
        self.assertEqual(data["sources"], [])
        model.assert_not_called()

    def test_history_lookup_recalls_question_before_the_named_turn_without_documents_or_model(self):
        first = "2024년과 2025년 경상운영비를 비교해줘."
        history = [dict(query=first, kind="comparison"),
                   dict(query="혹시 2026년도 경상운영비도 있나?", kind="workflow")]
        with patch.object(self.generator.client, "chat") as model, patch.object(self.manager, "_inputs") as inputs:
            routed = self.manager.ask("내가 2026년도 경상운영비 물어보기 전에 뭘 물어봤더라?", 3, [],
                                      "recall", conversation_history=history)
        self.assertEqual(routed["route"], "history")
        self.assertEqual(routed["result"]["questions"], [first])
        self.assertEqual(routed["result"]["sources"], [])
        model.assert_not_called()
        inputs.assert_not_called()

    def test_general_chat_can_use_history_without_a_document_index(self):
        history = [dict(query="내 별명은 별빛이야.", kind="chat", answer="별빛이라고 부를게요.")]
        model_output = ['{"route":"chat","answer":""}', "별빛이라고 하셨어요."]
        with patch.object(self.generator.client, "chat", side_effect=model_output) as model, \
                patch.object(self.manager, "_inputs") as inputs:
            job = self.manager.ask("내 별명은 뭐였지?", 3, [], "nickname", conversation_history=history)
            result = self.wait(job["job_id"])["result"]
        self.assertEqual(result["kind"], "chat")
        self.assertEqual(result["answer"], "별빛이라고 하셨어요.")
        sent = json.loads(model.call_args.args[0][-1]["content"])
        self.assertEqual(sent["history"], [{"user": history[0]["query"], "assistant": history[0]["answer"], "kind": "chat"}])
        self.assertEqual(model.call_count, 2)
        self.assertIn("response_format", model.call_args_list[0].kwargs)
        self.assertIn("write answer in Korean as a clarifying question",
                      model.call_args_list[0].args[0][0]["content"])
        self.assertNotIn("response_format", model.call_args_list[1].kwargs)
        inputs.assert_not_called()

    def test_clear_greeting_uses_one_conversational_call_without_search(self):
        with patch.object(self.generator.client, "chat", return_value="안녕하세요! 무엇을 도와드릴까요?") as model, \
                patch.object(self.manager, "_inputs") as inputs:
            job = self.manager.ask("안녕하세요!", 3, [self.seed_id], "chat_greeting",
                                   conversation_history=[])
            result = self.wait(job["job_id"])["result"]
        self.assertEqual(result["kind"], "chat")
        self.assertEqual(result["answer"], "안녕하세요! 무엇을 도와드릴까요?")
        model.assert_called_once()
        self.assertNotIn("response_format", model.call_args.kwargs)
        self.assertIn("Write the answer in Korean", model.call_args.args[0][0]["content"])
        inputs.assert_not_called()

    def test_explicit_and_model_routed_document_queries_keep_the_qa_workflow(self):
        history = []
        docs = [self.seed_id]
        with patch.object(self.manager, "_qa_worker") as tool:
            routed = self.manager.ask("이 문서에서 budget이 얼마야?", 3, docs, "explicit", conversation_history=history)
            self.assertEqual(routed["route"], "qa")
        with patch.object(self.generator.client, "chat", side_effect=lambda *a, **kw:
                '{"route":"document","answer":""}' if a else self.model(**kw)):
            routed = self.manager.ask("budget 금액은?", 3, docs, "classify", conversation_history=history)
            final = self.wait(routed["job_id"])
        self.assertEqual(final["kind"], "qa")
        self.assertEqual(final["result"]["kind"], "workflow")
        self.assertTrue(final["result"]["sources"])

    def test_history_uncertainty_and_missing_document_do_not_search(self):
        history = [dict(query="2026년 경상운영비는?", kind="workflow"),
                   dict(query="혹시 2026년도 경상운영비도 있나?", kind="workflow")]
        with patch.object(self.generator.client, "chat") as model, patch.object(self.manager, "_inputs") as inputs:
            recall = self.manager.ask("내가 2026년도 경상운영비 물어보기 전에 뭘 물어봤더라?", 3, [],
                                      "multiple", conversation_history=history)
            missing = self.manager.ask("이 PDF 전체를 요약해줘.", 3, [], "missing-pdf", conversation_history=history)
        self.assertEqual(len(recall["result"]["questions"]), 2)
        self.assertEqual(missing["route"], "clarification")
        model.assert_not_called()
        inputs.assert_not_called()

    def test_document_fact_questions_never_fall_back_to_small_talk(self):
        history = [dict(query="2024년과 2025년 경상운영비를 비교해줘.", kind="comparison")]
        for query, route in (("인건비는 몇 퍼센트 늘었어?", "comparison"),
                             ("출연금이 맞다는 주장을 검증해줘: 출연금은 2,638백만원이다.", "claim_verification")):
            with self.subTest(query=query), patch.object(self.generator.client, "chat") as model, \
                    patch.object(self.manager, "_submit_review",
                                 return_value=dict(kind=route, id="job")) as submit:
                routed = self.manager.ask(query, 3, [self.seed_id], "fact-" + route, conversation_history=history)
                self.assertEqual(routed["route"], route)
                self.assertNotEqual(submit.call_args.args[0], "chat")
                model.assert_not_called()
        for query in ("인건비는 2024년에 얼마였어?", "연구장비 예산이 늘었어?", "기준을 충족해?"):
            with self.subTest(query=query):
                self.assertTrue(is_document_request(query, "qa", []))
        self.assertFalse(is_document_request("내 별명은 뭐였지?", "qa", []))

    def test_criteria_sources_keep_the_wider_n02_context(self):
        span = ContextSpan("b1", 0, 9, 2, {"type": "pdf_page_bbox", "pdf_page": 3})
        item = SimpleNamespace(context_spans=[span])
        self.assertEqual(_context_source_spans(item, {"b1": {"text": "단위경상운영비 4,566"}}),
                         [dict(block_id="b1", start_char=2, end_char=11, text="경상운영비 4,5",
                               source_locator={"type": "pdf_page_bbox", "pdf_page": 3})])

    def test_search_never_calls_model(self):
        with patch.object(self.generator.client,"chat") as model:
            result=self.manager.search("budget",3,[self.seed_id])
        model.assert_not_called(); self.assertEqual(result["kind"],"search")

    def test_web_qa_uses_t01_and_deduplicates_same_request(self):
        with patch.object(self.generator.client,"chat",side_effect=self.model) as model:
            first=self.manager.qa("budget",3,[self.seed_id],"web-request-1")
            second=self.manager.qa("budget",3,[self.seed_id],"web-request-1")
            self.assertEqual(first["id"],second["id"])
            job=self.wait(first["id"])
        self.assertEqual(job["status"],"completed",job.get("error"))
        data=job["result"]
        self.assertEqual(data["workflow_result"]["status"],"success")
        self.assertEqual(set(data["trace"]),{"n01","n02","n04","n03"})
        # Rejected N-04 drafts stay out of the public response and conversation exports.
        self.assertTrue(all(set(stage) == {"status", "outcome"} for stage in data["trace"].values()))
        self.assertNotIn("모의 budget 답변", json.dumps(data["trace"], ensure_ascii=False))
        self.assertEqual(data["workflow_result"]["verified_claims"][0]["evidence_refs"],["source"])
        self.assertEqual(model.call_count,2)
        with self.assertRaises(ValueError): self.manager.qa("different",3,[self.seed_id],"web-request-1")

    def test_uploaded_pdf_is_actual_input_of_qa(self):
        key=self.upload()
        with patch.object(self.generator.client,"chat",side_effect=self.model):
            job=self.wait(self.manager.qa("Aurora budget",3,[key],"upload-qa")["id"])
        result=job["result"]["workflow_result"]
        self.assertEqual(result["verified_claims"][0]["sources"][0]["document_version"],self.manager.info(key)["version"])
        self.assertNotEqual(result["verified_claims"][0]["sources"][0]["document_id"],"seed")

    def test_qa_uses_previous_year_context_only_for_followups(self):
        scope = [self.seed_id]
        with patch.object(self.generator.client, "chat", side_effect=self.model) as model:
            first = self.wait(self.manager.qa("2025년 budget 사업비를 알려줘", 3, scope, "first")["id"])
            followup = self.wait(self.manager.qa("그럼 2024년은?", 3, scope, "followup",
                                               previous_request_ref="first")["id"])
            fresh = self.wait(self.manager.qa("budget", 3, scope, "fresh",
                                            previous_request_ref="first")["id"])
        self.assertEqual(first["status"], "completed", first.get("error"))
        self.assertEqual(followup["result"]["conversation"], dict(previous_request_ref="first",
            effective_query="2024년 budget 사업비를 알려줘", method="year_reference"))
        self.assertIn("2024", followup["result"]["query_tokens"])
        self.assertNotIn("2025", followup["result"]["query_tokens"])
        self.assertNotIn("conversation", fresh["result"])
        self.assertFalse(any("followup" in json.loads(call.kwargs["messages"][-1]["content"])
                             for call in model.call_args_list))

    def test_qa_rewrites_general_followup_and_recovers_from_invalid_model_output(self):
        scope = [self.seed_id]
        with patch.object(self.generator.client, "chat", side_effect=self.model):
            self.wait(self.manager.qa("budget 사업비를 알려줘", 3, scope, "first")["id"])

        def model(*, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            if "followup" in payload:
                self.assertIn("In query, rewrite the follow-up as a standalone Korean search query in one sentence",
                              messages[0]["content"])
                self.assertEqual(payload["previous_question"], "budget 사업비를 알려줘")
                self.assertEqual(payload["previous_answer"], ["모의 budget 답변"])
                if "올해" in payload["followup"]:
                    return '{"query":"올해 budget 사업비는 얼마야?"}'
                return "malformed JSON"
            return self.model(messages=messages, **kwargs)

        with patch.object(self.generator.client, "chat", side_effect=model):
            rewritten = self.wait(self.manager.qa("그럼 올해는?", 3, scope, "rewrite",
                                                previous_request_ref="first")["id"])["result"]
            fallback = self.wait(self.manager.qa("그럼 작년은?", 3, scope, "fallback",
                                               previous_request_ref="first")["id"])["result"]
        self.assertEqual(rewritten["conversation"]["effective_query"], "올해 budget 사업비는 얼마야?")
        self.assertEqual(fallback["conversation"]["method"], "combined_question")
        self.assertIn("budget 사업비를 알려줘", fallback["conversation"]["effective_query"])

    def test_qa_evidence_audit_reads_actual_rank_and_citation_without_running_model(self):
        scope = [self.seed_id]
        with patch.object(self.generator.client, "chat", side_effect=self.model):
            first = self.wait(self.manager.qa("budget 근거와 함께 알려줘", 3, scope, "first")["id"])["result"]
        self.assertEqual(first["evidence_report"]["candidates"][0]["rank"], 1)
        self.assertEqual(first["evidence_report"]["citations"][0]["pages"], [1])
        with patch.object(self.generator.client, "chat", side_effect=AssertionError("No model for audit")) as model:
            query = "1페이지와 112페이지는 왜 근거에 포함되지 않은거지?"
            audit = self.wait(self.manager.qa(query, 1, scope, "audit",
                                             previous_request_ref="first")["id"])["result"]["evidence_audit"]
            unavailable = self.wait(self.manager.qa("직전 검색 후보 보여줘", 1, scope, "audit-missing",
                previous_request_ref="unknown")["id"])["result"]["evidence_audit"]
        model.assert_not_called()
        self.assertEqual(audit["previous_request_ref"], "first")
        self.assertEqual(audit["candidates"], first["evidence_report"]["candidates"])
        self.assertEqual(audit["citations"], first["evidence_report"]["citations"])
        self.assertIn("최종 인용에 포함됐어요", audit["checks"][0]["message"])
        self.assertIn("목록에 없어요", audit["checks"][1]["message"])
        self.assertEqual(unavailable["status"], "unavailable")
        with self.assertRaises(ValueError):
            self.manager.qa(query, 1, scope, "audit", previous_request_ref="unknown")

    def test_auto_ask_continues_a_comparison_with_the_same_metric(self):
        scope = [self.seed_id]
        spec = dict(metric="budget", baseline_target_id=None,
                    targets=[dict(target_id="t1", period=dict(label="2024년")),
                             dict(target_id="t2", period=dict(label="2025년"))])
        with self.manager.lock:
            key = self.manager._new_job("comparison")
            self.manager.jobs[key].update(request_ref="cmp-first", status="completed", result=dict(
                kind="comparison", document_ids=scope, comparison_result=dict(spec=spec)))
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="job")) as compare:
            routed = self.manager.ask("몇 퍼센트 차이가 나는거지?", 3, scope, "cmp-next",
                                      previous_request_ref="cmp-first")
            other = self.upload()
            fresh = self.manager.ask("몇 퍼센트 차이가 나는거지?", 3, [other], "cmp-other",
                                     previous_request_ref="cmp-first")
        self.assertEqual(routed, dict(route="comparison", job_id="job"))
        self.assertEqual(compare.call_args_list[0].args[0], "2024년 대비 2025년 budget 증감률을 알려줘")
        self.assertEqual(compare.call_args_list[0].kwargs["conversation"]["method"], "comparison_reference")
        self.assertEqual(fresh["route"], "comparison")
        self.assertEqual(compare.call_args_list[1].args[0], "몇 퍼센트 차이가 나는거지?")

    def comparison_record(self, ref, turn, metric="경상운영비", *, key=None, baseline=2024, version=None):
        key = key or self.seed_id
        return dict(turn=turn, request_ref=ref, document_key=key,
            version=version if version is not None else self.manager.demo(key).version, metric=metric,
            years=[2024, 2025], baseline_year=baseline, baseline_source="explicit" if baseline else None,
            constraints=[dict(type="unit", value="백만원")], operations=["difference"] if baseline else [],
            confirmed=True)

    def test_comparison_uses_earlier_valid_context_across_scope_changes_without_server_history(self):
        other = self.upload()
        query = "아까 경상운영비는 몇 퍼센트 차이였어?"
        history = dict(turn=5, records=[self.comparison_record("first", 1)])
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="job")) as compare:
            missing = self.manager.ask(query, 3, [other], "excluded", comparison_context=history)
            self.assertEqual(missing["result"]["comparison_context"]["reason"], "context_unavailable")
            compare.assert_not_called()
            result = self.manager.ask(query, 3, [other, self.seed_id], "available", comparison_context=history)
        self.assertEqual(result, dict(route="comparison", job_id="job"))
        self.assertFalse(self.manager.jobs.get("first"))
        self.assertEqual(compare.call_args.args[:4], (query, 3, [self.seed_id], "available"))
        spec = compare.call_args.kwargs["resolved_spec"]
        self.assertEqual(spec.metric, "경상운영비")
        self.assertEqual([target.period.value for target in spec.targets], [2024, 2025])
        self.assertEqual(spec.operations, ["percent_change"])
        self.assertEqual(spec.baseline_source, "explicit")
        self.assertEqual(spec.constraints[0].value, "백만원")

    def test_comparison_result_followup_resumes_the_immediately_previous_comparison(self):
        scope = [self.seed_id]
        query = "아니 그래서 비교만 하지 말고 너가 비교한 결과를 말을 해줘야지 "
        history = dict(turn=3, records=[self.comparison_record("older", 1, "인건비"),
                                       self.comparison_record("previous", 2, baseline=None)])
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="job")) as compare:
            result = self.manager.ask(query, 3, scope, "explain", comparison_context=history)
        self.assertEqual(result["route"], "comparison")
        self.assertEqual(compare.call_args.kwargs["resolved_spec"].metric, "경상운영비")
        self.assertEqual(compare.call_args.kwargs["resolved_spec"].operations, [])
        self.assertEqual(compare.call_args.kwargs["conversation"]["previous_request_ref"], "previous")

    def test_unqualified_result_question_only_inherits_an_immediate_comparison(self):
        scope = [self.seed_id]
        query = "그래서 결과가 뭐야?"
        history = dict(records=[self.comparison_record("earlier", 1)])
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="compare-job")) as compare, \
                patch.object(self.manager, "qa", return_value=dict(kind="qa", id="qa-job")):
            now = self.manager.ask(query, 3, scope, "now", comparison_context=dict(history, turn=2))
            later = self.manager.ask(query, 3, scope, "later", comparison_context=dict(history, turn=4))
            new = self.manager.ask("2025년 감사 결과를 설명해줘.", 3, scope, "new",
                                   comparison_context=dict(history, turn=2))
        self.assertEqual(now["route"], "comparison")
        self.assertEqual(later["route"], "qa")
        self.assertEqual(new["route"], "qa")
        compare.assert_called_once()

    def test_result_followup_does_not_substitute_a_comparison_from_a_different_turn(self):
        other = self.upload()
        history = dict(turn=3, records=[self.comparison_record("older", 1),
                       self.comparison_record("latest", 2, key=other)])
        with patch.object(self.manager, "compare") as compare:
            result = self.manager.ask("방금 비교한 결과를 설명해줘.", 3, [self.seed_id], "result",
                                      comparison_context=history)
        self.assertEqual(result["result"]["comparison_context"]["reason"], "context_unavailable")
        compare.assert_not_called()

    def test_comparison_ema_changes_display_order_and_asks_before_selecting(self):
        queryset = "아까 비교한 건 몇 퍼센트였어?"
        scope = [self.seed_id]
        records = [self.comparison_record("old-one", 1), self.comparison_record("old-two", 2),
                   self.comparison_record("recent", 3, "연구직접비")]
        history = dict(turn=5, records=records)
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="job")) as compare:
            result = self.manager.ask(queryset, 3, scope, "choose", comparison_context=history)
            comparison = result["result"]["comparison_context"]
            self.assertEqual(comparison["reason"], "comparison_choice_required")
            candidates = comparison["candidates"]
            self.assertEqual([candidate["ref"] for candidate in candidates], ["old-two", "recent"])
            self.assertEqual([candidate["recent_rank"] for candidate in candidates], [2, 1])
            self.assertEqual([candidate["score"] for candidate in candidates], [.2304, .16])
            compare.assert_not_called()
            self.manager.ask(queryset, 3, scope, "selected",
                             comparison_context=dict(history, turn=6, choice="recent"))
            self.assertEqual(compare.call_args.kwargs["resolved_spec"].metric, "연구직접비")

    def test_comparison_unconfirmed_turn_does_not_increase_score_and_bare_turn_remains_ambiguous(self):
        scope = [self.seed_id]
        records = [self.comparison_record("first", 1),
                   dict(self.comparison_record("last", 2, "연구직접비"), confirmed=False)]
        result = self.manager.ask("몇 퍼센트 차이야?", 3, scope, "ambiguous",
                                  comparison_context=dict(turn=3, records=records))
        candidates = result["result"]["comparison_context"]["candidates"]
        self.assertEqual([candidate["ref"] for candidate in candidates], ["first", "last"])
        self.assertEqual(candidates[1]["score"], 0)

    def test_difference_without_baseline_uses_the_earlier_year(self):
        records = [self.comparison_record("current", 1, baseline=None)]
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="job")) as compare:
            routed = self.manager.ask("차액은 얼마야?", 3, [self.seed_id], "difference",
                                      comparison_context=dict(turn=2, records=records))
        self.assertEqual(routed["route"], "comparison")
        spec = compare.call_args.kwargs["resolved_spec"]
        self.assertEqual(spec.operations, ["difference"])
        self.assertEqual(spec.baseline_source, "default_earlier_period")
        self.assertEqual(next(t.period.value for t in spec.targets if t.target_id == spec.baseline_target_id), 2024)

    def test_comparison_rejects_old_document_versions_and_asks_for_missing_baseline(self):
        query = "몇 퍼센트 차이야?"
        scope = [self.seed_id]
        records = [self.comparison_record("old-version", 1, version="obsolete"),
                   self.comparison_record("current", 2, baseline=None)]
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="job")) as compare:
            stale = self.manager.ask(query, 3, scope, "stale",
                                    comparison_context=dict(turn=3, records=records, choice="old-version"))
            self.assertEqual(stale["result"]["comparison_context"]["reason"], "choice_unavailable")
            result = self.manager.ask(query, 3, scope, "baseline", comparison_context=dict(turn=4, records=records))
            self.assertEqual(result["result"]["comparison_context"]["reason"], "baseline_required")
            self.assertEqual([item["baseline_year"] for item in result["result"]["comparison_context"]["candidates"]],
                             [2024, 2025])
            compare.assert_not_called()
            self.manager.ask(query, 3, scope, "selected",
                             comparison_context=dict(turn=5, records=records, choice="current", baseline_year=2025))
        spec = compare.call_args.kwargs["resolved_spec"]
        self.assertEqual(spec.baseline_target_id, spec.targets[1].target_id)

    def test_new_metric_explicit_search_and_year_qa_do_not_inherit_comparisons(self):
        scope = [self.seed_id]
        context = dict(turn=3, records=[self.comparison_record("prior", 1)])
        with patch.object(self.manager, "compare", return_value=dict(kind="comparison", id="job")) as compare, \
                patch.object(self.manager, "qa", return_value=dict(kind="qa", id="qa-job")) as qa:
            query = "2024년 대비 2025년 인건비는 몇 퍼센트 늘었어?"
            self.manager.ask(query, 3, scope, "fresh", comparison_context=context)
            self.assertEqual(compare.call_args.args[0], query)
            self.assertNotIn("resolved_spec", compare.call_args.kwargs)
            search = self.manager.ask("검색: 경상운영비", 3, scope, "search", comparison_context=context)
            self.assertEqual(search["route"], "search")
            self.manager.ask("그럼 2024년은?", 3, scope, "qa", comparison_context=context)
            qa.assert_called_once()

    def test_qa_does_not_read_previous_turn_from_another_scope(self):
        other = self.upload()
        with patch.object(self.generator.client, "chat", side_effect=self.model):
            self.wait(self.manager.qa("budget", 3, [self.seed_id], "first")["id"])
            followup = self.wait(self.manager.qa("그럼 2024년은?", 3, [other], "other-followup",
                previous_request_ref="first")["id"])["result"]
        self.assertEqual(followup["conversation"], dict(previous_request_ref="first",
            effective_query="그럼 2024년은?", method="context_unavailable"))
        with patch.object(self.generator.client, "chat", side_effect=self.model):
            standalone = self.wait(self.manager.qa("budget", 3, [other], "other-standalone",
                previous_request_ref="first")["id"])["result"]
        self.assertNotIn("conversation", standalone)
        audit = self.manager.qa("검색 후보 보여줘", 3, [other], "other-audit", previous_request_ref="first")
        self.assertEqual(audit["result"]["evidence_audit"]["status"], "unavailable")

    def test_empty_search_qa_has_no_model_calls(self):
        with patch.object(self.generator.client,"chat") as model:
            job=self.wait(self.manager.qa("zzzxqv999xxx",3,[self.seed_id],"empty-search")["id"])
        model.assert_not_called()
        self.assertEqual(job["result"]["workflow_result"]["outcome"],"insufficient_evidence")

    def test_model_update_exposes_no_key_and_clears_cached_drafts(self):
        self.manager.search("budget",3,[self.seed_id])
        with patch.dict("os.environ",{"OLLAMA_API_KEY":"mock-secret-key"}):
            info=self.manager.configure_model("mock-cloud","cloud")
        self.assertNotIn("mock-secret-key",json.dumps(info))
        self.assertEqual(len(self.manager.sessions),0)
        with self.assertRaises(ValueError): self.manager.configure_model(" ")

    def test_bounded_job_queue_rejects_overflow(self):
        for _ in range(4): self.manager._new_job("test")
        with self.assertRaises(ValueError): self.manager._new_job("extra")

    def test_auto_ask_reuses_qa_history_and_search_can_run_without_a_model(self):
        scope = [self.seed_id]
        with patch.object(self.generator.client, "chat", side_effect=self.model) as model:
            first = self.manager.ask("2025년 budget 사업비를 알려줘", 3, scope, "auto-first")
            self.assertEqual(first["route"], "qa")
            self.assertEqual(self.wait(first["job_id"])["status"], "completed")
            model.reset_mock()
            audit = self.manager.ask("1페이지가 최종 인용에 포함됐어?", 3, scope, "auto-audit",
                                     previous_request_ref="auto-first")
            self.assertEqual(audit["route"], "evidence_audit")
            self.assertEqual(self.wait(audit["job_id"])["result"]["evidence_audit"]["previous_request_ref"],
                             "auto-first")
            model.assert_not_called()
        self.manager.draft_node = None
        search = self.manager.ask("검색: budget", 3, scope, "auto-search")
        self.assertEqual(search["route"], "search")
        self.assertEqual(search["result"]["sources"][0]["pages"], [1])
        summary = self.manager.ask("문서 전체 요약", 3, scope, "auto-summary")
        self.assertEqual(summary["route"], "summary")
        self.assertEqual(self.wait(summary["job_id"])["result"]["kind"], "summary")

    def test_http_routes_upload_and_origin_checks(self):
        server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(self.manager))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base+"/api/documents") as response:
                self.assertEqual(json.load(response)["documents"][0]["id"],self.seed_id)
            body=json.dumps(dict(query="budget",document_ids=[self.seed_id])).encode()
            for headers in ({"Origin":"https://example.com"},{"Host":"evil.example"}):
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(base+"/api/search",data=body,headers=headers))
                self.assertEqual(error.exception.code,403)
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(base+"/api/documents/upload?filename=large.pdf",data=b"",headers={"Content-Length":str(MAX_UPLOAD_BYTES+1)}))
            self.assertEqual(error.exception.code,413)
            if self.pdf_data:
                with urlopen(Request(base+"/api/documents/upload?filename=HTTP.pdf",data=self.pdf_data,
                                     headers={"Content-Type":"application/pdf"})) as response:
                    self.assertEqual(response.status,202); job=json.load(response)
                self.assertEqual(self.wait(job["id"])["status"],"completed")
            with urlopen(base+"/") as response:
                self.assertIn("문서와 대화",response.read().decode())
            body = json.dumps(dict(query="검색: budget", document_ids=[self.seed_id], request_ref="auto-http")).encode()
            with urlopen(Request(base+"/api/ask", data=body, headers={"Content-Type": "application/json"})) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response)["route"], "search")
            body = json.dumps(dict(query="문서 전체 요약", document_ids=[self.seed_id], request_ref="auto-summary")).encode()
            with urlopen(Request(base+"/api/ask", data=body, headers={"Content-Type": "application/json"})) as response:
                self.assertEqual(response.status, 202)
                response_job = json.load(response)
                self.assertEqual(response_job["route"], "summary")
            self.assertEqual(self.wait(response_job["job_id"])["result"]["kind"], "summary")
        finally:
            server.shutdown();server.server_close();thread.join()


if __name__ == "__main__":
    unittest.main()
