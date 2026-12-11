"""NW VLM 출력 → RAG 데이터셋 → 검색·문맥·N-08까지 모델·Docling 없이 연결을 검사한다."""
import io
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rag.contracts import ContextExpansionConfig, DocumentRef, RetrievalRequest
from rag.ingest.vlm_dataset import DATASET_REPORT, VLMDatasetError, build_vlm_dataset
from rag.nodes.get_source_context import build_chunk_lookup, get_source_context, load_block_lookup, reconstruct_chunk_text
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.retrieval.bm25 import BM25Retriever, load_chunks

SHA = "a" * 64
DOC = "doc_" + SHA[:16]
TABLE = {"kind": "table", "items": [{"type": "table", "header_rows": [["구분", "금액(백만원)"]], "rows": [
    ["’24년 경상운영비(A)", "4,532"], ["합 계(B)", "+34"], ["’25년 경상운영비(A+B)", "4,566"]]}],
    "relationships": [], "issues": []}


def pipeline_result(root, *, vlm_status="schema_valid_content_unverified", audit="no_disagreement_flagged",
                    sha=SHA, doc_id=DOC):
    """run_pipeline.py가 저장하는 document_result.json의 최소 형태."""
    native = {"blocks": [
        {"bbox": [60, 80, 540, 110], "text": "경상운영비\n❍’24년 4,532백만원 ➡ ’25년 4,566백만원(+34백만원, +0.8% 증)"},
        {"bbox": [60, 120, 540, 140], "text": "신규인력(5명) 증원에 따른 복리후생비 및 공공요금 등 증액"},
    ]}
    vlm = {"status": vlm_status, "quality_audit": {"status": audit, "flags": []}}
    if vlm_status == "schema_valid_content_unverified":
        vlm["extraction"] = TABLE
    page = {"pdf_page": 1, "page_size": [595, 842], "status": "selected", "native": native,
            "docling": {"texts": [], "tables": []},
            "selection": {"regions": [{"region_id": "region_1", "kind": "table", "decision": "vlm_candidate",
                                       "target_bbox": [60, 200, 540, 400], "input_bbox": [50, 190, 550, 410],
                                       "source_refs": [], "vlm": vlm}]}}
    blank = {"pdf_page": 2, "page_size": [595, 842], "status": "selected", "native": {"blocks": []},
             "docling": {"texts": [], "tables": []}, "selection": {"regions": []}}
    result = {"document": {"doc_id": doc_id, "sha256": sha, "file_name": "plan.pdf", "page_count": 2},
              "pages": [page, blank]}
    folder = Path(root) / "vlm_run"
    folder.mkdir()
    (folder / "document_result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return folder


class VLMDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def build(self, **kwargs):
        return build_vlm_dataset(pipeline_result(self.root, **kwargs), self.root / "dataset")

    def test_vlm_table_becomes_searchable_readable_chunk(self):
        summary = self.build()
        self.assertEqual((summary["doc_id"], summary["version"], summary["page_count"]), (DOC, SHA, 2))
        self.assertEqual(summary["no_native_text_pages"], [2])
        self.assertEqual(summary["model_calls"], 0)
        dataset = self.root / "dataset"
        self.assertEqual(json.loads((dataset / DATASET_REPORT).read_text(encoding="utf-8")), summary)
        chunks = load_chunks(dataset / summary["chunks"])
        blocks = load_block_lookup(dataset / summary["blocks"])
        # Search can use a projection, while source spans must restore the exact retained extraction.
        self.assertTrue(any("’25년 경상운영비(A+B): 4,566" in chunk["search_text"] for chunk in chunks))
        for chunk in chunks:
            self.assertEqual(chunk["text"], reconstruct_chunk_text(chunk, blocks))

        scope = [DocumentRef(DOC, SHA)]
        request = RetrievalRequest("r", "2025년 경상운영비 A+B 금액", scope, "bm25-baseline-v1")
        retrieval = retrieve_evidence(request, BM25Retriever(chunks), top_k=3)
        context = get_source_context(retrieval.data, build_chunk_lookup(chunks), blocks, document_scope=scope,
                                     config=ContextExpansionConfig(0, 0, 12000), context_profile_ref="p")
        self.assertEqual(context.status, "success")
        self.assertTrue(any("4,566" in item.context_text for item in context.data.evidence_items))
        pages = {ref["source_locator"]["pdf_page"] for item in context.data.evidence_items for ref in item.source_refs}
        self.assertEqual(pages, {1})

    def test_unverified_supplement_keeps_review_flag_until_evidence(self):
        summary = self.build()
        self.assertGreater(summary["review_chunks"], 0)
        chunks = load_chunks(self.root / "dataset" / summary["chunks"])
        flagged = [chunk for chunk in chunks if chunk.get("review_required")]
        self.assertTrue(flagged)
        blocks = load_block_lookup(self.root / "dataset" / summary["blocks"])
        scope = [DocumentRef(DOC, SHA)]
        retrieval = retrieve_evidence(RetrievalRequest("r", "경상운영비 A+B", scope, "bm25-baseline-v1"),
                                      BM25Retriever(chunks), top_k=10)
        context = get_source_context(retrieval.data, build_chunk_lookup(chunks), blocks, document_scope=scope,
                                     config=ContextExpansionConfig(0, 0, 12000), context_profile_ref="p")
        by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        for item in context.data.evidence_items:
            self.assertEqual(item.review_required, bool(by_id[item.chunk_id].get("review_required")))
        self.assertTrue(any(item.review_required for item in context.data.evidence_items))

        from rag.contracts import DraftClaim, ReviewDraft, Verdict
        from rag.llm.ollama_client import OllamaClient
        from rag.nodes.verify_grounding import VerifyGroundingNode
        item = next(item for item in context.data.evidence_items if item.review_required)
        client = OllamaClient("unused", "http://127.0.0.1:11434")
        draft = ReviewDraft("r", [DraftClaim("claim", "2025년 경상운영비는 4,566백만원이다.",
                                             [item.chunk_id])], [])
        # 이슈 #56: 승인 대기로 보류하지 않고 원문 대조를 그대로 한다. 근거의 review_required 표시는 남아
        # 화면이 원본 영역 이미지와 '이미지 판독' 배지를 붙인다.
        reply = json.dumps({"claim_id": "claim", "verdict": "supported", "reason": "원문과 일치"}, ensure_ascii=False)
        with patch.object(client, "chat", return_value=reply) as chat:
            verified = VerifyGroundingNode(client).run("r", draft, context.data)
        chat.assert_called_once()
        self.assertEqual(verified.data.checks[0].verdict, Verdict.SUPPORTED)
        self.assertTrue(item.review_required)

    def test_failed_supplement_falls_back_to_native_text_with_review(self):
        summary = self.build(vlm_status="failed")
        chunks = load_chunks(self.root / "dataset" / summary["chunks"])
        self.assertTrue(any("4,566백만원" in chunk["text"] for chunk in chunks))

    def test_missing_or_reused_output_is_rejected(self):
        with self.assertRaises(VLMDatasetError):
            build_vlm_dataset(self.root / "missing", self.root / "out")
        source = pipeline_result(self.root)
        occupied = self.root / "occupied"
        occupied.mkdir()
        (occupied / "keep.txt").write_text("x")
        with self.assertRaises(VLMDatasetError):
            build_vlm_dataset(source, occupied)
        self.assertEqual((occupied / "keep.txt").read_text(), "x")


    def test_workspace_approval_is_bound_to_source_revision_and_does_not_expand(self):
        from rag.web.workspace import Workspace

        pdf = self.root / "plan.pdf"
        pdf.write_bytes(b"%PDF-1.4 approved region fixture")
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        built = self.build(sha=digest, doc_id="doc_" + digest[:16])
        dataset = self.root / "dataset"
        chunks = load_chunks(dataset / built["chunks"])
        blocks = load_block_lookup(dataset / built["blocks"])
        demo = SimpleNamespace(pdf=pdf, chunks=chunks, lookup=build_chunk_lookup(chunks),
            blocks=blocks, doc_id=built["doc_id"], version=digest,
            info=lambda: dict(pdf_name="plan.pdf", title="", page_count=2,
                              chunk_count=len(chunks), block_count=len(blocks)))
        library = self.root / "library"
        workspace = Workspace(library, None, seed=demo)
        self.addCleanup(workspace.close)
        key = workspace.seed_key
        pending = workspace.review_queue(key, page=1)
        self.assertGreater(pending["total"], 0)
        item = pending["entries"][0]
        with self.assertRaises(ValueError):
            workspace.decide_review(key, item["chunk_id"], "wrong", True)
        workspace.decide_review(key, item["chunk_id"], item["fingerprint"], True, table_scope="지출")
        self.assertEqual(workspace.review_queue(key, status="approved")["total"], 1)
        snapshot = {}
        _, primary, lookup, block_lookup, scope = workspace._inputs([key], "primary", approval_snapshot=snapshot)
        self.assertEqual(set(snapshot), {item["chunk_id"]})
        # 이슈 #56: 원문 텍스트가 없는 쪽의 OCR·VLM 청크는 승인 없이도 답변 인덱스에 들어간다.
        self.assertIn(item["chunk_id"], [chunk["chunk_id"] for chunk in primary.chunks])
        self.assertEqual(sorted(chunk["chunk_id"] for chunk in primary.chunks),
                         sorted(chunk["chunk_id"] for chunk in chunks if not chunk.get("search_only")))
        from rag.contracts import RetrievalCandidate, RetrievalCandidates
        retrieved = RetrievalCandidates("r", [
            RetrievalCandidate(item["chunk_id"], demo.doc_id, digest, 1, {})
        ], {}, "test")
        context = get_source_context(retrieved, lookup, block_lookup, document_scope=scope,
                    config=ContextExpansionConfig(400, 400, 12000), human_approvals=snapshot).data.evidence_items[0]
        self.assertFalse(context.review_required)
        self.assertEqual(context.human_review["table_scope"], "지출")
        self.assertEqual(context.context_text, item["text"])
        self.assertEqual(context.expanded_source_refs, [])

        reopened = Workspace(library, None, seed=demo)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.review_queue(key, status="approved")["total"], 1)
        original = pdf.read_bytes()
        pdf.write_bytes(b"replaced document")
        self.assertEqual(reopened.review_queue(key, status="approved")["total"], 0)
        pdf.write_bytes(original)
        chunk = demo.lookup[item["chunk_id"]]
        chunk["search_text"] += " revised extraction"
        self.assertEqual(reopened.review_queue(key, status="approved")["total"], 0)
        chunk["search_text"] = chunk["search_text"].removesuffix(" revised extraction")
        reopened.decide_review(key, item["chunk_id"], item["fingerprint"], False)
        self.assertEqual(reopened.review_queue(key, status="approved")["total"], 0)


    def test_comparison_uses_anchored_values_without_approval_and_keeps_reviewed_scope(self):
        import time

        import pymupdf
        from rag.web.workspace import Workspace
        from scripts.run_rag_demo import Demo

        pdf = self.root / "image-table.pdf"
        with pymupdf.open() as original, pymupdf.open() as image_only:
            page = original.new_page(width=595, height=842)
            for x, y, value in [(230, 222, "예산(백만원)"), (70, 245, "구분"),
                                (190, 245, "2024년"), (310, 245, "2025년"),
                                (70, 269, "경상운영비"), (190, 269, "4,532"), (310, 269, "4,566")]:
                page.insert_text((x, y), value, fontname="korea", fontsize=14)
            image_only.new_page(width=595, height=842).insert_image(page.rect, pixmap=page.get_pixmap())
            image_only.new_page(width=595, height=842)
            image_only.save(pdf)
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        doc_id = "doc_" + digest[:16]
        folder = pipeline_result(self.root, sha=digest, doc_id=doc_id)
        result_path = folder / "document_result.json"
        result = json.loads(result_path.read_text())
        page = result["pages"][0]
        page["native"]["blocks"] = []
        table = page["selection"]["regions"][0]["vlm"]["extraction"]["items"][0]
        table.update(header_rows=[], rows=[], cells=[
            dict(rows=[0, 2], columns=[0, 1], text="구분", header=True),
            dict(rows=[0, 1], columns=[1, 3], text="예산(백만원)", header=True),
            dict(rows=[1, 2], columns=[1, 2], text="2024년", header=True),
            dict(rows=[1, 2], columns=[2, 3], text="2025년", header=True),
            dict(rows=[2, 3], columns=[0, 1], text="경상운영비"),
            dict(rows=[2, 3], columns=[1, 2], text="4,532"),
            dict(rows=[2, 3], columns=[2, 3], text="4,566"),
        ])
        result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        dataset = self.root / "dataset"
        built = build_vlm_dataset(folder, dataset)
        chunks = load_chunks(dataset / built["chunks"])
        self.assertTrue(chunks and all(chunk["review_required"] for chunk in chunks))
        with pymupdf.open(pdf) as document:
            self.assertEqual(document[0].get_text(), "")
        demo = Demo(dataset / built["chunks"], dataset / built["blocks"], pdf)
        from test_comparative_analysis import Client
        client = Client()
        draft = SimpleNamespace(provider="local", client=client)
        workspace = Workspace(self.root / "library", Demo, seed=demo, draft_node=draft)
        self.addCleanup(workspace.close)
        key = workspace.seed_key

        def compare(request_ref):
            question = "지출계획 기준으로 2024년 대비 2025년 경상운영비 증가액과 증가율을 알려줘."
            job = workspace.compare(question, 3, [key], request_ref)
            deadline = time.monotonic() + 5
            while job["status"] in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(0.01)
                job = workspace.job(job["id"])
            self.assertEqual(job["status"], "completed", job.get("error"))
            return job["result"]

        unreviewed = compare("vlm-table-unreviewed")["comparison_result"]
        self.assertEqual(unreviewed["calculations"], [])
        self.assertEqual([value["raw_value_text"] for value in unreviewed["verified_values"]], ["4,532", "4,566"])
        self.assertIn("CONSTRAINT_UNCONFIRMED", {issue["code"] for issue in unreviewed["issues"]})
        queue = workspace.review_queue(key)["entries"]
        self.assertTrue(queue)
        for item in queue:
            value = next(line for line in item["focus_lines"] if line["text"] in {"4,532", "4,566"})
            line = value["id"]
            x = 190 if value["text"] == "4,532" else 310
            bounds = [(x-3)/595, 253/842, (x+42)/595, 272/842]
            with self.assertRaisesRegex(ValueError, "추출 영역"):
                workspace.decide_review(key, item["chunk_id"], item["fingerprint"], True,
                   focus_regions=[dict(line=line, bbox=[0.01, 0.01, 0.10, 0.10])])
            workspace.decide_review(key, item["chunk_id"], item["fingerprint"], True, table_scope="지출",
                focus_regions=[dict(line=line, bbox=bounds)])
        confirmed = compare("vlm-table-approved")
        values = confirmed["comparison_result"]
        self.assertEqual(values["outcome"], "comparison_confirmed", (values["issues"], [c["text"] for c in chunks], client.calls))
        self.assertEqual([value["raw_value_text"] for value in values["verified_values"]], ["4,532", "4,566"])
        self.assertEqual([value["display_value"] for value in values["calculations"]], ["34", "0.75"])
        self.assertEqual({tuple(source["pages"]) for source in confirmed["sources"]}, {(1,)})
        self.assertTrue(all(source["human_review"] for source in confirmed["sources"]))
        for value, source in zip(values["verified_values"], confirmed["sources"]):
            row, = source["human_review"]["focus_regions"]
            anchor = value["anchors"]["value"]
            self.assertEqual(row["block_id"], anchor["block_id"])
            self.assertLessEqual(row["start_char"], anchor["source_start"])
            self.assertGreaterEqual(row["end_char"], anchor["source_end"])
            box = row["source_locator"]["bbox"]
            self.assertAlmostEqual(box[2] - box[0], 45)
            self.assertAlmostEqual(box[3] - box[1], 19)
        for item in queue:
            workspace.decide_review(key, item["chunk_id"], item["fingerprint"], False)
        revoked = compare("vlm-table-revoked")["comparison_result"]
        self.assertEqual(revoked["calculations"], [])
        self.assertEqual(revoked["verified_values"], unreviewed["verified_values"])


class ProjectedTableComparisonTests(unittest.TestCase):
    """prepare_search가 펼친 표 문장을 N-08이 같은 기준으로 읽는다."""

    def check(self, text):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import test_comparative_analysis as comparison
        finally:
            sys.path.pop(0)
        return comparison.check(text, text)[1]

    def test_year_column_rows_are_read_with_header_unit_and_nature(self):
        text = ("예산(백만원) / ’24년\n경상운영비: 4,532\n합 계: 4,532\n"
                "예산(백만원) / ’25년\n경상운영비: 4,566\n합 계: 4,566\n예산(백만원) / 증감\n경상운영비: 34")
        result = self.check(text)
        values = [(x.raw_value_text, x.raw_unit, x.value_nature) for x in result.data.target_extractions]
        self.assertEqual(values, [("4,532", "백만원", "예산"), ("4,566", "백만원", "예산")])
        # 집계 범위가 적혀 있지 않으므로 계산은 보류한다.
        self.assertEqual([r.code for r in result.data.insufficiency_reasons], ["AGGREGATION_SCOPE_UNKNOWN"])

    def test_approved_projection_can_bind_scope_but_needs_year_units_and_rows(self):
        import test_comparative_analysis as comparison
        from rag.nodes.check_comparability import CheckComparabilityNode

        definition = comparison.spec("지출 계획 기준으로 " + comparison.QUESTION).data.spec
        target_a, target_b = definition.targets
        first = comparison.evidence(target_a, "예산(백만원) / 2024년\n경상운영비: 4,532")
        second = comparison.evidence(target_b, "예산(백만원) / 2025년\n경상운영비: 4,566")
        node = CheckComparabilityNode(comparison.Client())
        held = node.run("test", definition, [first, second])
        self.assertIsNone(held.data.conversion_plan)
        for bundle in (first, second):
            bundle.evidence_bundle.evidence_items[0].human_review = {"table_scope": "지출"}
        confirmed = node.run("test", definition, [first, second])
        self.assertEqual(confirmed.data.conversion_plan.target_unit, "백만원")
        self.assertEqual([v.raw_value_text for v in confirmed.data.target_extractions], ["4,532", "4,566"])

    def test_same_label_in_different_tables_is_held_as_conflict(self):
        result = self.check("수입(백만원) / 2024년\n경상운영비: 2,607\n지출(백만원) / 2024년\n경상운영비: 4,532\n"
                            "수입(백만원) / 2025년\n경상운영비: 2,638\n지출(백만원) / 2025년\n경상운영비: 4,566")
        self.assertIn("CONFLICTING_VALUES", [r.code for r in result.data.insufficiency_reasons])
        self.assertEqual(result.data.conversion_plan, None)

    def test_header_without_unit_is_not_used(self):
        # 114쪽처럼 좌우 표가 붙은 열 머리에는 단위가 없고 행·열이 어긋날 수 있다.
        result = self.check("수 입 / 2024년 (A)\n(2) 경상운영비: 2,607\n수 입 / 2025년 (B)\n(2) 경상운영비: 2,638")
        self.assertTrue(all(x.extraction_status == "unresolved" for x in result.data.target_extractions))

    def test_change_column_and_annotated_values_are_not_values(self):
        result = self.check("예산(백만원) / 증감\n경상운영비: 34\n예산(백만원) / ’25년\n경상운영비: 4,566 증액")
        self.assertTrue(all(x.extraction_status == "unresolved" for x in result.data.target_extractions))


class AnswerIndexTests(unittest.TestCase):
    def test_cli_answer_index_keeps_native_chunks_only_when_present(self):
        from rag.retrieval.bm25 import answer_chunks
        native, review = {"chunk_id": "n"}, {"chunk_id": "r", "review_required": True}
        self.assertEqual(answer_chunks([native, review]), [native])
        self.assertEqual(answer_chunks([review]), [review])
        # 이슈 #56: 원문 텍스트가 없는 쪽(스캔 쪽)의 OCR 청크는 원문 청크가 다른 쪽에 있어도 남는다.
        page1 = {"chunk_id": "n1", "pdf_pages": [1]}
        dup = {"chunk_id": "v1", "pdf_pages": [1], "review_required": True}
        scan = {"chunk_id": "s2", "pdf_pages": [2], "review_required": True}
        self.assertEqual(answer_chunks([page1, dup, scan]), [page1, scan])
        for module in ("rag.workflows.document_qa", "rag.workflows.criteria_review", "rag.workflows.comparative_analysis"):
            source = Path(__file__).resolve().parents[1].joinpath(*module.split(".")).with_suffix(".py").read_text(encoding="utf-8")
            self.assertIn("BM25Retriever(answer_chunks(chunks))", source, module)


class VLMPipelineIntegrationTests(unittest.TestCase):
    def test_local_vlm_endpoint_sends_no_key_and_stays_on_this_machine(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlm/reportanchor_pipeline"))
        try:
            import run_pipeline
        finally:
            sys.path.pop(0)
        answer = {"message": {"content": json.dumps({"kind": "table", "items": [{"text": "4,566"}],
                                                     "relationships": [], "issues": []})}}
        seen = []

        def fake_urlopen(request, timeout):
            seen.append(request)
            return io.BytesIO(json.dumps(answer).encode())

        with tempfile.TemporaryDirectory() as temp, patch.object(run_pipeline.urllib.request, "urlopen", fake_urlopen):
            parsed = run_pipeline.call_cloud(b"png", "prompt", "", "qwen3-vl:4b", 5, Path(temp) / "raw.json",
                                             base_url="http://localhost:11434", num_ctx=32768, think=False)
        self.assertEqual(parsed["items"][0]["text"], "4,566")
        self.assertEqual(seen[0].full_url, "http://localhost:11434/api/chat")
        self.assertNotIn("Authorization", seen[0].headers)
        sent = json.loads(seen[0].data)
        self.assertEqual((sent["options"]["num_ctx"], sent["think"]), (32768, False))
        self.assertTrue(run_pipeline.is_local_endpoint("http://127.0.0.1:11434"))
        self.assertFalse(run_pipeline.is_local_endpoint("https://ollama.com"))

    def test_upload_ingestion_runs_pipeline_then_returns_dataset_contract(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import ingest_uploaded_pdf
        finally:
            sys.path.pop(0)
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            output = Path(command[command.index("--output") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(Path(command[command.index("--pdf") + 1]).read_bytes()).hexdigest()
            folder = pipeline_result(output.parent, sha=digest, doc_id="doc_" + digest[:16])
            folder.rename(output)
            return subprocess.CompletedProcess(command, 0, "", "")

        import pymupdf
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(ingest_uploaded_pdf.subprocess, "run", fake_run):
            out = Path(temp) / "upload"
            out.mkdir()
            pdf = Path(temp) / "document.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((60, 70), "Primary source at the first page.")
                document.new_page()
                document.save(pdf)
            digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
            data = ingest_uploaded_pdf.ingest_vlm(pdf, out,
                                                  ["--run-vlm", "--vlm-base-url", "http://localhost:11434"], 60)
            self.assertTrue((out / data["chunks"]).is_file() and (out / data["blocks"]).is_file())
            chunks = load_chunks(out / data["chunks"])
            self.assertTrue(any("Primary source" in chunk["text"] and not chunk.get("review_required") for chunk in chunks))
            self.assertTrue(any("4,566" in chunk["text"] and chunk.get("review_required") for chunk in chunks))
            blocks = load_block_lookup(out / data["blocks"])
            scope = [DocumentRef(data["doc_id"], data["version"])]
            request = RetrievalRequest("r", "Primary source", scope, "bm25-baseline-v1")
            hits = retrieve_evidence(request, BM25Retriever(chunks), top_k=3)
            context = get_source_context(hits.data, build_chunk_lookup(chunks), blocks, document_scope=scope,
                                         config=ContextExpansionConfig(200, 200, 12000))
            native = next(item for item in context.data.evidence_items if "Primary source" in item.context_text)
            self.assertFalse(native.review_required)
            self.assertNotIn("4,566", native.context_text)
            from rag.web.workspace import Workspace
            manager = Workspace(Path(temp) / "library", None)
            self.addCleanup(manager.close)
            demo = SimpleNamespace(chunks=chunks, lookup=build_chunk_lookup(chunks), blocks=blocks,
                                   doc_id=data["doc_id"], version=data["version"])
            with patch.object(manager, "demo", return_value=demo):
                _, primary, *_ = manager._inputs(["upload"], "primary")
                self.assertTrue(all(not c.get("review_required") for c in primary.chunks))
                _, review, *_ = manager._inputs(["upload"], "review")
                self.assertTrue(review.chunks and all(c.get("review_required") for c in review.chunks))
        self.assertEqual(calls[0][-3:], ["--run-vlm", "--vlm-base-url", "http://localhost:11434"])
        self.assertEqual((data["doc_id"], data["version"], data["extractor"]),
                         ("doc_" + digest[:16], digest, "nw-vlm-pipeline"))
        self.assertEqual(data["no_native_text_pages"], [2])

    def test_workspace_passes_vlm_options_to_upload_ingestion(self):
        from rag.web.workspace import Workspace
        with tempfile.TemporaryDirectory() as temp:
            workspace = Workspace(Path(temp), None, pdf_python=sys.executable, extractor="vlm",
                                  vlm_args=["--run-ocr", "--max-ocr-calls", "2"], ingest_timeout=900)
            captured = {}

            def fake_run(command, **kwargs):
                captured.update(command=command, timeout=kwargs["timeout"])
                return subprocess.CompletedProcess(command, 2, json.dumps({"status": "error", "error": "stop"}), "")

            with patch("rag.web.workspace.subprocess.run", fake_run):
                key = workspace._new_job("upload")
                workspace._upload_worker(key, "plan.pdf", b"%PDF-1.4", "f" * 64)
            workspace.close()
        command = captured["command"]
        self.assertEqual(command[command.index("--extractor") + 1], "vlm")
        self.assertEqual([c for c in command if c.startswith("--vlm-arg=")],
                         ["--vlm-arg=--run-ocr", "--vlm-arg=--max-ocr-calls", "--vlm-arg=2"])
        self.assertEqual(captured["timeout"], 960)
        with self.assertRaises(ValueError):
            Workspace(Path(tempfile.mkdtemp()), None, extractor="docling")


if __name__ == "__main__":
    unittest.main()
