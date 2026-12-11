"""Step 3 어댑터 통합: 실제 `rag.web.workspace.Workspace` + 모의 Ollama(ManagedChatClient 경유).

① 업로드→목록·페이지·하이라이트 ② 검색 ③ T-01 각주·P0-② 카나리아·H-02 ④ T-02 checklist
⑤ T-03 클라우드 허용·이전 시점 기본값 "차액?"·후보 칩 ⑥ general_chat 1회 호출 ⑦ 실행 중 POST /api/model 409
"""

from __future__ import annotations

import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient
from ollama_fake import API_KEY, BASE, SUPPORTED_CLAIM, FakeOllama, make_pdf, run_query, wait_job

from reportanchor.app import create_app
from reportanchor.config import Settings


class BlockingFake(FakeOllama):
    """`gate`가 설정되면 N-04 호출을 그 이벤트가 풀릴 때까지 붙잡는다(실행 중 잡 재현)."""

    gate: threading.Event | None = None
    entered = threading.Event()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.gate is not None and '"evidence"' in json.loads(request.content)["messages"][-1]["content"]:
            self.entered.set()
            self.gate.wait(30)
        return super().__call__(request)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("adapter")
    fake = BlockingFake()
    settings = Settings(data_dir=tmp / "data", frontend_dist=tmp / "no-dist", api_key=API_KEY, allow_cloud=True, autodetect_model=False)
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake))
    with TestClient(app, base_url=BASE) as client:
        job = wait_job(client, client.post("/api/documents/upload",
                                           files={"file": ("budget.pdf", make_pdf(), "application/pdf")}).json()["job_id"])
        assert job["status"] == "completed", job
        assert client.post("/api/model", json={"provider": "cloud", "model": "mock-cloud"}).status_code == 200
        yield {"client": client, "fake": fake, "settings": settings, "doc": job["result"], "app": app}


@pytest.fixture(autouse=True)
def _reset(env):
    env["fake"].reset()
    yield


def ask(env, question, route="T-01", **body):
    env["fake"].n10 = {"route": route, "summary_scope": "none", "chat_reply": None, "reason": "테스트"}
    before = len(env["fake"].calls)
    review = run_query(env["client"], question=question, document_ids=[env["doc"]["document_id"]], **body)
    return review, env["fake"].kinds(before)


def h02(env, request_ref):
    for path in (env["settings"].artifact_dir / "h02").glob("*.json"):
        text = path.read_text(encoding="utf-8")
        if json.loads(text)["request_ref"] == request_ref:
            return text
    raise AssertionError(request_ref)


def test_layout_endpoint_reserves_the_real_pdf_page_dimensions(env):
    client, document = env["client"], env["doc"]
    response = client.get(f"/api/documents/{document['document_id']}/page-layouts")
    assert response.status_code == 200
    assert response.json() == [{"width": 595.0, "height": 842.0}] * 4


def test_previous_evidence_is_read_without_researching_or_revealing_model_output(env):
    client, document, model = env["client"], env["doc"], env["fake"]
    ids = [document["document_id"]]
    model.claims = [(SUPPORTED_CLAIM, True), ("숨길 모델 초안", True)]
    model.verdicts["숨길 모델 초안"] = ("contradicted", "숨길 모의 근거 사유")
    accepted = client.post("/api/queries", json={"question": "2024년 경상운영비는 얼마야?", "document_ids": ids})
    first_id = accepted.json()["job_id"]
    review = wait_job(client, first_id)["result"]
    audit = review["evidence_audit"]
    assert audit["candidates"][0]["rank"] == 1
    assert audit["citations"] == review["answer"]["citations"]
    assert "숨길" not in json.dumps(audit, ensure_ascii=False)
    before = len(model.calls)
    looked_up = run_query(client, question="2쪽은 왜 근거에 없었어?", document_ids=ids, previous_job_id=first_id)
    assert looked_up["route"] == "evidence_audit" and looked_up["audit_of"] == review["request_ref"]
    assert looked_up["evidence_audit"] == audit
    assert "최종 인용에는 포함되지 않았어요" in looked_up["summary_text"]
    assert len(model.calls) == before
    outside = run_query(client, question="직전 검색 후보를 보여줘", document_ids=[], previous_job_id=first_id)
    assert outside["thread_status"] == "clarification" and outside["evidence_audit"] is None
    assert len(model.calls) == before


def test_t04_reuses_independent_claim_verification_and_returns_three_verdicts(env):
    model = env["fake"]
    statements = [SUPPORTED_CLAIM, "2025년 경상운영비는 5,000백만원이다.", "2025년 경상운영비는 위원회가 승인했다."]
    model.verdicts.update({statements[1]: ("contradicted", "모의 모델 내부 사유"),
                           statements[2]: ("insufficient", "모의 모델 내부 사유")})
    review, calls = ask(env, "검증: " + "\n".join(statements))
    assert review["route"] == "T-04" and review["thread_status"] == "partial"
    block, = review["answer"]["blocks"]
    assert block["type"] == "claim_verdicts"
    assert [item["statement"] for item in block["items"]] == statements
    assert [item["verdict"] for item in block["items"]] == ["supported", "contradicted", "insufficient"]
    assert block["items"][0]["cite"] and block["items"][1]["cite"] and not block["items"][2]["cite"]
    assert "모의 모델 내부 사유" not in json.dumps(review, ensure_ascii=False)
    assert calls and set(calls) == {"N-03"}
    assert {row["group"] for row in review["evidence_audit"]["candidates"]} == {"주장 1", "주장 2", "주장 3"}


def test_t04_verbatim_verdict_evidence_resolves_exact_offsets_only():
    from rag.contracts import ContextSpan, EvidenceItem
    from rag.workflows.claim_verification import _verbatim_sources

    passage = "시설비가 149백만원 감소했습니다."
    blocks = {"a": {"text": f"서두. {passage} 다음 문장."}, "b": {"text": "시설비 합계"}}
    locator = {"pdf_page": 4}
    items = [
        EvidenceItem("chunk-a", "doc", "version", 1, passage, [], False,
                     [ContextSpan("a", 0, len(passage), 4, locator)]),
        EvidenceItem("chunk-b", "doc", "version", 2, blocks["b"]["text"], [], False,
                     [ContextSpan("b", 0, len(blocks["b"]["text"]), 0, {"pdf_page": 6})]),
    ]
    sources = _verbatim_sources(f'원문은 "{passage}"라고 명시합니다.', items, blocks)
    assert [source.chunk_id for source in sources] == ["chunk-a"]
    assert sources[0].source_refs == [{"block_id": "a", "start_offset": 4, "end_offset": 4 + len(passage),
                                       "source_locator": locator, "verified_anchor": True}]
    assert _verbatim_sources('원문은 "시설비가 149백만원 증가했습니다."라고 명시합니다.', items, blocks) == []


def test_t04_same_chunk_keeps_each_claims_matched_excerpt():
    from reportanchor.public_view import project_t04

    parts = {"claim_a": "시설비가 149백만원 감소했습니다.", "claim_b": "차입금 이자는 66백만원입니다."}
    findings = []
    sources = []
    for claim_id, text in parts.items():
        ref = {"block_id": "b1", "source_locator": {"pdf_page": 4}, "verified_anchor": True}
        findings.append({"claim_id": claim_id, "statement": text, "verdict": "supported",
                         "sources": [{"chunk_id": "chunk", "source_refs": [ref]}]})
        sources.append({"claim_id": claim_id, "chunk_id": "chunk", "document_key": "doc",
                        "pages": [4], "text": text, "source_spans": [{**ref, "text": text}]})

    result = project_t04({"claim_result": {"findings": findings}, "sources": sources},
                         {"doc": {"title": "sample.pdf", "document_version": "v1"}})
    assert result["status"] == "complete"
    assert [citation.quote for citation in result["answer"].citations] == list(parts.values())
    assert [item.cite for item in result["answer"].blocks[0].items] == [[1], [2]]


def test_t04_schedule_verifies_only_the_exact_native_task_and_month():
    from rag.contracts import ContextSpan, EvidenceItem, Verdict
    from rag.workflows.claim_verification import _verify_schedule_month

    locator = {"pdf_page": 4}
    common = {"doc_id": "d", "version_sha256": "v", "pdf_page": 4, "source_locator": locator}
    row = "지역센터 개관\n6월\n"
    blocks = {"header": {**common, "text": "과제명\n일정"}, "b": {**common, "text": row}}
    item = EvidenceItem("c", "d", "v", 1, row, [], False,
                        [ContextSpan("b", 0, len(row), 0, locator, len(row))])
    assert _verify_schedule_month("지역센터 개관 일정은 4월이다.", [item], blocks)[0] == Verdict.CONTRADICTED
    verdict, _, sources = _verify_schedule_month("지역센터 개관은 6월에 계획됐다.", [item], blocks)
    assert verdict == Verdict.SUPPORTED
    assert [ref["block_id"] for ref in sources[0].source_refs] == ["b"]
    assert _verify_schedule_month("다른 센터 개관 일정은 4월이다.", [item], blocks) is None
    assert _verify_schedule_month("지역센터 개관 일정은 4월이다.", [item], {"b": blocks["b"]}) is None


# ① 업로드 → 목록 / 페이지 렌더 / 하이라이트
def test_upload_lists_workspace_document_and_renders_highlighted_page(env):
    client, doc = env["client"], env["doc"]
    listed = client.get("/api/documents").json()["documents"]
    assert listed == [doc] and doc["document_id"].startswith("d_") and doc["page_count"] == 4
    assert set(doc) == {"document_id", "document_version", "title", "active", "page_count", "chunk_count",
                        "block_count", "created_at", "extractor", "ocr_pages", "ocr_unavailable_pages", "extraction_notice"}
    library = env["app"].state.ra.rag.workspace
    assert library.records[doc["document_id"]]["version"] == doc["document_version"]  # Workspace가 정본
    review = run_query(client, question="2025년 경상운영비", document_ids=[doc["document_id"]], mode="search")
    chunk_id = next(s["chunk_id"] for s in review["sources"] if s["pages"] == [2])
    plain = client.get(f"/api/documents/{doc['document_id']}/pages/2?scale=1").content
    lit = client.get(f"/api/documents/{doc['document_id']}/pages/2?chunk_id={chunk_id}&highlight=1&scale=1").content
    assert plain.startswith(b"\x89PNG") and lit.startswith(b"\x89PNG") and plain != lit
    other_page = client.get(f"/api/documents/{doc['document_id']}/pages/1?chunk_id={chunk_id}&highlight=1&scale=1")
    assert other_page.content == client.get(f"/api/documents/{doc['document_id']}/pages/1?scale=1").content


# ② mode="search" — 모델 호출 0회
def test_search_mode_uses_engine_bm25_without_model(env):
    before = len(env["fake"].calls)
    review = run_query(env["client"], question="2024년 경상운영비", document_ids=[env["doc"]["document_id"]],
                       mode="search")
    assert len(env["fake"].calls) == before
    assert review["thread_status"] == "complete" and review["sources"][0]["pages"] == [1]
    answer = review["answer"]
    assert len(answer["citations"]) == len(review["sources"]) >= 2
    assert answer["blocks"][0]["segments"][0]["cite"] == [c["n"] for c in answer["citations"]] == [1, 2]
    assert answer["citations"][0]["page"] == 1 and "4,532" in answer["citations"][0]["quote"]
    assert all(c["document_id"] == env["doc"]["document_id"] and c["highlight_block_ids"] for c in answer["citations"])


# ③ T-01 — [1] 각주 + P0-② 카나리아 공개 0건 + H-02 원본 보관
def test_t01_wiki_citations_and_rejected_drafts_only_in_h02(env):
    fake = env["fake"]
    fake.claims = [(SUPPORTED_CLAIM, True), ("반박카나리아 문장", True), ("근거없는카나리아", False)]
    fake.unanswered = ["미답변카나리아"]
    fake.verdicts = {"반박카나리아 문장": ("contradicted", f"반박사유카나리아 {API_KEY}"),
                     SUPPORTED_CLAIM: ("supported", "확정사유카나리아")}
    review, kinds = ask(env, "2024년 경상운영비는 얼마인가", request_ref="adapter-t01")
    assert kinds[:2] == ["N-10", "N-04"] and "N-03" in kinds
    segment, = review["answer"]["blocks"][0]["segments"]
    assert segment == {"text": SUPPORTED_CLAIM, "cite": [1]}
    citation, = review["answer"]["citations"]
    assert (citation["n"], citation["page"], citation["document_id"]) == (1, 1, env["doc"]["document_id"])
    assert citation["chunk_id"] == review["verified_claims"][0]["evidence_refs"][0]
    assert review["answer"]["notices"][0]["code"] == "claims_excluded"
    public = json.dumps(review, ensure_ascii=False)
    raw = h02(env, "adapter-t01")
    for canary in ("반박카나리아", "근거없는카나리아", "미답변카나리아", "반박사유카나리아", "확정사유카나리아"):
        assert canary not in public and canary in raw
    assert API_KEY not in raw and API_KEY not in public and '"trace"' not in public


# ④ T-02 — checklist met / not_met / undetermined + [n]
def test_t02_checklist_uses_engine_verdicts_and_citations(env):
    review, kinds = ask(env, "2024년 경상운영비는 4,000백만원 이상이고 2025년 경상운영비는 5,000백만원 이상이어야 한다",
                        route="T-02")
    block, = review["answer"]["blocks"]
    assert block["type"] == "checklist" and review["route"] == "T-02"
    assert [(item["verdict"], item["cite"]) for item in block["items"]] == [("met", [1]), ("not_met", [2])]
    assert [c["page"] for c in review["answer"]["citations"]] == [1, 2]
    assert [item["label"] for item in block["items"]] == ["2024년 경상운영비는 4,000백만원 이상",
                                                          "2025년 경상운영비는 5,000백만원 이상이어야 한다"]
    assert review["thread_status"] == "complete"

    env["fake"].criterion_claim = "2025년 판정카나리아 조건을 충족한다."  # 인용 근거에 없는 연도 → 엔진이 미확정 처리
    review, kinds = ask(env, "정책 사업 계획 및 지침이 있어야 한다", route="T-02", request_ref="adapter-t02-und")
    item, = review["answer"]["blocks"][0]["items"]
    assert item["verdict"] == "undetermined" and item["cite"] == [] and item["detail"] == "근거로 판정하지 못했습니다."
    assert "N-06" in kinds and "판정카나리아" not in json.dumps(review, ensure_ascii=False)
    assert "판정카나리아" in h02(env, "adapter-t02-und")


# ⑤ T-03 — 클라우드 모델 허용 + 이전 시점 기본값 "차액?" + comparison 블록·접힌 formula + 후보 칩
def test_t03_cloud_followup_difference_defaults_to_earlier_year(env):
    doc_id = env["doc"]["document_id"]
    first, kinds = ask(env, "2024년과 2025년 경상운영비를 비교해줘", route="T-03",
                       comparison_context={"turn": 1, "records": []})
    assert all(call["url"] == "https://ollama.com/api/chat" for call in env["fake"].calls[-len(kinds):])
    assert first["thread_status"] == "complete" and first["answer"]["blocks"][0]["formula"] is None
    memory = first["comparison_memory"]
    assert memory["document_key"] == doc_id and memory["years"] == [2024, 2025] and memory["operations"] == []

    review, kinds = ask(env, "차액은?", route="T-03", comparison_context={"turn": 2, "records": [memory]})
    assert "N-07" not in kinds  # 이력에서 비교 조건을 이어받아 정의 단계를 건너뛴다
    block, = review["answer"]["blocks"]
    assert block["type"] == "comparison" and review["thread_status"] == "complete"
    assert [segment["cite"] for segment in block["sentence"]] == [[1], [2], []]
    assert "34백만원" in block["sentence"][-1]["text"]
    assert block["formula"]["display"] == "2025년 − 2024년"
    assert block["formula"]["detail"] == "차이 = 4,566 − 4,532 = 34백만원"
    assert "2024년" in block["formula"]["baseline_note"]
    assert review["comparison_memory"]["baseline_source"] == "default_earlier_period"


def test_t03_ambiguous_followup_offers_choice_chips_and_choice_skips_router(env):
    doc = env["doc"]

    def record(ref, turn, metric):
        return {"turn": turn, "request_ref": ref, "document_key": doc["document_id"], "version": doc["document_version"],
                "metric": metric, "years": [2024, 2025], "baseline_year": 2024, "baseline_source": "explicit",
                "constraints": [], "operations": ["difference"], "confirmed": True}

    records = [record("cmp-a", 1, "경상운영비"), record("cmp-b", 2, "인건비")]
    review, kinds = ask(env, "몇 퍼센트 차이야?", route="T-03", comparison_context={"turn": 3, "records": records})
    assert review["thread_status"] == "clarification" and kinds == []
    choices = review["answer"]["choices"]
    assert {c["choice"] for c in choices} == {"cmp-a", "cmp-b"} and all(c["baseline_year"] is None for c in choices)

    review, kinds = ask(env, "몇 퍼센트 차이야?", route="general_chat",
                        comparison_context={"turn": 4, "records": records, "choice": "cmp-a"})
    assert "N-10" not in kinds and review["route"] == "T-03"  # 칩 선택은 다시 분류하지 않는다
    assert "0.75%" in review["answer"]["blocks"][0]["sentence"][-1]["text"]
    assert review["answer"]["blocks"][0]["formula"]["detail"] == "증감률 = (4,566 − 4,532) ÷ 4,532 × 100 ≈ 0.75%"


def test_t03_reuses_original_document_after_another_document_is_selected(env):
    client, primary = env["client"], env["doc"]
    first, _ = ask(env, "2024년 대비 2025년 경상운영비 증감률을 계산해줘", route="T-03",
                   comparison_context={"turn": 1, "records": []})
    memory = first["comparison_memory"]
    assert memory["document_key"] == primary["document_id"] and memory["baseline_source"] == "explicit"
    second = client.post("/api/documents/upload", files={
        "file": ("other.pdf", make_pdf(("2025년 경상운영비 999백만원. 이 문서는 다른 기관의 자료이다.",)), "application/pdf")})
    other = wait_job(client, second.json()["job_id"])["result"]
    try:
        env["fake"].n10 = {"route": "general_chat", "chat_reply": "관련 없는 경로입니다."}
        question = "아까 비교한 건 몇 퍼센트였어?"
        ids = [primary["document_id"], other["document_id"]]
        response = run_query(client, question=question, document_ids=ids, comparison_context={"turn": 2, "records": [memory]})
        assert response["route"] == "T-03" and response["thread_status"] == "complete"
        assert "0.75%" in response["answer"]["blocks"][0]["sentence"][-1]["text"]
        assert {cite["document_id"] for cite in response["answer"]["citations"]} == {primary["document_id"]}
        assert {item["group"] for item in response["evidence_audit"]["candidates"]} == {"비교 대상 1", "비교 대상 2"}
        stale = run_query(client, question=question, document_ids=ids, comparison_context={
            "turn": 3, "records": [{**memory, "version": "old-version"}]})
        assert stale["thread_status"] == "clarification" and not stale["answer"]["citations"]
    finally:
        client.patch(f"/api/documents/{other['document_id']}", json={"active": False})

# ⑥ general_chat — 모델 1회 호출, 엔진 미실행
def test_general_chat_uses_one_model_call(env):
    env["fake"].n10 = {"route": "general_chat", "chat_reply": "반가워요. PDF를 선택하고 질문해 주세요.", "reason": "인사"}
    before = len(env["fake"].calls)
    review = run_query(env["client"], question="안녕하세요", document_ids=[], request_ref="adapter-chat")
    assert env["fake"].kinds(before) == ["N-10"]
    assert review["route"] == "general_chat" and review["status_label"] == "대화"
    assert json.loads(h02(env, "adapter-chat"))["nodes"][0]["node_id"] == "N-10"
    assert all(node["node_id"] in ("N-10", "N-11") for node in json.loads(h02(env, "adapter-chat"))["nodes"])


# ⑦ 실행 중 질의가 있으면 POST /api/model → 409, 끝나면 반영
def test_model_change_is_rejected_while_engine_query_runs(env):
    fake, client = env["fake"], env["client"]
    fake.gate, fake.entered = threading.Event(), threading.Event()
    fake.n10 = {"route": "T-01", "chat_reply": None, "reason": "문서 질문"}
    try:
        job_id = client.post("/api/queries", json={"question": "2024년 경상운영비는 얼마인가",
                                                   "document_ids": [env["doc"]["document_id"]]}).json()["job_id"]
        assert fake.entered.wait(30)  # 엔진 N-04 호출 중
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "running"
        response = client.post("/api/model", json={"provider": "local", "model": "other"})
        assert response.status_code == 409
        assert client.get("/api/health").json()["model"] == "mock-cloud"
    finally:
        fake.gate.set()
        fake.gate = None
    assert wait_job(client, job_id)["status"] == "completed"
    assert client.post("/api/model", json={"provider": "cloud", "model": "mock-cloud-2"}).status_code == 200
    workspace = env["app"].state.ra.rag.workspace
    assert workspace.draft_node.model == "mock-cloud-2" and workspace.draft_node.provider == "cloud"
    assert workspace.generation_info()["model"] == "mock-cloud-2"


# ---------------------------------------------------------------- 금붕어 Step 3 검수 반영 회귀
@pytest.mark.parametrize(("second_verdict", "withheld"), [
    (("contradicted", "x"), True), (("insufficient", "x"), False), (500, False), ("uncited", False)])
def test_duplicate_copy_hides_the_supported_claim_only_when_contradicted(env, second_verdict, withheld):
    """P0-01·P0-02를 이슈 #58-4로 좁혔다. 같은 문장의 사본이 반박되면 확정 사본도 공개하지 않는다(재시도도 같다).
    근거 부족·검증 실패·근거 없음은 반대 근거가 아니므로 확인된 사본을 그대로 보여 준다."""
    fake, dup = env["fake"], "중복탈락카나리아 문장이다."
    ref = f"adapter-dup-{abs(hash(str(second_verdict))) % 10**8}"
    for attempt in range(2):
        fake.reset()
        fake.claims = [(dup, True), (dup, second_verdict != "uncited")]
        fake.verdicts = {"claim_0001": ("supported", "ok")}
        if second_verdict != "uncited":
            fake.verdicts["claim_0002"] = second_verdict
        review, _ = ask(env, "2024년 경상운영비는 얼마인가", request_ref=ref)
        if withheld:
            assert review["verified_claims"] == [], attempt
            assert "중복탈락카나리아" not in json.dumps(review, ensure_ascii=False), attempt
        else:
            assert [claim["claim_text"] for claim in review["verified_claims"]] == [dup], attempt


def test_private_sink_failure_does_not_fail_engine_job(env, monkeypatch):
    """P1-01: 보관 훅 예외는 엔진 잡을 실패시키지 않는다."""
    def broken(*args):
        raise RuntimeError("sink down")

    monkeypatch.setattr(env["app"].state.ra.rag.workspace, "private_sink", broken)
    review, _ = ask(env, "2024년 경상운영비는 얼마인가")
    assert review["thread_status"] == "complete" and review["verified_claims"][0]["claim_text"] == SUPPORTED_CLAIM


def test_t03_without_documents_is_clarification(env):
    """P1-05: 문서 0건 T-03 직접 제출은 예외 대신 문서 선택 안내를 돌려준다."""
    routed = env["app"].state.ra.rag.workspace.submit_task("T-03", "차액은?", 3, [], "direct-t03")
    assert routed["route"] == "clarification" and "자료" in routed["result"]["message"]


def test_forged_choice_does_not_skip_router(env):
    """P1-06: 이력에 없는 후보 선택은 N-10 분류를 건너뛰지 못한다."""
    env["fake"].n10 = {"route": "general_chat", "chat_reply": "안녕하세요.", "reason": "인사"}
    before = len(env["fake"].calls)
    review = run_query(env["client"], question="안녕하세요", document_ids=[env["doc"]["document_id"]],
                       comparison_context={"turn": 2, "records": [], "choice": "forged-ref"})
    assert env["fake"].kinds(before) == ["N-10"] and review["route"] == "general_chat"


def test_only_reusable_comparison_memory_is_returned():
    """P1-07: 다음 턴의 load_history가 거부할 비교 이력은 브라우저에 돌려주지 않는다."""
    from reportanchor.rag_adapter import RagAdapter

    good = {"turn": 1, "request_ref": "q1", "document_key": "d_1", "version": "v", "metric": "경상운영비",
            "years": [2024, 2025], "baseline_year": None, "baseline_source": None, "constraints": [],
            "operations": [], "confirmed": True}
    assert RagAdapter._reusable_memory(good) == good
    assert RagAdapter._reusable_memory({**good, "years": [2024, 2024]}) is None
    assert RagAdapter._reusable_memory(None) is None


def _comparison_result(operations, calculations, raw="4,532"):
    targets = [{"target_id": "t1", "period": {"label": "2024년"}}, {"target_id": "t2", "period": {"label": "2025년"}}]
    values = [{"target_id": "t1", "raw_value_text": raw, "raw_unit": "백만원", "parsed_decimal_str": "4532"},
              {"target_id": "t2", "raw_value_text": "4,566백만원", "raw_unit": "백만원", "parsed_decimal_str": "4566"}]
    sources = [{"target_id": tid, "chunk_id": "c1", "document_key": "d_1", "pages": [page], "text": "표",
                "source_spans": [], "context_source_spans": [{"block_id": f"b{page}"}]}
               for tid, page in (("t1", 1), ("t2", 2))]
    return {"comparison_result": {"spec": {"metric": "경상운영비", "targets": targets, "baseline_target_id": "t1",
                                           "operations": operations, "baseline_source": "explicit"},
                                  "verified_values": values, "calculations": calculations, "formula_display": "2025년 − 2024년",
                                  "outcome": None, "status": "success", "reported_changes": []},
            "sources": sources}


def test_t03_partial_calculation_unit_and_per_target_citation_pages():
    """P1-08·P1-03: 요청 연산 일부만 계산되면 partial, 표 머리글 단위 보충, 같은 청크라도 값이 있는 쪽을 각주로."""
    from reportanchor.public_view import project_t03

    docs = {"d_1": {"title": "문서", "document_version": "v1"}}
    diff = {"operation": "difference", "status": "computed", "display_value": "34", "unit": "백만원",
            "operand_target_ids": ["t2", "t1"]}
    withheld = {"operation": "percent_change", "status": "not_computed", "operand_target_ids": ["t2", "t1"]}
    view = project_t03(_comparison_result(["difference", "percent_change"], [diff, withheld]), docs)
    assert view["status"] == "partial"
    assert [n.code for n in view["answer"].notices] == ["comparison_withheld"]
    sentence = view["answer"].blocks[0].sentence
    assert sentence[0].text == "2024년 경상운영비는 4,532백만원입니다."
    assert [(c.page, c.highlight_block_ids) for c in view["answer"].citations] == [(1, ["b1"]), (2, ["b2"])]
    assert len(view["sources"]) == 1  # 청크당 원문 1건
    assert project_t03(_comparison_result(["difference"], [diff]), docs)["status"] == "complete"


def test_t01_citation_uses_verified_page_of_multi_page_chunk():
    """P1-03: 여러 쪽 청크라도 각주는 검증 단계가 확인한 쪽·블록을 가리킨다."""
    from reportanchor.public_view import project_t01

    docs = {"d_1": {"title": "문서", "document_version": "v1"}}
    source = {"chunk_id": "c1", "document_key": "d_1", "pages": [1, 2], "text": "원문",
              "source_spans": [{"block_id": "b1"}, {"block_id": "b2"}], "context_source_spans": []}
    claim = {"claim_id": "claim_0001", "claim_text": "확정 문장.", "evidence_refs": ["c1"],
             "sources": [{"chunk_id": "c1", "source_refs": [
                 {"block_id": "b2", "source_locator": {"pdf_page": 2}}]}]}
    result = {"workflow_result": {"status": "success", "verified_claims": [claim], "unconfirmed_items": []},
              "sources": [source]}
    view = project_t01(result, docs)
    citation, = view["answer"].citations
    assert (citation.page, citation.chunk_id, citation.highlight_block_ids) == (2, "c1", ["b2"])
    assert [s["chunk_id"] for s in view["sources"]] == ["c1"]


def test_finalization_failure_still_completes_job(env, monkeypatch):
    """P1-11: 공개 결과 정리 중 예외가 나도 잡이 running에 남지 않는다(이후 모델 변경 409 고착 방지)."""
    import reportanchor.rag_adapter as adapter

    def broken(value, secret):
        raise RuntimeError("redact failed")

    monkeypatch.setattr(adapter, "redact", broken)
    env["fake"].n10 = {"route": "general_chat", "chat_reply": "안녕하세요.", "reason": "인사"}
    review = run_query(env["client"], question="안녕하세요", document_ids=[])
    assert review["thread_status"] == "error" and review["error_message"]
    assert not env["app"].state.ra.rag.has_running_queries()


def test_request_size_limits(env):
    """P1-12: 비교 이력 레코드 크기와 Content-Length 없는 multipart 업로드를 거부한다."""
    client = env["client"]
    big = {"turn": 1, "request_ref": "q1", "metric": "x" * 5000}
    r = client.post("/api/queries", json={"question": "차액은?", "document_ids": [env["doc"]["document_id"]],
                                          "comparison_context": {"turn": 2, "records": [big]}})
    assert r.status_code == 422

    def chunks():
        yield b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.pdf\"\r\n\r\n%PDF-1.7\r\n--b--\r\n"

    r = client.post("/api/documents/upload", content=chunks(), headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 411


def test_model_setting_is_unchanged_when_persisting_fails(tmp_path):
    """P1-09: 설정 저장에 실패하면 실행 중 설정(N-10용)도 바뀌지 않는다."""
    from reportanchor.llm import ModelManager
    from reportanchor.store import Store

    store = Store(tmp_path / "m.db")
    store.init()
    manager = ModelManager(Settings(data_dir=tmp_path, autodetect_model=False), store)
    before = manager.get()

    def broken(key, value):
        raise OSError("disk full")

    store.put_setting = broken
    with pytest.raises(OSError):
        manager.set("local", "new-model", None)
    assert manager.get() == before


def test_saved_cloud_setting_the_engine_rejects_does_not_block_startup(tmp_path):
    """P1-04: 엔진이 받지 않는 저장 설정(허용 목록의 다른 Cloud 주소)이 있어도 서버가 뜨고, 변경 요청은 400이다."""
    from reportanchor.store import Store

    host = "https://llm.example.com"
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "none", api_key=API_KEY, allow_cloud=True,
                        autodetect_model=False, extra_allowed_ollama_hosts=(host,))
    settings.data_dir.mkdir(parents=True)
    store = Store(settings.db_path)
    store.init()
    store.put_setting("model", {"provider": "cloud", "base_url": host, "model": "m"})
    app = create_app(settings, ollama_transport=httpx.MockTransport(FakeOllama()))
    with TestClient(app, base_url=BASE) as client:
        assert client.get("/api/health").json()["ok"] is True
        assert app.state.ra.rag.workspace.draft_node is None
        r = client.post("/api/model", json={"provider": "cloud", "model": "m", "base_url": host})
        assert r.status_code == 400


def test_spa_index_link_into_data_dir_is_not_served(tmp_path):
    """P0-03: index.html이 데이터 디렉터리 파일을 가리키는 링크면 SPA를 서빙하지 않는다."""
    dist, data = tmp_path / "dist", tmp_path / "data"
    dist.mkdir()
    data.mkdir()
    (data / "secret.html").write_text("H02비공개카나리아", encoding="utf-8")
    (data / "index.html").write_text("H02비공개카나리아", encoding="utf-8")
    with TestClient(create_app(Settings(data_dir=data, frontend_dist=data, autodetect_model=False)), base_url=BASE) as c:
        r = c.get("/")  # 정적 루트가 데이터 디렉터리 자체여도 index.html을 내보내지 않는다
        assert r.status_code == 404 and "H02비공개카나리아" not in r.text
    try:
        (dist / "index.html").symlink_to(data / "secret.html")
    except OSError:
        pytest.skip("심볼릭 링크를 만들 권한이 없습니다.")
    app = create_app(Settings(data_dir=data, frontend_dist=dist, autodetect_model=False))
    with TestClient(app, base_url=BASE) as client:
        for path in ("/", "/workspace/x"):
            r = client.get(path)
            assert r.status_code == 404 and "H02비공개카나리아" not in r.text


def test_t01_year_followup_reaches_retrieval_with_previous_metric(env):
    fake, client = env["fake"], env["client"]
    doc_id = env["doc"]["document_id"]
    first_question = "2024년 경상운영비는 얼마야?"
    first = run_query(client, question=first_question, document_ids=[doc_id])
    assert first["thread_status"] == "complete"
    fake.claims = [("2025년 경상운영비는 4,566백만원이다.", True)]
    before = len(fake.calls)
    followup = run_query(client, question="그럼 2025년은?", document_ids=[doc_id], conversation_history=[
        {"question": first_question, "answer": first["summary_text"], "route": "T-01"},
        {"question": "고마워", "answer": "천만에요.", "route": "general_chat"},
    ])
    assert followup["thread_status"] == "complete" and "4,566" in followup["summary_text"]
    calls = fake.calls[before:]
    assert sum(call["kind"] == "N-10" for call in calls) == 1
    assert calls[0]["body"]["messages"][-1]["content"].endswith("질문: 2025년 경상운영비는 얼마야?")
    n04 = next(call for call in calls if call["kind"] == "N-04")
    assert "2025년 경상운영비는 얼마야?" in n04["body"]["messages"][-1]["content"]
    assert followup["answer"]["citations"][0]["page"] == 2


def test_year_followup_without_subject_requests_clarification(env):
    result = run_query(env["client"], question="그럼 2025년은?", document_ids=[env["doc"]["document_id"]])
    assert result["thread_status"] == "clarification"
    assert not result["sources"] and "어떤 항목" in result["summary_text"]


def test_t03_one_verified_year_is_not_a_complete_comparison(env):
    env["fake"].n10 = {"route": "T-03", "reason": "정량 비교"}
    result = run_query(env["client"], question="2024년과 2026년 경상운영비를 비교해줘",
                       document_ids=[env["doc"]["document_id"]])
    assert result["thread_status"] == "partial"
    assert "4,532" in result["summary_text"]
    assert "2026년" not in result["summary_text"]
    assert result["answer"]["notices"][0]["code"] == "comparison_withheld"
    assert [citation["page"] for citation in result["answer"]["citations"]] == [1]


def test_citation_focus_renders_only_selected_pdf_block(env):
    import pymupdf

    from reportanchor.rag_adapter import render_page_png

    client = env["client"]
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 100), "Verified research funding", fontsize=14)
        page.insert_text((72, 220), "Additional project notes", fontsize=14)
        page = pdf.new_page()
        page.insert_text((72, 100), "Other page", fontsize=14)
        data = pdf.tobytes()
    accepted = client.post("/api/documents/upload", files={"file": ("focus.pdf", data, "application/pdf")})
    doc = wait_job(client, accepted.json()["job_id"])["result"]
    doc_id = doc["document_id"]
    demo = env["app"].state.ra.rag.demo(doc_id)
    chunk = next(chunk for chunk in demo.chunks if len(chunk["source_block_ids"]) == 2)
    first, _ = chunk["source_block_ids"]
    other = next(block_id for block_id, block in demo.blocks.items() if block["pdf_page"] == 2)
    path = f"/api/documents/{doc_id}/pages/1"
    params = {"chunk_id": chunk["chunk_id"], "scale": 1}
    plain = client.get(path, params={**params, "highlight": 0}).content
    whole = client.get(path, params=params).content
    focused = client.get(path, params={**params, "citation_focus": 1, "highlight_block_id": [first, other, first]})
    expected = render_page_png(demo.pdf, 1, 1, [demo.blocks[first]["source_locator"]["bbox"]])
    assert focused.content == expected and focused.content not in (plain, whole)
    assert float(focused.headers["X-ReportAnchor-Page-Focus"]) == pytest.approx(
        demo.blocks[first]["source_locator"]["bbox"][1] / demo.page_layouts[0]["height"], abs=1e-6)
    unfocused = client.get(path, params={**params, "citation_focus": 1, "highlight_block_id": other})
    assert unfocused.content == plain and "X-ReportAnchor-Page-Focus" not in unfocused.headers
    assert client.get(path, params={**params, "citation_focus": 1}).content == plain

    env["fake"].claims = [("Verified research funding", True)]
    review = run_query(client, question="What does the report say about research funding?", document_ids=[doc_id])
    citation = review["answer"]["citations"][0]
    assert citation["highlight_block_ids"] == [first]
    assert citation["quote"].strip() == "Verified research funding"


def _scanned_pdf():
    import pymupdf

    with pymupdf.open() as native, pymupdf.open() as scan:
        page = native.new_page()
        page.insert_text((72, 120), "RESEARCH TARGET 50", fontsize=30)
        image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
        page = scan.new_page()
        page.insert_image(page.rect, stream=image)
        assert not page.get_text().strip()
        return scan.tobytes()


def test_scanned_pdf_is_searchable_with_local_ocr(tmp_path):
    from pathlib import Path

    import pymupdf

    try:
        tessdata = pymupdf.get_tessdata()
    except RuntimeError:
        pytest.skip("Tesseract language data not installed")
    if not (Path(tessdata) / "eng.traineddata").is_file():
        pytest.skip("Tesseract English language data not installed")

    config = Settings(data_dir=tmp_path, autodetect_model=False, ocr_language="eng", ocr_tessdata=tessdata)
    with TestClient(create_app(config), base_url=BASE) as client:
        response = client.post("/api/documents/upload",
                               files={"file": ("scan.pdf", _scanned_pdf(), "application/pdf")})
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "completed", job
        doc = job["result"]
        assert doc["extractor"] == "pymupdf-ocr" and doc["ocr_pages"] == [1]
        result = run_query(client, question="research target", document_ids=[doc["document_id"]], mode="search")
        assert result["thread_status"] == "complete" and result["sources"][0]["pages"] == [1]
        assert "TARGET 50" in result["sources"][0]["excerpt"]
        # 이슈 #56·#57: 큰 경고 대신 인용에 '이미지 판독' 배지와 원본 영역 이미지를 붙인다.
        assert all(notice["code"] != "extraction_review_required" for notice in result["answer"]["notices"])
        citation = result["answer"]["citations"][0]
        assert citation["region_image"] is True and citation["image_reading"] is True
        region = client.get(f"/api/documents/{doc['document_id']}/pages/1/region",
                            params={"chunk_id": citation["chunk_id"]})
        assert region.status_code == 200 and region.content.startswith(b"\x89PNG")


def test_missing_ocr_data_reports_requirement_and_keeps_native_uploads(tmp_path):
    config = Settings(data_dir=tmp_path / "workspace", autodetect_model=False,
                      ocr_tessdata=str(tmp_path / "missing-language-data"))
    with TestClient(create_app(config), base_url=BASE) as client:
        response = client.post("/api/documents/upload",
                               files={"file": ("scan.pdf", _scanned_pdf(), "application/pdf")})
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "error" and "Tesseract 언어 데이터" in job["error"]
        assert not client.get("/api/documents").json()["documents"]
        response = client.post("/api/documents/upload",
                               files={"file": ("native.pdf", make_pdf(), "application/pdf")})
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "completed" and job["result"]["extractor"] == "pymupdf"


def test_nw_pipeline_timeout_registers_native_fallback(tmp_path, monkeypatch, capsys):
    import subprocess
    import sys

    from scripts import ingest_uploaded_pdf

    pdf = tmp_path / "native.pdf"
    pdf.write_bytes(make_pdf())
    monkeypatch.setattr(sys, "argv", ["ingest_uploaded_pdf", "--pdf", str(pdf), "--out", str(tmp_path / "result"),
                                      "--extractor", "vlm", "--vlm-timeout", "1", "--vlm-fallback"])

    def time_out(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(ingest_uploaded_pdf.subprocess, "run", time_out)
    assert ingest_uploaded_pdf.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["data"]["extractor"] == "pymupdf"
    assert "VLM 전체 처리 시간이 초과" in report["data"]["extraction_notice"]
    assert report["data"]["chunk_count"] > 0


def _pages_pdf(path, count):
    import pymupdf

    doc = pymupdf.open()
    for number in range(count):
        doc.new_page().insert_text((72, 100), f"Budget page {number + 1}", fontsize=11)
    doc.save(path)
    doc.close()


def test_upload_accepts_more_than_the_old_300_page_cap(tmp_path):
    from rag.ingest.limits import MAX_PDF_PAGES
    from scripts import ingest_uploaded_pdf

    assert MAX_PDF_PAGES == 1000
    pdf = tmp_path / "long.pdf"
    _pages_pdf(pdf, 461)
    data = ingest_uploaded_pdf.ingest(pdf, tmp_path / "out")
    assert data["page_count"] == 461 and data["chunk_count"] > 0


def test_upload_rejects_pdfs_over_the_page_cap_on_both_paths(tmp_path):
    from scripts import ingest_uploaded_pdf

    pdf = tmp_path / "huge.pdf"
    _pages_pdf(pdf, 1001)
    message = "PDF는 1~1,000페이지까지 업로드할 수 있습니다."
    with pytest.raises(ValueError, match=message):
        ingest_uploaded_pdf.ingest(pdf, tmp_path / "out")
    with pytest.raises(ValueError, match=message):  # VLM 경로도 파이프라인을 띄우기 전에 막는다
        ingest_uploaded_pdf.ingest_vlm(pdf, tmp_path / "vlm", [], timeout=1)


def test_region_crop_follows_page_rotation():
    import pymupdf

    from reportanchor.rag_adapter import render_region_png

    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(100, 100, 200, 150), color=(1, 0, 0), fill=(1, 0, 0))
    page.set_rotation(90)
    data = doc.tobytes()
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "r.pdf"
        pdf.write_bytes(data)
        png = render_region_png(pdf, 1, [[100, 100, 200, 150]], 1.0)
    pix = pymupdf.Pixmap(png)
    assert pix.height > pix.width  # 90도 회전한 쪽에서는 세로로 긴 영역
    samples = pix.samples
    red = sum(1 for i in range(0, len(samples), pix.n) if samples[i] > 200 and samples[i + 1] < 80)
    assert red / (pix.width * pix.height) > 0.6  # 여백을 빼면 거의 빨간 사각형
