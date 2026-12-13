"""대화 저장, 복원, 압축 및 질의 체크포인트를 모의 Ollama로 검사한다."""

from dataclasses import replace
import json
import re
import sqlite3
from unittest.mock import ANY
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient
from ollama_fake import BASE, SUPPORTED_CLAIM, FakeOllama, make_pdf, node_kind, wait_job

from rag.workflows import claim_verification, criteria_review
from rag.web.compaction import GROUNDING_NOTICE, HANDOFF_KEYS, estimate_tokens
from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.rag_adapter import SUMMARY_WAIT_SLOTS


CHAT_REPLY = "함께 이야기해요."
HANDOFF_NOTICE = "문서의 수치와 사실은 문서 질문을 통해 확인해 주세요."
FIRST_QUESTION = "오늘 이야기를 시작할까요?"
CHAT = {"route": "general_chat", "chat_reply": CHAT_REPLY, "reason": "일반 대화"}


class SessionOllama(FakeOllama):
    def reset(self):
        super().reset()
        self.n10 = CHAT
        self.compaction_requests = []
        self.fail_compaction = False

    def __call__(self, request):
        assert request.url.host == "127.0.0.1"
        body = json.loads(request.content)
        if node_kind(body) != "N-10" and GROUNDING_NOTICE in body["messages"][0]["content"]:
            self.compaction_requests.append(body)
            if self.fail_compaction:
                raise httpx.ReadTimeout("offline", request=request)
            return self.reply(dict.fromkeys(HANDOFF_KEYS, []) | {"summary_text": "이전 질문을 정리했습니다."})
        assert node_kind(body) != "unknown"
        return super().__call__(request)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist", autodetect_model=False,
                    local_model="session-test-model")


def session(client, **body):
    response = client.post("/api/sessions", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def detail(client, session_id):
    response = client.get(f"/api/sessions/{session_id}")
    assert response.status_code == 200, response.text
    return response.json()


def list_checkpoints(client, session_id):
    response = client.get(f"/api/sessions/{session_id}/checkpoints")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["session_id"] == session_id
    return body["checkpoints"]


def query(client, question, **body):
    response = client.post("/api/queries", json={"question": question, **body})
    assert response.status_code == 202, response.text
    accepted = response.json()
    return accepted, wait_job(client, accepted["job_id"], timeout=10)


def upload_document(client, title="budget.pdf", **pdf_options):
    response = client.post("/api/documents/upload", files={"file": (title, make_pdf(**pdf_options), "application/pdf")})
    assert response.status_code == 202, response.text
    return wait_job(client, response.json()["job_id"], timeout=10)["result"]


def document_scope(document):
    return [{key: document[key] for key in ("document_id", "document_version", "title")}]


def test_session_create_list_rename_archive_and_budget(settings):
    configured = replace(settings, context_limit_tokens=1200, context_buffer_ratio=0.25)
    with TestClient(create_app(configured, ollama_transport=httpx.MockTransport(SessionOllama())), base_url=BASE) as client:
        document_id = "d_" + "1" * 24
        first = session(client, title="첫 대화", document_ids=[document_id, document_id])
        second = session(client)
        first_id, second_id = first["session_id"], second["session_id"]
        assert re.fullmatch(r"s_[a-f0-9]{24}", first_id)
        assert first["active_document_ids"] == [document_id]
        assert [row["session_id"] for row in client.get("/api/sessions").json()["sessions"]] == [second_id, first_id]

        first_path = f"/api/sessions/{first_id}"
        renamed = client.patch(first_path, json={"title": "이름 변경"})
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "이름 변경"
        assert [row["session_id"] for row in client.get("/api/sessions").json()["sessions"]] == [first_id, second_id]
        archived = client.patch(first_path, json={"status": "archived"})
        assert archived.status_code == 200
        assert archived.json()["status"] == "archived"
        assert client.get("/api/sessions").json() == {"sessions": [second]}

        restored = detail(client, first_id)
        assert restored == dict(session=archived.json(), turns=[], compaction=None, compaction_count=0, checkpoint_count=0,
            budget=dict(active_tokens=0, threshold_tokens=900, context_limit_tokens=1200,
                        buffer_ratio=0.25, needs_compaction=False))


def test_unknown_sessions_return_404_before_enqueuing_and_inputs_are_bounded(settings):
    fake = SessionOllama()
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake))
    with TestClient(app, base_url=BASE) as client:
        unknown_id = "s_" + "1" * 24
        path = f"/api/sessions/{unknown_id}"
        for response in (client.get(path), client.patch(path, json={"title": "대화"}), client.post(path + "/compact"),
                         client.post("/api/queries", json={"question": "안녕하세요", "session_id": unknown_id})):
            assert response.status_code == 404
            assert response.json()["detail"] == "대화 세션을 찾을 수 없습니다."
        assert client.post("/api/queries", json={"question": "안녕하세요", "session_id": "bad"}).status_code == 422
        assert client.post("/api/sessions", json={"title": "긴" * 121}).status_code == 422
        assert client.post("/api/sessions", json={"document_ids": ["d"] * 21}).status_code == 422
        assert app.state.ra.rag.jobs == {}
        assert fake.calls == []


def test_query_persists_public_review_scope_and_checkpoints_across_restart(settings, monkeypatch):
    fake = SessionOllama()
    fake.n10 = {"route": "T-01", "chat_reply": None, "reason": "문서 질문"}
    transport = httpx.MockTransport(fake)
    app = create_app(settings, ollama_transport=transport)
    workspace = app.state.ra.rag.workspace
    submit_task = workspace.submit_task

    def complete_before_first_poll(*args, **kwargs):
        routed = submit_task(*args, **kwargs)
        workspace.qa_pool.submit(lambda: None).result(timeout=10)
        return routed

    monkeypatch.setattr(workspace, "submit_task", complete_before_first_poll)
    with TestClient(app, base_url=BASE) as client:
        document = upload_document(client)
        document_id = document["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        question = "  2024년 경상운영비는 얼마인가요?\n"
        accepted, job = query(client, question, session_id=session_id, document_ids=[document_id], request_ref="persist")
        assert re.fullmatch(r"t_[a-f0-9]{24}", accepted["turn_id"])
        assert accepted["session_id"] == session_id
        assert job["status"] == "completed"
        review = job["result"]
        response = client.get(f"/api/sessions/{session_id}?include_checkpoints=1")
        assert response.status_code == 200, response.text
        saved = response.json()
        assert saved["checkpoint_count"] == len(saved["checkpoints"]) > 0
        assert saved["checkpoints"] == list_checkpoints(client, session_id)
        assert "checkpoints" not in detail(client, session_id)
        turn, = saved["turns"]
        assert turn["status"] == "completed"
        assert review["route"] == turn["route"] == "T-01"
        assert turn["question"] == question
        assert SUPPORTED_CLAIM in turn["answer_text"]
        assert turn["final_review"] == review
        assert turn["evidence_report"] == review["evidence_audit"]
        assert turn["turn_id"] == accepted["turn_id"] and turn["job_id"] == accepted["job_id"]
        assert turn["document_scope"] == document_scope(document)
        assert turn["token_estimate"] == estimate_tokens(question + "\n" + turn["answer_text"])
        checkpoints = saved["checkpoints"][::-1]
        assert [checkpoint["step_index"] for checkpoint in checkpoints] == list(range(1, len(checkpoints) + 1))
        assert {checkpoint["status"] for checkpoint in checkpoints} == {"queued", "running", "completed", "success"}
        assert all(cp["job_id"] == job["job_id"] and cp["request_ref"] == "persist" and cp["workflow_name"] == "query"
                   and cp["state"]["stage"] == cp["step_name"] for cp in checkpoints)
        route_checkpoint, = [cp for cp in checkpoints if cp["step_name"] == "N-10"]
        assert route_checkpoint["state"]["route"] == "T-01"
        engine_steps = [cp for cp in checkpoints if "engine_status" in cp["state"]]
        assert [cp["step_name"] for cp in engine_steps] == [
            "선택한 자료 검색 중", "입력 확인 완료", "검색 완료 · 원문 문맥 조회 중",
            "원문 연결 완료 · 답변 초안 작성 중", "주장 생성 완료 · 원문 대조 중",
            "판정 완료 · 필요 시 1회 보정 중", "결과 정리 완료", "검토 완료",
        ]
        assert all(cp["state"]["engine_status"] == cp["status"] for cp in engine_steps)
        node_steps = [cp for cp in checkpoints if "run_count" in cp["state"]]
        assert [cp["step_name"] for cp in node_steps] == [
            "validate_input", "N-01", "N-02", "N-04", "N-03", "assemble_result",
        ]
        assert checkpoints[-1]["state"] == {"stage": "완료", "status": "completed", "route": "T-01"}

    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as restarted:
        assert restarted.get(f"/api/sessions/{session_id}?include_checkpoints=1").json() == saved
        assert restarted.get(f"/api/jobs/{job['job_id']}").json() == job
        assert restarted.get(f"/api/jobs/{'0' * 32}").status_code == 404


def test_search_records_n01_checkpoint(settings):
    fake = SessionOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        _, job = query(client, "경상운영비", session_id=session_id, document_ids=[document_id], mode="search")
        checkpoint, = [cp for cp in list_checkpoints(client, session_id) if cp["step_name"] == "N-01"]
        assert checkpoint["job_id"] == job["job_id"]
        assert checkpoint["state"]["candidates"]
        assert fake.calls == []


@pytest.mark.parametrize(("route", "question", "node_ids"), [
    ("T-02", "2025년 경상운영비가 4,000백만원 이상이어야 한다",
     ["validate_input", "N-05", "N-01", "N-02", "N-06", "collect_criterion", "N-03", "assemble_result"]),
    ("T-03", "2024년과 2025년 경상운영비 차액을 알려줘",
     ["N-07", "N-01", "N-02", "collect_target", "N-01", "N-02", "collect_target",
      "N-08", "N-09", "N-03", "assemble"]),
    ("T-04", f'다음 문장이 맞는지 검증해 줘: "{SUPPORTED_CLAIM}"',
     ["validate_input", "N-01", "N-02", "N-03", "assemble_result"]),
    ("T-05", "문서 전체를 요약해 주세요", ["summarize_document"]),
])
def test_session_tools_record_node_checkpoints(settings, route, question, node_ids):
    fake = SessionOllama()
    fake.n10 = {"route": route, "chat_reply": None, "reason": "문서 질문"}
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        _, job = query(client, question, session_id=session_id, document_ids=[document_id])
        assert job["result"]["route"] == route
        assert job["result"]["thread_status"] == "complete"
        checkpoints = list_checkpoints(client, session_id)[::-1]
        nodes = [cp for cp in checkpoints if cp["step_name"] in node_ids]
        assert [cp["step_name"] for cp in nodes] == node_ids
        assert all(cp["job_id"] == job["job_id"] and cp["status"] == "success" for cp in nodes)
        assert all(cp["state"]["run_count"] >= 1 for cp in nodes)
        assert all(SUPPORTED_CLAIM not in json.dumps(cp["state"], ensure_ascii=False) for cp in nodes)
        if route == "T-03":
            assert [cp["state"]["run_count"] for cp in nodes if cp["step_name"] == "N-01"] == [1, 1]


@pytest.mark.parametrize(("route", "question", "workflow"), [
    pytest.param("T-02", "2025년 경상운영비가 4,000백만원 이상이어야 한다", criteria_review, id="T-02"),
    pytest.param("T-04", f'다음 문장이 맞는지 검증해 줘: "{SUPPORTED_CLAIM}"', claim_verification, id="T-04"),
])
def test_retrieval_checkpoint_survives_failure_in_next_node(settings, monkeypatch, route, question, workflow):
    fake = SessionOllama()
    fake.n10 = {"route": route, "chat_reply": None, "reason": "문서 질문"}
    next_node_started, stop_next_node = Event(), Event()

    def fail_context(*args, **kwargs):
        next_node_started.set()
        assert stop_next_node.wait(timeout=10)
        raise RuntimeError("test failure after retrieval")

    monkeypatch.setattr(workflow, "get_source_context", fail_context)
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake))
    with TestClient(app, base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        response = client.post("/api/queries", json={"question": question, "session_id": session_id,
                                                    "document_ids": [document_id]})
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        try:
            assert next_node_started.wait(timeout=10)
            assert client.get(f"/api/jobs/{job_id}").json()["status"] == "running"
            retrieval, = [cp for cp in list_checkpoints(client, session_id) if cp["step_name"] == "N-01"]
            assert retrieval["job_id"] == job_id
            assert retrieval["status"] == "success" and retrieval["state"]["candidate_count"] > 0
            assert SUPPORTED_CLAIM not in json.dumps(retrieval["state"], ensure_ascii=False)
        finally:
            stop_next_node.set()
        job = wait_job(client, job_id, timeout=10)
        assert job["result"]["thread_status"] == "error"
        assert [cp for cp in list_checkpoints(client, session_id) if cp["step_name"] == "N-01"] == [retrieval]


def test_stateless_query_keeps_response_shape_and_restores_its_finished_job(settings):
    transport = httpx.MockTransport(SessionOllama())
    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as client:
        accepted, job = query(client, FIRST_QUESTION)
        assert accepted == {"job_id": job["job_id"]}
        assert job["result"]["summary_text"] == CHAT_REPLY
        assert client.get("/api/sessions").json() == {"sessions": []}
    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as client:
        assert client.get(f"/api/jobs/{job['job_id']}").json() == job


@pytest.mark.parametrize("fail_compaction", [False, True])
def test_auto_compacts_at_threshold_and_puts_handoff_in_system_message(settings, fail_compaction):
    limit = estimate_tokens("\n".join((FIRST_QUESTION, CHAT_REPLY, "general_chat")))
    configured = replace(settings, context_limit_tokens=limit, context_buffer_ratio=0, context_chars=1)
    fake = SessionOllama()
    fake.fail_compaction = fail_compaction
    with TestClient(create_app(configured, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        query(client, FIRST_QUESTION, session_id=session_id)
        prior = detail(client, session_id)
        assert prior["budget"]["active_tokens"] == prior["budget"]["threshold_tokens"] == limit
        assert prior["compaction"] is None

        _, job = query(client, "이야기를 계속할까요?", session_id=session_id,
                       conversation_history=[{"question": "client-supplied", "answer": "ignore this"}])
        assert job["result"]["summary_text"] == f"{CHAT_REPLY}\n\n{HANDOFF_NOTICE}"
        saved = detail(client, session_id)
        assert saved["turns"][0] == prior["turns"][0]
        assert saved["compaction_count"] == 1
        assert saved["compaction"]["trigger_reason"] == "auto_threshold"
        assert saved["compaction"]["through_seq"] == 1
        assert saved["compaction"]["model_used"] == (None if fail_compaction else configured.local_model)
        request, = fake.compaction_requests
        assert request["format"] == "json"
        assert "이야기를 계속할까요?" not in request["messages"][-1]["content"]
        messages = fake.calls[-1]["body"]["messages"]
        assert [message["role"] for message in messages] == ["system", "user"]
        assert GROUNDING_NOTICE in messages[0]["content"]
        assert all("client-supplied" not in message["content"] for message in messages)


def test_current_question_counts_toward_auto_compaction_threshold(settings):
    limit = estimate_tokens("\n".join((FIRST_QUESTION, CHAT_REPLY, "general_chat"))) + 1
    configured = replace(settings, context_limit_tokens=limit, context_buffer_ratio=0)
    fake = SessionOllama()
    with TestClient(create_app(configured, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        query(client, FIRST_QUESTION, session_id=session_id)
        prior = detail(client, session_id)["budget"]
        assert prior["active_tokens"] == limit - 1
        assert not prior["needs_compaction"]
        question = "질문을 이어서 보냅니다."
        query(client, question, session_id=session_id,
              conversation_history=[{"question": "client-only", "answer": "ignore this"}])
        compaction = detail(client, session_id)["compaction"]
        assert compaction["trigger_reason"] == "auto_threshold"
        assert compaction["tokens_before"] == prior["active_tokens"] + estimate_tokens(f"{question}\n\n")
        assert len(fake.compaction_requests) == 1


def test_manual_compaction_preserves_raw_turn_and_conflicts_when_nothing_remains(settings):
    fake = SessionOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        path = f"/api/sessions/{session_id}/compact"
        conflict = client.post(path)
        assert conflict.status_code == 409
        assert conflict.json()["detail"] == "압축할 대화가 아직 없습니다."
        query(client, FIRST_QUESTION, session_id=session_id)
        original = detail(client, session_id)["turns"]
        response = client.post(path)
        assert response.status_code == 200, response.text
        result = response.json()
        saved = detail(client, session_id)
        assert saved["turns"] == original
        assert saved["budget"] == result["budget"]
        assert saved["compaction"] == result["compaction"]
        assert saved["compaction"]["trigger_reason"] == "manual"
        assert saved["compaction"]["model_used"] == settings.local_model
        assert client.post(path).status_code == 409


def test_session_api_reports_oversized_handoff(settings):
    configured = replace(settings, context_limit_tokens=500, context_buffer_ratio=0)
    app = create_app(configured, ollama_transport=httpx.MockTransport(SessionOllama()))
    store = app.state.ra.store.sessions
    documents = [{"document_id": f"d_{index:024x}", "title": f"정책 보고서 {index}"} for index in range(20)]
    with TestClient(app, base_url=BASE) as client:
        session_id = session(client)["session_id"]
        turn = store.append_turn(session_id, question="문서 비교", mode="qa", document_scope=documents)
        store.finish_turn(turn["turn_id"], status="completed", answer_text=CHAT_REPLY, route="T-03")

        response = client.post(f"/api/sessions/{session_id}/compact")
        assert response.status_code == 200, response.text
        result = response.json()
        usage = dict(handoff_over_budget=True, handoff_tokens=result["compaction"]["tokens_after"], handoff_budget=200)
        assert usage["handoff_tokens"] > usage["handoff_budget"]
        assert {key: result[key] for key in usage} == usage
        assert {key: result["budget"][key] for key in usage} == usage
        assert detail(client, session_id)["budget"] == result["budget"]


def test_chat_with_selected_document_and_handoff_warns_to_verify_document_facts(settings):
    fake = SessionOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        scope = {"session_id": session_id, "document_ids": [document_id]}
        _, initial = query(client, FIRST_QUESTION, **scope)
        assert initial["result"]["summary_text"] == CHAT_REPLY
        assert client.post(f"/api/sessions/{session_id}/compact").status_code == 200

        _, job = query(client, "감사합니다!", **scope)
        review = job["result"]
        assert review["route"] == "general_chat"
        assert review["summary_text"] == f"{CHAT_REPLY}\n\n{HANDOFF_NOTICE}"
        assert HANDOFF_NOTICE in json.dumps(review["answer"], ensure_ascii=False)

        fake.n10 = {**CHAT, "chat_reply": "네, 포함됩니다."}
        _, job = query(client, "그러면 그것도 포함되나요?", **scope)
        assert job["result"]["route"] == "needs_clarification"
        assert "네, 포함됩니다." not in job["result"]["summary_text"]


@pytest.mark.parametrize("question", ["감사합니다!", "선거 이야기거든요."])
def test_chat_with_handoff_warns_after_deselecting_documents(settings, question):
    fake = SessionOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        query(client, FIRST_QUESTION, session_id=session_id, document_ids=[document_id])
        assert client.post(f"/api/sessions/{session_id}/compact").status_code == 200

        _, job = query(client, question, session_id=session_id, document_ids=[])
        review = job["result"]
        assert review["route"] == "general_chat"
        assert review["summary_text"] == f"{CHAT_REPLY}\n\n{HANDOFF_NOTICE}"
        assert HANDOFF_NOTICE in detail(client, session_id)["turns"][-1]["answer_text"]


@pytest.mark.parametrize("question", ["그러면 그것도 포함되나요?", "혹시 그건 맞나요?", "거기서 어떻게 하나요?"])
def test_handoff_reference_without_selected_documents_requires_clarification(settings, question):
    fake = SessionOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        query(client, FIRST_QUESTION, session_id=session_id, document_ids=[document_id])
        assert client.post(f"/api/sessions/{session_id}/compact").status_code == 200

        fake.n10 = {**CHAT, "chat_reply": "네, 포함됩니다."}
        _, job = query(client, question, session_id=session_id, document_ids=[])
        review = job["result"]
        assert review["route"] == "needs_clarification"
        assert review["summary_text"] == "확인할 문서를 선택한 뒤 다시 질문해 주세요."
        assert "네, 포함됩니다." not in json.dumps(review["answer"], ensure_ascii=False)


def test_routing_history_excludes_other_document_versions_and_later_finished_turns(settings, monkeypatch):
    fake = SessionOllama()
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake))
    rag = app.state.ra.rag
    store = rag.sessions
    original_history = rag._session_history
    entered, release = Event(), Event()

    def delay_earlier_turn(payload, cfg):
        if payload["request_ref"] == "earlier":
            entered.set()
            assert release.wait(timeout=10)
        return original_history(payload, cfg)

    monkeypatch.setattr(rag, "_session_history", delay_earlier_turn)
    with TestClient(app, base_url=BASE) as client:
        doc_a = upload_document(client)
        doc_b = upload_document(client, "strategy.pdf", pages=("정책 사업 계획과 추진 전략",))
        doc_b_id = doc_b["document_id"]
        session_id = session(client)["session_id"]
        previous_b = "이 문서로 앞에서 한 질문"
        old_b_scope = [{**document_scope(doc_b)[0], "document_version": "old-version"}]
        for question, scope in (("다른 문서에서 한 질문", document_scope(doc_a)),
                                ("이전 문서 버전에서 한 질문", old_b_scope),
                                (previous_b, document_scope(doc_b))):
            turn = store.append_turn(session_id, question=question, mode="qa", document_scope=scope)
            store.finish_turn(turn["turn_id"], status="completed", answer_text=CHAT_REPLY, route="general_chat")

        try:
            response = client.post("/api/queries", json={"question": "이야기를 이어갈까요?", "session_id": session_id,
                "document_ids": [doc_b_id], "request_ref": "earlier"})
            assert response.status_code == 202 and entered.wait(timeout=10)
            _, later = query(client, "나중에 접수된 질문", session_id=session_id, document_ids=[doc_b_id])
            assert later["result"]["route"] == "general_chat"
        finally:
            release.set()
        earlier = wait_job(client, response.json()["job_id"], timeout=10)
        assert earlier["result"]["route"] == "general_chat"
        messages = fake.calls[-1]["body"]["messages"]
        assert messages[1:-1] == [
            {"role": "user", "content": previous_b}, {"role": "assistant", "content": CHAT_REPLY},
        ]


def test_restart_reconciles_queued_turn_before_new_queries(settings):
    transport = httpx.MockTransport(SessionOllama())
    app = create_app(settings, ollama_transport=transport)
    with TestClient(app, base_url=BASE) as client:
        session_id = session(client)["session_id"]
        store = app.state.ra.store.sessions
        orphan = store.append_turn(session_id, question=FIRST_QUESTION, mode="qa", status="queued")

    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as restarted:
        turn, = detail(restarted, session_id)["turns"]
        assert turn["turn_id"] == orphan["turn_id"]
        assert turn["question"] == FIRST_QUESTION
        assert turn["status"] == "interrupted"
        assert turn["error_message"] and turn["finished_at"]
        assert restarted.post(f"/api/sessions/{session_id}/compact").status_code == 200


def test_terminal_snapshot_is_committed_by_finish_turn(settings, monkeypatch):
    app = create_app(settings, ollama_transport=httpx.MockTransport(SessionOllama()))
    store = app.state.ra.store.sessions
    finish_turn = store.finish_turn
    written = []

    def record_finish(turn_id, **fields):
        turn = finish_turn(turn_id, **fields)
        written.append((fields.get("job_snapshot"), store.get_job_snapshot(turn["job_id"])))
        return turn

    monkeypatch.setattr(store, "finish_turn", record_finish)
    with TestClient(app, base_url=BASE) as client:
        session_id = session(client)["session_id"]
        _, job = query(client, FIRST_QUESTION, session_id=session_id)
        snapshot = {**job, "_scope": [], "_session_id": session_id, "_turn": ANY}
        assert written == [(snapshot, snapshot)]


@pytest.mark.parametrize("failures", [1, 2])
def test_terminal_snapshot_retries_finish_turn_and_recovers_after_restart(settings, monkeypatch, failures):
    transport = httpx.MockTransport(SessionOllama())
    app = create_app(settings, ollama_transport=transport)
    store = app.state.ra.store.sessions
    finish_turn = store.finish_turn
    attempts = []

    def fail_finish(turn_id, **fields):
        attempts.append(fields.get("job_snapshot"))
        if len(attempts) <= failures:
            raise sqlite3.OperationalError("test turn write failure")
        return finish_turn(turn_id, **fields)

    monkeypatch.setattr(store, "finish_turn", fail_finish)
    with TestClient(app, base_url=BASE) as client:
        session_id = session(client)["session_id"]
        _, job = query(client, FIRST_QUESTION, session_id=session_id)
        # 완료된 대화 잡은 저장 경로와 관계없이 저장되는 답변 원문을 공개 잡에도 싣는다.
        assert job["answer_text"] == CHAT_REPLY
        snapshot = {**job, "_scope": [], "_session_id": session_id, "_turn": ANY}
        assert attempts == [snapshot, snapshot]
        assert store.get_job_snapshot(job["job_id"]) == snapshot
        turn, = detail(client, session_id)["turns"]
        assert turn["status"] == ("completed" if failures == 1 else "queued")

    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as restarted:
        turn, = detail(restarted, session_id)["turns"]
        assert turn["status"] == "completed"
        assert turn["answer_text"] == CHAT_REPLY
        assert turn["final_review"] == job["result"]
        assert restarted.get(f"/api/jobs/{job['job_id']}").json() == job


def test_query_fails_when_neither_turn_nor_snapshot_can_be_saved(settings, monkeypatch):
    app = create_app(settings, ollama_transport=httpx.MockTransport(SessionOllama()))
    store = app.state.ra.store.sessions
    attempts = []

    def fail_finish(turn_id, **fields):
        attempts.append(("finish_turn", fields["job_snapshot"]["status"]))
        raise sqlite3.OperationalError("test turn write failure")

    def fail_snapshot(job_id, snapshot, **kwargs):
        attempts.append(("save_job_snapshot", snapshot["status"]))
        raise sqlite3.OperationalError("test snapshot write failure")

    monkeypatch.setattr(store, "finish_turn", fail_finish)
    monkeypatch.setattr(store, "save_job_snapshot", fail_snapshot)
    with TestClient(app, base_url=BASE) as client:
        session_id = session(client)["session_id"]
        _, job = query(client, FIRST_QUESTION, session_id=session_id)
        assert attempts == [("finish_turn", "completed")] * 2 + [("save_job_snapshot", "completed")]
        assert job["status"] == "error"
        assert job["error"] == "답변을 만들었지만 대화 기록에 저장하지 못했습니다. 다시 시도해 주세요."
        assert job["result"] is None
        assert store.get_job_snapshot(job["job_id"]) is None


def test_evidence_followup_after_restart_requires_same_document_scope_and_session(settings):
    fake = SessionOllama()
    fake.n10 = {"route": "T-01", "chat_reply": None, "reason": "문서 질문"}
    transport = httpx.MockTransport(fake)
    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as client:
        doc_a = upload_document(client)["document_id"]
        doc_b = upload_document(client, "strategy.pdf", pages=("정책 사업 계획과 추진 전략",))["document_id"]
        session_id = session(client)["session_id"]
        other_session_id = session(client)["session_id"]
        _, prior = query(client, "2024년 경상운영비는 얼마인가요?", session_id=session_id, document_ids=[doc_a])
        assert prior["result"]["evidence_audit"]["citations"]

    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as restarted:
        def evidence_job(active_session_id, document_id):
            return query(restarted, "직전 답변의 근거를 보여 주세요", session_id=active_session_id,
                         document_ids=[document_id], previous_job_id=prior["job_id"])[1]["result"]

        matched = evidence_job(session_id, doc_a)
        assert matched["thread_status"] == "complete"
        assert matched["audit_of"] == prior["result"]["request_ref"]
        assert matched["evidence_audit"] == prior["result"]["evidence_audit"]
        for active_session_id, document_id in ((session_id, doc_b), (other_session_id, doc_a)):
            rejected = evidence_job(active_session_id, document_id)
            assert rejected["thread_status"] == "clarification"
            assert rejected["evidence_audit"] is None


def test_turn_is_queued_before_execution_and_checkpoint_failure_is_nonfatal(settings, monkeypatch):
    fake = SessionOllama()
    release = Event()

    def wait_for_release(request):
        assert release.wait(timeout=10)
        return fake(request)

    app = create_app(settings, ollama_transport=httpx.MockTransport(wait_for_release))

    def fail_checkpoint(**kwargs):
        raise RuntimeError("checkpoint write failed")

    monkeypatch.setattr(app.state.ra.store.sessions, "add_checkpoint", fail_checkpoint)
    with TestClient(app, base_url=BASE) as client:
        session_id = session(client)["session_id"]
        try:
            response = client.post("/api/queries", json={"question": FIRST_QUESTION, "session_id": session_id})
            assert response.status_code == 202, response.text
            accepted = response.json()
            queued, = detail(client, session_id)["turns"]
            assert queued["status"] == "queued" and queued["turn_id"] == accepted["turn_id"]
            assert client.post("/api/model", json={"provider": "local", "model": "other"}).status_code == 409
        finally:
            release.set()
        assert wait_job(client, accepted["job_id"], timeout=10)["result"]["summary_text"] == CHAT_REPLY
        assert detail(client, session_id)["turns"][0]["status"] == "completed"


def test_cancelled_queued_session_query_persists_an_error_instead_of_an_unfinished_turn(settings):
    configured = replace(settings, query_workers=1)
    fake = SessionOllama()
    started, release = Event(), Event()

    def block_first_call(request):
        started.set()
        assert release.wait(timeout=10)
        return fake(request)

    app = create_app(configured, ollama_transport=httpx.MockTransport(block_first_call))
    with TestClient(app, base_url=BASE) as client:
        session_id = session(client)["session_id"]
        try:
            first = client.post("/api/queries", json={"question": FIRST_QUESTION, "session_id": session_id})
            assert first.status_code == 202 and started.wait(timeout=10)
            # 질의 풀에는 긴 요약 대기용 여유 자리가 있다. 그 자리를 대화 밖 질의로 채워 다음 질의가 대기열에 남게 한다.
            for _ in range(SUMMARY_WAIT_SLOTS):
                assert client.post("/api/queries", json={"question": FIRST_QUESTION}).status_code == 202
            second = client.post("/api/queries", json={"question": "그다음 이야기", "session_id": session_id})
            assert second.status_code == 202
            app.state.ra.rag.pool.shutdown(wait=False, cancel_futures=True)
            job_id = second.json()["job_id"]
            job = wait_job(client, job_id, timeout=10)
            _, turn = detail(client, session_id)["turns"]
            assert turn["status"] == job["result"]["thread_status"] == "error"
            assert turn["final_review"] == job["result"]
            assert app.state.ra.store.sessions.get_job_snapshot(job_id) == {
                **job, "_scope": None, "_session_id": session_id,
            }
        finally:
            release.set()


@pytest.mark.parametrize("status", ["clarification", "error"])
def test_session_turn_status_matches_public_review(settings, status):
    fake = SessionOllama()
    if status == "error":
        fake.status["N-10"] = 429
    else:
        fake.n10 = {"route": "needs_clarification", "reason": "질문 확인"}
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        _, job = query(client, FIRST_QUESTION, session_id=session_id)
        turn, = detail(client, session_id)["turns"]
        assert job["status"] == "completed"
        assert turn["status"] == job["result"]["thread_status"] == status
        assert turn["final_review"] == job["result"]
        assert turn["error_message"] == job["result"]["error_message"]


def test_default_session_detail_omits_checkpoints_and_unknown_checkpoint_list_is_404(settings):
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(SessionOllama())), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        query(client, FIRST_QUESTION, session_id=session_id)
        saved = detail(client, session_id)
        assert "checkpoints" not in saved
        assert saved["checkpoint_count"] == len(list_checkpoints(client, session_id)) > 0
        for value in ("1", "true"):
            response = client.get(f"/api/sessions/{session_id}", params={"include_checkpoints": value})
            assert len(response.json()["checkpoints"]) == saved["checkpoint_count"]
        assert client.get("/api/sessions/s_" + "0" * 24 + "/checkpoints").status_code == 404


def test_delete_session_removes_turns_jobs_and_artifacts_and_keeps_other_sessions(settings):
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(SessionOllama())), base_url=BASE) as client:
        doomed, kept = session(client)["session_id"], session(client)["session_id"]
        accepted, _ = query(client, FIRST_QUESTION, session_id=doomed)
        kept_accepted, _ = query(client, FIRST_QUESTION, session_id=kept)
        artifact = settings.artifact_dir / "h02" / f"{accepted['job_id']}.json"
        assert artifact.exists()
        kept_before = detail(client, kept)

        response = client.delete(f"/api/sessions/{doomed}")
        assert response.status_code == 200, response.text
        assert response.json() == {"deleted": True, "session_id": doomed}
        assert client.get(f"/api/sessions/{doomed}").status_code == 404
        assert client.get(f"/api/sessions/{doomed}/checkpoints").status_code == 404
        assert client.get(f"/api/jobs/{accepted['job_id']}").status_code == 404
        assert not artifact.exists()
        assert client.delete(f"/api/sessions/{doomed}").status_code == 404
        assert client.post("/api/queries", json={"question": "다시", "session_id": doomed}).status_code == 404
        assert detail(client, kept) == kept_before
        assert client.get(f"/api/jobs/{kept_accepted['job_id']}").status_code == 200
        assert [row["session_id"] for row in client.get("/api/sessions").json()["sessions"]] == [kept]
        with sqlite3.connect(settings.data_dir / "reportanchor.db") as conn:
            for table in ("conversation_turns", "workflow_checkpoints", "job_snapshots", "session_compactions"):
                assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE session_id = ?", (doomed,)).fetchone() == (0,)
    # The deleted session stays gone after a restart.
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(SessionOllama())), base_url=BASE) as client:
        assert client.get(f"/api/sessions/{doomed}").status_code == 404
        assert client.get(f"/api/jobs/{accepted['job_id']}").status_code == 404


def test_delete_session_conflicts_while_its_query_is_pending(settings):
    fake = SessionOllama()
    release = Event()

    def wait_for_release(request):
        assert release.wait(timeout=10)
        return fake(request)

    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(wait_for_release)), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        try:
            response = client.post("/api/queries", json={"question": FIRST_QUESTION, "session_id": session_id})
            assert response.status_code == 202, response.text
            conflict = client.delete(f"/api/sessions/{session_id}")
            assert conflict.status_code == 409
            assert "~" not in conflict.json()["detail"]
        finally:
            release.set()
        wait_job(client, response.json()["job_id"], timeout=10)
        assert len(detail(client, session_id)["turns"]) == 1
        assert client.delete(f"/api/sessions/{session_id}").status_code == 200


@pytest.mark.parametrize("tool", ["T-04", "T-02"])
def test_session_tool_rewritten_to_t01_records_final_route(settings, monkeypatch, tool):
    """#82: T-04/T-02 with nothing to check answer through T-01, and the session records T-01."""
    fake = SessionOllama()
    fake.n10 = {"route": tool, "summary_scope": "none", "chat_reply": None, "reason": "문서 질문"}
    if tool == "T-02":
        original = fake.reply

        def no_criterion(value):
            for item in value.get("items", []) if isinstance(value, dict) else []:
                item.update(status="needs_clarification", operator=None, reason="기준 없음", conditions=[])
            return original(value)
        monkeypatch.setattr(fake, "reply", no_criterion)
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        _, job = query(client, "2024년 경상운영비는 얼마인가?", session_id=session_id, document_ids=[document_id])
        assert job["result"]["route"] == "T-01"
        turn, = detail(client, session_id)["turns"]
        assert turn["route"] == "T-01"
        routes = [cp for cp in list_checkpoints(client, session_id)[::-1] if cp["step_name"] == "N-10"]
        assert routes[0]["state"]["route"] == tool
        assert routes[-1]["state"] | {} == routes[-1]["state"]
        assert (routes[-1]["state"]["route"], routes[-1]["state"]["executed_tool"]) == ("T-01", "T-01")
        assert routes[-1]["state"]["ai_route"] == tool
        assert routes[-1]["state"]["guard"] == ("no_statement" if tool == "T-04" else "no_criterion")


def test_turns_beyond_routing_window_are_compacted_not_silently_dropped(settings):
    configured = replace(settings, context_turns=3)
    fake = SessionOllama()
    questions = [f"{index}번째 이야기를 해 볼까요?" for index in range(1, 13)]
    with TestClient(create_app(configured, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        for question in questions:
            query(client, question, session_id=session_id)
        saved = detail(client, session_id)
        # Raw turns stay untouched; the window keeps 3 earlier turns verbatim and folds the rest.
        assert [turn["question"] for turn in saved["turns"]] == questions
        compaction = saved["compaction"]
        assert compaction["trigger_reason"] == "auto_window"
        assert compaction["through_seq"] == len(questions) - 1 - configured.context_turns
        assert saved["compaction_count"] == compaction["through_seq"]
        memo = json.dumps([compaction["summary_text"], compaction["handoff_items"]], ensure_ascii=False)
        assert questions[0][:6] in memo
        messages = fake.calls[-1]["body"]["messages"]
        assert GROUNDING_NOTICE in messages[0]["content"]
        history = [message["content"] for message in messages[1:-1] if message["role"] == "user"]
        assert history == questions[-4:-1]
        assert questions[-1] in messages[-1]["content"]


def test_document_answer_reports_bm25_fallback_when_hybrid_embedding_fails(settings, monkeypatch):
    from rag.retrieval import dense

    class Offline:
        model = settings.embed_model

        def embed(self, texts):
            raise dense.EmbeddingError("embedding offline")

    class Factory:  # Workspace builds its embedder through dense.OllamaEmbeddingClient(...).
        def __new__(cls, **kwargs):
            return Offline()

    monkeypatch.setattr(dense, "OllamaEmbeddingClient", Factory)
    configured = replace(settings, retrieval_mode="hybrid", reranker_mode="none")
    fake = SessionOllama()
    fake.n10 = {"route": "T-01", "summary_scope": "none", "chat_reply": None, "reason": "문서 질문"}
    with TestClient(create_app(configured, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        _, job = query(client, "2024년 경상운영비는 얼마인가?", session_id=session_id, document_ids=[document_id])
        assert job["result"]["route"] == "T-01" and job["result"]["thread_status"] != "error"
        assert "dense_fallback" in [notice["code"] for notice in job["result"]["answer"]["notices"]]
        turn, = detail(client, session_id)["turns"]
        assert "dense_fallback" in [notice["code"] for notice in turn["final_review"]["answer"]["notices"]]


def test_search_only_session_queries_never_compact_or_call_the_model(settings):
    configured = replace(settings, context_turns=3)
    fake = SessionOllama()
    with TestClient(create_app(configured, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        before = len(fake.calls)
        for index in range(12):
            _, job = query(client, f"경상운영비 {index}", mode="search", session_id=session_id, document_ids=[document_id])
            assert job["status"] == "completed"
        assert fake.calls[before:] == [] and fake.compaction_requests == []
        assert detail(client, session_id)["compaction"] is None


@pytest.mark.parametrize("context_chars", [1, 120, 400, 1200])
def test_routing_window_never_leaves_a_gap_between_memo_and_recent_turns(settings, context_chars):
    configured = replace(settings, context_turns=8, context_chars=context_chars)
    fake = SessionOllama()
    questions = [f"{index}번째로 긴 이야기를 이어서 해 볼까요? " * 3 for index in range(1, 11)]
    with TestClient(create_app(configured, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        session_id = session(client)["session_id"]
        for question in questions:
            query(client, question, session_id=session_id)
            compaction = detail(client, session_id)["compaction"]
            through = compaction["through_seq"] if compaction else 0
            messages = fake.calls[-1]["body"]["messages"]
            history = [message["content"] for message in messages[1:-1] if message["role"] == "user"]
            asked = questions[:questions.index(question)]
            # Every earlier turn is either folded into the memo or sent verbatim, with no gap.
            assert history == asked[through:], (context_chars, question[:4], through)
            if through:  # The memo sent to N-10 is the latest one, covering the last folded turn.
                assert asked[through - 1].strip() in messages[0]["content"]


def test_unresolved_followup_after_t04_rewrite_records_clarification_route(settings):
    fake = SessionOllama()
    fake.n10 = {"route": "T-04", "summary_scope": "none", "chat_reply": None, "reason": "주장 검증"}
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        document_id = upload_document(client)["document_id"]
        session_id = session(client, document_ids=[document_id])["session_id"]
        _, job = query(client, "그럼 2025년은?", session_id=session_id, document_ids=[document_id])
        assert job["result"]["route"] == "needs_clarification"
        turn, = detail(client, session_id)["turns"]
        final = [cp for cp in list_checkpoints(client, session_id)[::-1] if cp["step_name"] == "N-10"][-1]
        assert final["state"]["route"] == turn["route"] == "needs_clarification"
