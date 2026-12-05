"""통합 테스트: 합성 PDF → 업로드 → 잡 폴링 → 페이지 PNG·하이라이트 → BM25 검색 → 모의 Ollama QA.

실제 Ollama 서버에는 연결하지 않는다(httpx.MockTransport).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.llm import normalize_origin

BASE = "http://127.0.0.1:8765"
API_KEY = "test-secret-key-should-never-leak"
CONTRA = "CONTRADICTED_MARKER"
N10_T01 = {"route": "T-01", "chat_reply": None, "reason": "문서 질문"}


class FakeOllama:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.n10: dict | str = N10_T01  # N-10 라우팅 응답(테스트마다 바꿔 끼움)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        if "N-10" in system:
            text = self.n10 if isinstance(self.n10, str) else json.dumps(self.n10, ensure_ascii=False)
        elif "N-04" in system:
            ids = re.findall(r'chunk_id="(chk_[0-9a-f]+_\d+)"', user)
            first = ids[0]
            content = {"claims": [
                {"claim_text": "2024년 경상운영비는 4,532백만원이다.", "evidence_refs": [first]},
                {"claim_text": f"2024년 경상운영비는 9,999백만원이다. {CONTRA}", "evidence_refs": [first]},
                {"claim_text": "출처 없는 주장이다.", "evidence_refs": ["chk_fake_99999"]},
            ]}
            # Cloud는 format 미지원 → 코드 블록으로 감싼 응답도 처리되는지 확인
            text = "```json\n" + json.dumps(content, ensure_ascii=False) + "\n```"
        elif "N-03" in system:
            checks = []
            for cid, claim in re.findall(r"claim_id: (claim_\d+)\n주장: (.*)", user):
                verdict = "contradicted" if "9,999" in claim else "supported"
                checks.append({"claim_id": cid, "verdict": verdict, "reason": "근거 대조 결과"})
            text = json.dumps({"checks": checks}, ensure_ascii=False)
        else:
            return httpx.Response(400, json={"error": "unexpected"})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})


def make_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 80), "2024 예산 개요", fontname="korea", fontsize=14)
    p1.insert_text((72, 200), "2024년 경상운영비는 4,532백만원이다.", fontname="korea", fontsize=11)
    p1.insert_text((72, 400), "Operating budget details are listed in the appendix table.", fontsize=11)
    p2 = doc.new_page()
    p2.insert_text((72, 200), "2025년 경상운영비는 4,566백만원이다.", fontname="korea", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def wait_job(client: TestClient, job_id: str, timeout: float = 120) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "error"):
            return job
        time.sleep(0.2)
    raise AssertionError(f"job timeout: {job_id}")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ra")
    fake = FakeOllama()
    settings = Settings(data_dir=tmp / "data", frontend_dist=tmp / "no-dist", port=8765, api_key=API_KEY,
                        autodetect_model=False)
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake))
    with TestClient(app, base_url=BASE) as client:
        pdf = make_pdf()
        r = client.post("/api/documents/upload", files={"file": ("budget-report.pdf", pdf, "application/pdf")})
        assert r.status_code == 202, r.text
        job = wait_job(client, r.json()["job_id"])
        assert job["status"] == "completed", job
        yield {"client": client, "fake": fake, "settings": settings, "pdf": pdf, "doc_id": job["result"]["document_id"]}


def run_query(client: TestClient, **body) -> dict:
    r = client.post("/api/queries", json=body)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "completed", job
    assert job["kind"] == "query"
    return job["result"]


# ---------------------------------------------------------------- 업로드·문서
def test_health_and_documents(env):
    c = env["client"]
    h = c.get("/api/health").json()
    assert h["ok"] is True and h["version"] == "0.1.0" and h["model_configured"] is False
    listing = c.get("/api/documents").json()
    assert listing["model"]["api_key_configured"] is True
    assert API_KEY not in json.dumps(listing)
    doc = next(d for d in listing["documents"] if d["document_id"] == env["doc_id"])
    assert doc["title"] == "budget-report" and doc["page_count"] == 2 and doc["chunk_count"] >= 3
    assert doc["active"] is True and doc["document_version"].startswith("sha256-")
    detail = c.get(f"/api/documents/{env['doc_id']}").json()
    assert detail["block_count"] >= 4 and detail["pdf_available"] is True


def test_duplicate_upload_raw_body(env):
    c = env["client"]
    r = c.post("/api/documents/upload?filename=again.pdf", content=env["pdf"],
               headers={"Content-Type": "application/pdf"})
    assert r.status_code == 202
    body = r.json()
    assert body["duplicate"] is True and body["document_id"] == env["doc_id"]
    assert wait_job(c, body["job_id"])["status"] == "completed"
    assert len(c.get("/api/documents").json()["documents"]) == 1


def test_upload_rejects_non_pdf(env):
    c = env["client"]
    r = c.post("/api/documents/upload", files={"file": ("x.pdf", b"hello", "application/pdf")})
    assert r.status_code == 400
    r = c.post("/api/documents/upload", files={"file": ("x.txt", env["pdf"], "text/plain")})
    assert r.status_code == 400
    r = c.post("/api/documents/upload", content=b"%PDF-1.7", headers={"Content-Type": "text/plain"})
    assert r.status_code == 415


def test_patch_document_and_scope_check(env):
    c = env["client"]
    r = c.patch(f"/api/documents/{env['doc_id']}", json={"title": "예산 보고서", "active": False})
    assert r.status_code == 200 and r.json()["title"] == "예산 보고서" and r.json()["active"] is False
    r = c.post("/api/queries", json={"question": "경상운영비", "document_ids": [env["doc_id"]]})
    assert r.status_code == 400
    r = c.post("/api/queries", json={"question": "경상운영비", "document_ids": ["doc_unknown"]})
    assert r.status_code == 400
    r = c.patch(f"/api/documents/{env['doc_id']}", json={"active": True})
    assert r.json()["active"] is True


# ---------------------------------------------------------------- 원문 조회·렌더링
def test_search_chunk_and_page_highlight(env):
    c = env["client"]
    review = run_query(c, question="2024년 경상운영비", document_ids=[env["doc_id"]], mode="search")
    assert review["schema_version"] == "1.0" and review["mode"] == "search"
    assert review["thread_status"] == "complete" and review["status_label"] == "답변 완료"
    top = review["sources"][0]
    assert "4,532" in top["excerpt"] and top["pages"] == [1]
    assert review["sources"][0]["document_title"] == "예산 보고서"

    chunk = c.get(f"/api/documents/{env['doc_id']}/chunks/{top['chunk_id']}").json()
    assert chunk["pages"] == [1]
    ref = chunk["source_refs"][0]
    assert set(ref) == {"block_id", "page", "start_offset", "end_offset", "bbox"} and len(ref["bbox"]) == 4
    assert ref["start_offset"] == 0 and ref["end_offset"] > 0
    assert all(set(e) == {"block_id", "page", "start_offset", "end_offset"} for e in chunk["expanded_source_refs"])
    assert chunk["expanded_source_refs"], "고정 길이 앞뒤 확장이 있어야 함"
    assert "4,532" in chunk["context_text"]

    plain = c.get(f"/api/documents/{env['doc_id']}/pages/1?scale=1").content
    hl = c.get(f"/api/documents/{env['doc_id']}/pages/1?chunk_id={top['chunk_id']}&highlight=1&scale=1")
    assert hl.headers["content-type"] == "image/png" and hl.content.startswith(b"\x89PNG")
    assert plain.startswith(b"\x89PNG") and plain != hl.content
    off = c.get(f"/api/documents/{env['doc_id']}/pages/1?chunk_id={top['chunk_id']}&highlight=0&scale=1").content
    assert off == plain
    assert c.get(f"/api/documents/{env['doc_id']}/pages/9").status_code == 404


def test_page_text(env):
    c = env["client"]
    r = c.get(f"/api/documents/{env['doc_id']}/pages/1/text")
    assert r.status_code == 200
    body = r.json()
    assert body["document_id"] == env["doc_id"] and body["page"] == 1
    assert "2024 예산 개요\n\n2024년 경상운영비는 4,532백만원이다." in body["text"]
    assert "4,566" not in body["text"]  # 2쪽 내용은 섞이지 않음
    assert c.get(f"/api/documents/{env['doc_id']}/pages/2/text").json()["text"] == "2025년 경상운영비는 4,566백만원이다."
    assert c.get(f"/api/documents/{env['doc_id']}/pages/0/text").status_code == 404
    assert c.get(f"/api/documents/{env['doc_id']}/pages/3/text").status_code == 404
    assert c.get("/api/documents/doc_unknown/pages/1/text").status_code == 404


def test_search_no_hits(env):
    review = run_query(env["client"], question="qqqzzz", document_ids=[env["doc_id"]], mode="search")
    assert review["thread_status"] == "insufficient" and review["sources"] == []


# ---------------------------------------------------------------- QA
def test_qa_without_model_returns_error_with_sources(env):
    before = len(env["fake"].calls)
    review = run_query(env["client"], question="2024년 경상운영비는 얼마인가", document_ids=[env["doc_id"]])
    assert review["thread_status"] == "error" and review["status_label"] == "오류"
    assert review["sources"] and review["error_message"]
    assert len(env["fake"].calls) == before


def test_allowlist_blocks_unknown_hosts(env):
    c = env["client"]
    for bad in ("http://evil.example.com:11434", "http://127.0.0.1:11434@evil.example.com",
                "http://127.0.0.1:11435", "https://ollama.com/api/chat", "file:///etc/passwd"):
        r = c.post("/api/model", json={"provider": "local", "model": "m", "base_url": bad})
        assert r.status_code == 400, bad
    assert normalize_origin("HTTPS://Ollama.com:443/") == "https://ollama.com"


def test_qa_cloud_with_contradiction_removed(env):
    c = env["client"]
    r = c.post("/api/model", json={"provider": "cloud", "model": "deepseek-v4.1-flash"})
    assert r.status_code == 200, r.text
    assert r.json() == {"provider": "cloud", "base_url": "https://ollama.com", "model": "deepseek-v4.1-flash",
                        "enabled": True, "api_key_configured": True}
    assert c.get("/api/health").json()["ollama_mode"] == "cloud"

    before = len(env["fake"].calls)
    review = run_query(c, question="2024년 경상운영비는 얼마인가", document_ids=[env["doc_id"]], request_ref="req_test_1")
    calls = env["fake"].calls[before:]
    assert len(calls) == 3  # N-10 라우팅 1회 + N-04 초안 1회 + N-03 독립 검증 1회
    assert all(call["url"] == "https://ollama.com/api/chat" for call in calls)
    assert all(call["headers"]["authorization"] == f"Bearer {API_KEY}" for call in calls)
    assert all("format" not in call["body"] for call in calls)  # Cloud에는 format 필드를 보내지 않음
    assert all(call["body"]["think"] is False for call in calls)  # 사고 토큰 비활성화
    assert "N-10" in calls[0]["body"]["messages"][0]["content"]
    assert "4,532" not in json.dumps(calls[0]["body"], ensure_ascii=False)  # 라우터에는 문서 본문 비전달
    assert "N-04" not in calls[2]["body"]["messages"][0]["content"]  # 검증은 별도 세션

    assert review["request_ref"] == "req_test_1"
    assert review["thread_status"] == "partial" and review["status_label"] == "일부 확인"
    assert review["evidence_incomplete"] is True and review["evidence_notice"]
    assert [v["verdict"] for v in review["verified_claims"]] == ["supported"]
    assert "4,532" in review["summary_text"]
    verdicts = {u["verdict"]: u for u in review["unconfirmed_items"]}
    assert verdicts["contradicted"]["claim_text"] is None
    assert review["route"] == "T-01"
    assert verdicts["insufficient"]["evidence_refs"] == []
    dumped = json.dumps(review, ensure_ascii=False)
    assert CONTRA not in dumped and "9,999" not in dumped  # 모순 원문 서버측 제거
    assert review["sources"] and isinstance(review["elapsed_ms"], int)

    # 잡 조회 응답에도 남지 않아야 한다
    artifacts = list((env["settings"].artifact_dir).glob("*.json"))
    assert artifacts
    for p in artifacts:
        assert API_KEY not in p.read_text(encoding="utf-8")
    path = env["settings"].artifact_dir / f"{review_job_id(env, 'req_test_1')}.json"
    raw = path.read_text(encoding="utf-8")
    assert CONTRA not in raw and "9,999" not in raw  # 아티팩트(N-04 초안·N-03 이유)에도 모순 원문 미보존
    art = json.loads(raw)
    assert [n["node_id"] for n in art["nodes"]] == ["N-10", "N-01", "N-02", "N-04", "N-03", "N-11"]
    assert art["n10"]["route"] == "T-01" and art["n10"]["executed_tool"] == "T-01"


def test_qa_zero_candidates_skips_model(env):
    for question in ("qqqzzz", "우주선 발사 일정"):  # 요약 의도가 없는 무관 질의는 폴백하지 않음
        before = len(env["fake"].calls)
        review = run_query(env["client"], question=question, document_ids=[env["doc_id"]])
        assert review["thread_status"] == "insufficient" and review["status_label"] == "근거 부족"
        assert len(env["fake"].calls) == before + 1  # N-10 라우팅만 호출, 근거 0건이면 N-04·N-03 생략


def test_qa_short_document_overview_fallback(env):
    c = env["client"]
    assert c.post("/api/model", json={"provider": "cloud", "model": "deepseek-v4.1-flash"}).status_code == 200
    question = "이 문서 핵심 내용을 요약해줘"
    search = run_query(c, question=question, document_ids=[env["doc_id"]], mode="search")
    assert search["thread_status"] == "insufficient" and search["sources"] == []  # BM25 0건, 검색 모드는 폴백 없음

    before = len(env["fake"].calls)
    review = run_query(c, question=question, document_ids=[env["doc_id"]], request_ref="req_overview")
    assert len(env["fake"].calls) - before == 3  # N-10 → 폴백 근거로 N-04 → N-03 진행
    assert review["thread_status"] in ("complete", "partial") and review["sources"]
    art = json.loads((env["settings"].artifact_dir / f"{review_job_id(env, 'req_overview')}.json")
                     .read_text(encoding="utf-8"))
    n01 = next(n for n in art["nodes"] if n["node_id"] == "N-01")
    assert n01["output"]["fallback"] == "short_document_overview"
    cands = n01["output"]["candidates"]
    assert cands and all(h["fallback"] is True and h["score"] == 0.0 and h["matched_terms"] == 0 for h in cands)
    assert [h["rank"] for h in cands] == list(range(1, len(cands) + 1))
    assert [n["node_id"] for n in art["nodes"]] == ["N-10", "N-01", "N-02", "N-04", "N-03", "N-11"]


def review_job_id(env, request_ref: str) -> str:
    for p in env["settings"].artifact_dir.glob("*.json"):
        if json.loads(p.read_text(encoding="utf-8")).get("request_ref") == request_ref:
            return p.stem
    raise AssertionError(request_ref)


def test_model_rate_limit_is_safe_error(env, monkeypatch):
    fake = env["fake"]
    original = FakeOllama.__call__
    def limited(self, req):  # N-10은 통과하고 답변 단계(N-04)에서 429
        if "N-10" in json.loads(req.content)["messages"][0]["content"]:
            return original(self, req)
        return httpx.Response(429, headers={"Retry-After": "3"}, text="slow down")

    monkeypatch.setattr(FakeOllama, "__call__", limited)
    try:
        review = run_query(env["client"], question="2024년 경상운영비", document_ids=[env["doc_id"]])
    finally:
        monkeypatch.setattr(FakeOllama, "__call__", original)
    assert fake is env["fake"]
    assert review["thread_status"] == "error" and "slow down" not in json.dumps(review)
    assert review["sources"]  # AI 장애에도 로컬 검색 원문은 제공


# ---------------------------------------------------------------- 로컬 보안
def test_host_and_origin_guard(env):
    c = env["client"]
    assert c.get("/api/health", headers={"host": "evil.example.com"}).status_code == 403
    assert c.get("/api/health", headers={"origin": "http://evil.example.com"}).status_code == 403
    assert c.get("/api/health", headers={"origin": "http://localhost:5173"}).status_code == 200
    assert c.get("/api/health", headers={"origin": "http://127.0.0.1:4173"}).status_code == 200
    assert c.get("/api/health", headers={"origin": "http://127.0.0.1:4174"}).status_code == 403
    assert c.get("/api/health", headers={"origin": "http://127.0.0.1:8765"}).status_code == 200


def test_spa_fallback(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>RA</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=dist, autodetect_model=False)
    with TestClient(create_app(settings), base_url=BASE) as c:
        assert "RA" in c.get("/").text
        assert "RA" in c.get("/workspace/doc_1").text
        assert c.get("/assets/app.js").text == "console.log(1)"
        assert c.get("/api/nothing").status_code == 404
        assert c.get("/api/health").json()["ok"] is True


# ---------------------------------------------------------------- 성능·파싱 보강
def _mock_manager(tmp_path, handler, **settings_kw):
    from reportanchor.llm import ModelConfig, ModelManager
    from reportanchor.store import Store

    tmp_path.mkdir(parents=True, exist_ok=True)
    store = Store(tmp_path / "m.db")
    store.init()
    settings = Settings(data_dir=tmp_path, autodetect_model=False, **settings_kw)
    mgr = ModelManager(settings, store, transport=httpx.MockTransport(handler))
    return mgr, ModelConfig("local", "http://127.0.0.1:11434", "old-model")


def test_think_false_and_retry_without_think(tmp_path):
    from reportanchor.llm import ModelError

    bodies: list[dict] = []

    def rejects_think(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": 'json: unknown field "Think"'})
        return httpx.Response(200, json={"message": {"content": "{\"ok\": true}"}})

    mgr, cfg = _mock_manager(tmp_path, rejects_think)
    assert mgr.chat_json([{"role": "user", "content": "hi"}], cfg=cfg) == {"ok": True}
    assert len(bodies) == 2 and bodies[0]["think"] is False and "think" not in bodies[1]
    assert bodies[0]["format"] == "json" and bodies[1]["format"] == "json"

    # think와 무관한 400은 재시도하지 않는다
    bodies.clear()
    mgr2, cfg2 = _mock_manager(tmp_path / "b", lambda req: (bodies.append(json.loads(req.content)),
                                                             httpx.Response(400, json={"error": "model not found"}))[1])
    with pytest.raises(ModelError) as err:
        mgr2.chat([{"role": "user", "content": "hi"}], cfg=cfg2)
    assert err.value.code == "http_error" and len(bodies) == 1

    # REPORTANCHOR_OLLAMA_THINK=1이면 think 필드를 보내지 않는다
    bodies.clear()
    ok = lambda req: (bodies.append(json.loads(req.content)), httpx.Response(200, json={"message": {"content": "x"}}))[1]
    mgr3, cfg3 = _mock_manager(tmp_path / "c", ok, llm_think=True)
    mgr3.chat([{"role": "user", "content": "hi"}], cfg=cfg3)
    assert "think" not in bodies[0]


def test_think_env_flag(monkeypatch):
    for value, expected in (("1", True), ("true", True), ("TRUE", True), ("0", False), ("", False), ("yes", False)):
        monkeypatch.setenv("REPORTANCHOR_OLLAMA_THINK", value)
        assert Settings.from_env().llm_think is expected
    monkeypatch.delenv("REPORTANCHOR_OLLAMA_THINK")
    assert Settings.from_env().llm_think is False


def test_n03_prompt_dedupes_evidence():
    from reportanchor.workflow import build_n03_messages

    ev = {"chunk_id": "chk_a_00001", "document_id": "doc_1", "pages": [1], "context_text": "경상운영비 4,532백만원"}
    ev2 = {"chunk_id": "chk_a_00002", "document_id": "doc_1", "pages": [2], "context_text": "시설비 1,200백만원"}
    claims = [
        {"claim_id": "claim_001", "claim_text": "경상운영비는 4,532백만원이다.", "evidence_refs": ["chk_a_00001"]},
        {"claim_id": "claim_002", "claim_text": "두 항목이 있다.", "evidence_refs": ["chk_a_00001", "chk_a_00002"]},
    ]
    msgs = build_n03_messages(claims, {e["chunk_id"]: e for e in (ev, ev2)}, {"doc_1": "보고서"})
    user = msgs[1]["content"]
    assert user.count('<evidence chunk_id="chk_a_00001"') == 1 and user.count('<evidence chunk_id="chk_a_00002"') == 1
    assert user.count("경상운영비 4,532백만원") == 1
    head, tail = user.split("판정할 주장:\n")
    assert "근거 원문:\n" in head and "<evidence" not in tail
    assert "claim_id: claim_002\n주장: 두 항목이 있다.\n인용 근거: chk_a_00001, chk_a_00002" in tail
    assert "N-04" not in msgs[0]["content"]


def make_table_pdf(path: Path) -> None:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 80), "부서별 예산 현황", fontname="korea", fontsize=14)
    rows = [["구분", "2024년", "2025년"], ["경상운영비", "4,532", "4,566"], ["시설비", "1,200", "1|350"]]
    x0, y0, cw, rh = 72, 120, 150, 30
    for r in range(len(rows) + 1):
        p.draw_line((x0, y0 + r * rh), (x0 + cw * 3, y0 + r * rh), color=(0, 0, 0), width=1)
    for col in range(4):
        p.draw_line((x0 + col * cw, y0), (x0 + col * cw, y0 + rh * len(rows)), color=(0, 0, 0), width=1)
    for r, row in enumerate(rows):
        for col, v in enumerate(row):
            p.insert_text((x0 + col * cw + 8, y0 + r * rh + 20), v, fontname="korea", fontsize=11)
    p.insert_text((72, 260), "표 아래 설명 문단입니다.", fontname="korea", fontsize=11)
    doc.save(str(path))
    doc.close()


def test_parse_pdf_extracts_markdown_table(tmp_path):
    from reportanchor.parsing import parse_pdf

    pdf = tmp_path / "table.pdf"
    make_table_pdf(pdf)
    parsed = parse_pdf(str(pdf))
    blocks = parsed["blocks"]
    tables = [b for b in blocks if b.get("is_table")]
    assert len(tables) == 1
    md = tables[0]["raw_content"]
    assert md.splitlines()[:2] == ["| 구분 | 2024년 | 2025년 |", "| --- | --- | --- |"]
    assert "| 경상운영비 | 4,532 | 4,566 |" in md and "| 시설비 | 1,200 | 1\\|350 |" in md
    assert all(isinstance(v, float) for v in tables[0]["bbox"]) and len(tables[0]["bbox"]) == 4
    # 표 안 평문 블록은 중복 제거, 표 밖 문단은 유지, 위→아래 순서로 seq 부여
    plain = [b["raw_content"] for b in blocks if not b.get("is_table")]
    assert plain == ["부서별 예산 현황", "표 아래 설명 문단입니다."]
    assert [b["seq"] for b in blocks] == [0, 1, 2] and blocks[1] is tables[0]
    assert sum("4,532" in b["raw_content"] for b in blocks) == 1
    # 표는 단독 청크
    assert [ch["text"] for ch in parsed["chunks"]] == ["부서별 예산 현황", md, "표 아래 설명 문단입니다."]


def test_long_table_chunk_keeps_header():
    from reportanchor.parsing import MAX_TABLE_CHUNK_CHARS, chunk_blocks, table_to_markdown

    rows = [["항목", "금액"]]
    rows += [[f"세부 항목 {i:03d} 운영 경비", f"{i * 37:,}"] for i in range(200)]
    rows.insert(5, ["", " \n "])  # 완전히 빈 행은 제거
    md = table_to_markdown(rows)
    assert md and "|  |  |" not in md and len(md) > MAX_TABLE_CHUNK_CHARS
    header = "| 항목 | 금액 |\n| --- | --- |\n"
    blocks = [{"seq": 0, "page": 1, "raw_content": "앞 문단", "bbox": [0, 0, 1, 1]},
              {"seq": 1, "page": 1, "raw_content": md, "bbox": [0, 0, 1, 1], "is_table": True}]
    chunks = chunk_blocks(blocks)
    assert chunks[0]["text"] == "앞 문단"
    table_chunks = chunks[1:]
    assert len(table_chunks) >= 2
    for ch in table_chunks:
        assert ch["text"].startswith(header) and len(ch["text"]) <= MAX_TABLE_CHUNK_CHARS
        assert all(line.startswith("| ") and line.endswith(" |") for line in ch["text"].split("\n"))
    # 모든 데이터 행이 정확히 한 번씩 포함된다
    data = [ln for ch in table_chunks for ln in ch["text"].split("\n")[2:]]
    assert data == md.split("\n")[2:]
    assert table_to_markdown([["only"]]) is None and table_to_markdown([[None, ""]]) is None


def test_job_poll_access_filter():
    import logging

    from reportanchor.__main__ import JobPollAccessFilter

    f = JobPollAccessFilter()

    def rec(method: str, path: str, status: int) -> logging.LogRecord:
        return logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                                 ("127.0.0.1:5000", method, path, "1.1", status), None)

    assert f.filter(rec("GET", "/api/jobs/job_123", 200)) is False
    assert f.filter(rec("GET", "/api/jobs/job_123", 500)) is True
    assert f.filter(rec("GET", "/api/jobs/job_123", 404)) is True
    assert f.filter(rec("POST", "/api/queries", 202)) is True
    assert f.filter(rec("GET", "/api/documents", 200)) is True
    assert f.filter(logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, "plain", None, None)) is True


def test_fallback_tokenizer_matches_particles():
    from reportanchor import textproc

    doc = textproc._fallback("2024년 경상운영비는 4,532백만원이다. Operating Budget")
    query = textproc._fallback("경상운영비 4532")
    assert "4532" in doc and "operating" in doc
    assert all(t in doc for t in query if len(t) >= 2 and t != "경상운영비")


# ---------------------------------------------------------------- N-10 B안 (라우팅 + general_chat 1회 통합)
def n10_case(env, reply, question: str, document_ids: list[str], request_ref: str):
    c = env["client"]
    assert c.post("/api/model", json={"provider": "cloud", "model": "deepseek-v4.1-flash"}).status_code == 200
    env["fake"].n10 = reply
    before = len(env["fake"].calls)
    try:
        review = run_query(c, question=question, document_ids=document_ids, request_ref=request_ref)
    finally:
        env["fake"].n10 = N10_T01
    calls = env["fake"].calls[before:]
    art = json.loads((env["settings"].artifact_dir / f"{review_job_id(env, request_ref)}.json")
                     .read_text(encoding="utf-8"))
    return review, calls, art


def node_ids(art) -> list[str]:
    return [n["node_id"] for n in art["nodes"]]


def test_n10_general_chat_without_documents(env):
    reply = {"route": "general_chat", "chat_reply": "안녕하세요! PDF를 올리고 질문하면 근거와 함께 답해 드려요.",
             "reason": "인사"}
    review, calls, art = n10_case(env, reply, "안녕하세요", [], "req_n10_hello")
    assert len(calls) == 1 and "N-10" in calls[0]["body"]["messages"][0]["content"]
    assert '"selected_document_count": 0' in calls[0]["body"]["messages"][1]["content"]
    assert node_ids(art) == ["N-10", "N-11"]  # 검색·초안·검증 0회
    assert review["route"] == "general_chat" and review["thread_status"] == "complete"
    assert review["status_label"] == "대화" and review["summary_text"] == reply["chat_reply"]
    assert review["sources"] == [] and review["verified_claims"] == [] and review["unconfirmed_items"] == []
    assert review["evidence_incomplete"] is False and review["evidence_notice"] is None


def test_n10_guard_blocks_general_chat_for_document_question(env):
    fabricated = {"route": "general_chat", "chat_reply": "인건비는 12.5% 늘었습니다.", "reason": "잡담"}
    review, calls, art = n10_case(env, fabricated, "인건비는 몇 퍼센트 늘었어?", [env["doc_id"]], "req_n10_guard1")
    assert art["n10"]["ai_route"] == "general_chat" and art["n10"]["route"] == "T-01"
    assert art["n10"]["guard"] == "general_chat_blocked_document_signal"
    assert "N-01" in node_ids(art) and review["route"] == "T-01"  # 근거 검색 경로로 강제
    assert "12.5" not in json.dumps(review, ensure_ascii=False)  # 출처 없는 대화 답변 우회 불가
    assert review["status_label"] != "대화"

    review, calls, art = n10_case(env, fabricated, "2025년 경상운영비는 몇 퍼센트 늘었어?", [env["doc_id"]],
                                  "req_n10_guard2")
    assert len(calls) == 3 and node_ids(art) == ["N-10", "N-01", "N-02", "N-04", "N-03", "N-11"]
    assert review["sources"] and review["thread_status"] in ("complete", "partial")
    assert "12.5" not in json.dumps(review, ensure_ascii=False)


def test_n10_document_question_without_documents_needs_clarification(env):
    for reply, guard in ((N10_T01, "tool_without_document"),
                         ({"route": "general_chat", "chat_reply": "2025년 예산은 100억원입니다.", "reason": "x"},
                          "general_chat_blocked_no_document")):
        ref = f"req_n10_nodoc_{guard}"
        review, calls, art = n10_case(env, reply, "2025년 경상운영비는 얼마야?", [], ref)
        assert len(calls) == 1 and node_ids(art) == ["N-10", "N-11"]
        assert review["route"] == "needs_clarification" and review["thread_status"] == "clarification"
        assert review["summary_text"] == "질문할 문서를 먼저 추가하거나 선택해 주세요."
        assert review["sources"] == [] and review["evidence_incomplete"] is False
        assert art["n10"]["guard"] == guard and "100억" not in json.dumps(review, ensure_ascii=False)


def test_n10_unsupported_request_blocked_before_execution(env):
    reply = {"route": "unsupported_request", "chat_reply": None, "reason": "문서 수정 요청"}
    review, calls, art = n10_case(env, reply, "이 문서를 워드 파일로 직접 수정해서 저장해 줘", [env["doc_id"]],
                                  "req_n10_unsupported")
    assert len(calls) == 1 and node_ids(art) == ["N-10", "N-11"]
    assert review["route"] == "unsupported_request" and review["thread_status"] == "unsupported"
    assert review["status_label"] == "미지원" and review["summary_text"] and review["sources"] == []


def test_n10_bad_model_output_is_fail_closed_error(env):
    cases = ("분류할 수 없습니다", {"route": "T-09", "chat_reply": None},
             {"route": "general_chat", "chat_reply": None, "reason": "인사"})
    for n, reply in enumerate(cases):
        review, calls, art = n10_case(env, reply, "안녕하세요", [env["doc_id"]], f"req_n10_bad_{n}")
        assert len(calls) == 1 and node_ids(art) == ["N-10", "N-11"]  # 검색·초안 미실행
        assert art["nodes"][0]["status"] == "error" and art["n10"] is None
        assert review["thread_status"] == "error" and review["sources"] == [] and review["error_message"]
        assert "분류할 수 없습니다" not in json.dumps(review, ensure_ascii=False)


def test_n10_general_chat_with_documents(env):
    reply = {"route": "general_chat", "chat_reply": "천만에요. 더 궁금한 점이 있으면 물어보세요.", "reason": "감사"}
    review, calls, art = n10_case(env, reply, "고마워요", [env["doc_id"]], "req_n10_thanks")
    assert len(calls) == 1 and node_ids(art) == ["N-10", "N-11"]
    assert review["route"] == "general_chat" and review["summary_text"] == reply["chat_reply"]
    assert review["sources"] == [] and review["status_label"] == "대화"
    # 라우터에는 문서 제목 메타만 전달된다
    assert "예산 보고서" in calls[0]["body"]["messages"][1]["content"]


def test_n10_t02_routes_to_verified_t01(env):
    reply = {"route": "T-02", "chat_reply": None, "reason": "기준 검토"}
    review, calls, art = n10_case(env, reply, "2024년 경상운영비가 기준을 충족하는지 검토해 줘", [env["doc_id"]],
                                  "req_n10_t02")
    assert art["n10"]["target_tool"] == "T-02" and art["n10"]["executed_tool"] == "T-01"
    assert len(calls) == 3 and node_ids(art) == ["N-10", "N-01", "N-02", "N-04", "N-03", "N-11"]
    assert review["route"] == "T-02" and review["sources"]


def test_n10_precheck_empty_question_and_search_scope(env):
    c = env["client"]
    before = len(env["fake"].calls)
    review = run_query(c, question="   ", document_ids=[], request_ref="req_n10_empty")
    assert len(env["fake"].calls) == before  # LLM 생략
    assert review["thread_status"] == "clarification" and review["route"] == "needs_clarification"
    art = json.loads((env["settings"].artifact_dir / f"{review_job_id(env, 'req_n10_empty')}.json")
                     .read_text(encoding="utf-8"))
    assert art["nodes"][0]["node_id"] == "N-10" and art["nodes"][0]["llm_called"] is False
    assert c.post("/api/queries", json={"question": "경상운영비", "document_ids": [], "mode": "search"}).status_code == 400
    assert c.post("/api/queries", json={"question": "  ", "document_ids": [env["doc_id"]], "mode": "search"}).status_code == 400


def test_n10_document_signal_is_generic():
    from pathlib import Path as _P

    from reportanchor import router

    for q in ("인건비는 몇 퍼센트 늘었어?", "2025년 예산", "전년 대비 차이", "기준을 충족해?", "3쪽 표 내용",
              "이 보고서 요약해줘", "What does page 2 say?"):
        assert router.has_document_signal(q), q
    for q in ("안녕하세요", "고마워요", "안녕하세요, 이 앱으로 뭘 할 수 있나요?", "사용법 알려줘", "대표님께 감사"):
        assert not router.has_document_signal(q), q
    src = _P(router.__file__).read_text(encoding="utf-8")
    assert "경상운영비" not in src and "인건비" not in src  # 문서·기관 특화 용어 하드코딩 금지
