"""테스트용 모의 Ollama(`httpx.MockTransport` 핸들러)와 합성 PDF.

앱의 모든 모델 호출(N-10 라우터 + rag 엔진 N-04·N-03·N-05·N-06·N-07·T-03 후보 선택)은
`ModelManager` → httpx를 거치므로 이 핸들러 하나로 실제 서버 없이 응답을 만든다.
엔진 노드는 마지막 user 메시지의 JSON 키로 구분한다.
"""

from __future__ import annotations

import json
import time

import httpx
import pymupdf
from fastapi.testclient import TestClient

BASE = "http://127.0.0.1:8765"
API_KEY = "test-secret-key-should-never-leak"
N10_T01 = {"route": "T-01", "chat_reply": None, "reason": "문서 질문"}
SUPPORTED_CLAIM = "2024년 경상운영비는 4,532백만원이다."
PAGES = (
    "2024년 경상운영비 (본예산, 기관 전체 합계) 4,532백만원",
    "2025년 경상운영비 (본예산, 기관 전체 합계) 4,566백만원",
    "정책 사업 계획 및 지침",
    "독립 항목 및 추진 전략",
)


def make_pdf(pages: tuple[str, ...] = PAGES) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 100), text, fontname="korea", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def wait_job(client: TestClient, job_id: str, timeout: float = 120) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job timeout: {job_id}")


def run_query(client: TestClient, **body) -> dict:
    r = client.post("/api/queries", json=body)
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "completed", job
    assert job["kind"] == "query"
    return job["result"]


def node_kind(body: dict) -> str:
    """요청 본문으로 어느 노드의 호출인지 판별한다."""
    system, user = body["messages"][0]["content"], body["messages"][-1]["content"]
    if "N-10" in system:
        return "N-10"
    if system.startswith("You extract a comparison spec"):
        return "N-07"
    try:
        payload = json.loads(user)
    except ValueError:
        return "unknown"
    if isinstance(payload, list):
        return "T-05-map"  # 절별 행 목록(GroundedSummaryWriter Map)
    if "statements" in payload:
        return "T-04-decompose"
    if "passages" in payload and "focus_text" in payload:
        return "T-04-extract"  # 문서 쪽에서 주장 추출(document_claims)
    if isinstance(payload.get("claims"), list) and "unconfirmed_pages" in payload:
        return "T-05-reduce"
    if isinstance(payload.get("claims"), list) and all("claim_id" in row for row in payload["claims"]) \
            and "evidence" not in payload:
        return "N-03"  # 2-4건 묶음 판정
    if "criteria" in payload:
        return "N-05"
    if "criterion" in payload:
        return "N-06"
    if "claim" in payload:
        return "N-03"
    if "targets" in payload:
        return "T-03-pick"
    if "revision_targets" in payload:
        return "N-04-revision"
    if "evidence" in payload:
        return "N-04"
    return "unknown"


class FakeOllama:
    """테스트마다 속성을 바꿔 응답을 조정한다. `reset()`으로 기본값에 돌린다."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reset()

    def reset(self) -> None:
        self.n10: dict | str = N10_T01
        # N-04 주장: (문장, 첫 근거 인용 여부). 미응답 항목은 모델 자유 문장이다.
        self.claims: list[tuple[str, bool]] = [(SUPPORTED_CLAIM, True)]
        self.unanswered: list[str] = []
        # N-03 판정: 주장 문장 또는 claim_id → (verdict, reason). 값이 int면 그 HTTP 상태로 실패한다.
        self.verdicts: dict[str, tuple[str, str] | int] = {}
        self.criterion_verdict = "met"
        self.criterion_claim = "2025년 경상운영비는 4,566백만원이다."
        self.status: dict[str, int] = {}  # 노드별 강제 HTTP 상태(예: {"N-04": 429})
        self.atoms: dict[str, list[str]] = {}  # T-04 분해: 입력 문장 → 원자 문장들

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        kind = node_kind(body)
        self.calls.append({"url": str(request.url), "headers": dict(request.headers), "body": body, "kind": kind})
        if kind in self.status:
            return httpx.Response(self.status[kind], text="slow down")
        payload = None if kind in ("N-10", "N-07") else json.loads(body["messages"][-1]["content"])
        if kind == "N-10":
            return self.reply(self.n10 if isinstance(self.n10, str) else json.dumps(self.n10, ensure_ascii=False))
        if kind == "N-07":
            question = body["messages"][-1]["content"]
            phrase = next((word for word in ("차액", "차이") if word in question), None)  # 질문에 실제로 있는 구절만 인용
            ops = [{"type": "difference", "quote": phrase}] if phrase else []
            return self.reply({"metric": "경상운영비", "document_mentions": [], "constraints": [],
                               "operations": ops, "unsupported": []})
        if kind == "N-05":
            return self.reply({"items": [
                {"input_index": c["input_index"], "status": "structured", "operator": "all", "reason": None,
                 "conditions": [{"text": c["original_text"], "source_quote": c["original_text"]}]}
                for c in payload["criteria"]]})
        if kind == "N-06":
            quote_ids = [q["quote_id"] for e in payload["evidence"] for q in e["passages"]]
            return self.reply({"conditions": [
                {"condition_id": c["condition_id"], "verdict": self.criterion_verdict,
                 "claim_text": self.criterion_claim, "reason": "모의 판정", "quote_ids": quote_ids[:1]}
                for c in payload["criterion"]["conditions"]]})
        if kind == "T-04-decompose":
            # 기본값: 문장마다 원자 하나(분해 없음). atoms로 문장별 원자 문장을 바꾼다.
            return self.reply({"atoms": [{"statement_id": row["statement_id"], "claim_text": text, "kind": "fact"}
                                         for row in payload["statements"]
                                         for text in self.atoms.get(row["text"], [row["text"]])]})
        if kind == "T-04-extract":
            return self.reply({"claims": [{"claim_text": row["text"], "origin_refs": [row["ref"]], "kind": "fact"}
                                          for row in payload["passages"][:2]]})
        if kind == "T-05-map":
            # 절 요약 스키마는 호출당 주장 3개까지다.
            return self.reply({"claims": [{"claim_text": text, "evidence_refs": [ref]}
                                          for row in payload for ref, text in list(row["passages"].items())[:1]][:3]})
        if kind == "T-05-reduce":
            return self.reply({"sentences": [{"text": claim["claim_text"], "parent_claim_ids": [claim["claim_id"]]}
                                             for claim in payload["claims"][:3]]})
        if kind == "N-03" and "claims" in payload:
            checks = []
            for claim in payload["claims"]:
                verdict = self.verdicts.get(claim["claim_id"], self.verdicts.get(claim["claim_text"],
                                                                                 ("supported", "근거 대조 결과")))
                if isinstance(verdict, int):
                    return httpx.Response(verdict, text="server error")
                checks.append({"claim_id": claim["claim_id"], "verdict": verdict[0], "reason": verdict[1]})
            return self.reply({"checks": checks})
        if kind == "N-03":
            claim = payload["claim"]
            verdict = self.verdicts.get(claim["claim_id"], self.verdicts.get(claim["claim_text"],
                                                                             ("supported", "근거 대조 결과")))
            if isinstance(verdict, int):
                return httpx.Response(verdict, text="server error")
            return self.reply({"claim_id": claim["claim_id"], "verdict": verdict[0], "reason": verdict[1]})
        if kind == "T-03-pick":
            picks = []
            for target in payload["targets"]:
                first = next(iter(target["candidates"]), None)
                picks.append({"target_id": target["target_id"],
                              "candidate_id": first["candidate_id"] if first else None,
                              "raw_value_text": first["raw_value_text"] if first else None})
            return self.reply({"targets": picks})
        if kind == "N-04-revision":
            return self.reply({"claims": [], "unanswered_items": []})
        if kind == "N-04":
            first = payload["evidence"][0]["chunk_id"]
            return self.reply({"claims": [{"claim_text": text, "evidence_refs": [first] if cited else []}
                                          for text, cited in self.claims],
                               "unanswered_items": self.unanswered})
        return httpx.Response(400, json={"error": "unexpected"})

    @staticmethod
    def reply(content: dict | str) -> httpx.Response:
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        # ensure_ascii 직렬화: 짝 없는 서로게이트도 JSON 이스케이프(\ud800)로 전송된다.
        return httpx.Response(200, content=json.dumps({"message": {"role": "assistant", "content": text}}).encode("ascii"))

    def kinds(self, start: int = 0) -> list[str]:
        return [call["kind"] for call in self.calls[start:]]
