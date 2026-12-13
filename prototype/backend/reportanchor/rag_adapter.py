"""FastAPI 앱 ↔ 루트 `rag` 엔진(`rag.web.workspace.Workspace`) 어댑터.

- Workspace가 문서·검색·PDF·질의를 실행하고, 앱 SQLite가 대화와 완료된 질의 잡을 보관한다.
- 질의 입구는 N-10(`router.py`)이 먼저 판단하고, 선택한 도구를 `Workspace.submit_task()`로 넘긴다.
- 엔진의 검증 직전 원본 상태는 `private_sink`로 받아 H-02(`<data_dir>/artifacts/h02/<job_id>.json`)에만 저장한다.
  공개 결과는 `public_view.project_*`가 화이트리스트 필드만 골라 만든다.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from . import router
from .config import Settings, is_cloud_model
from .llm import ModelConfig, ModelError, ModelManager
from .model_bridge import ManagedChatClient
from .store import now_iso

from rag.contracts import is_search_only, is_table_figure_layer
from rag.retrieval.bm25 import is_search_only_chunk
from rag.web.compaction import (build_active_context, compact_before, compact_session, estimate_tokens,
                                maybe_auto_compact)
from rag.web.comparison_context import followup_request, load_history
from rag.web.conversation import audit_evidence, evidence_question, is_followup, replace_question_year, year_followup
from rag.web.query_router import claim_request, is_plain_question, quoted_statement, route_question
from rag.web.workspace import Workspace
from scripts.run_rag_demo import Demo, SEARCH_ONLY_LABEL

from . import decision_support
from .public_view import (
    CHAT_STATUS_LABEL, PublicAnswer, build_review, comparison_choices, compose_text, merge_reviews, project_evidence_audit,
    project_search, project_t01, project_t02, project_t03, project_t04, project_t05,
)

logger = logging.getLogger(__name__)
MAX_RENDER_PX = 4096
HIGHLIGHT_RGB = (0x1F / 255, 0x6B / 255, 0x54 / 255)  # #1F6B54
LOCAL_NUM_CTX = 16384  # 엔진 OllamaClient 기본값과 같게 둔다(클라우드에는 보내지 않음)
MAX_ENGINE_TOP_K = 10
MAX_QUERY_JOBS = 64
NO_MODEL = "AI 모델이 설정되지 않아 답변을 생성할 수 없습니다. 검색 모드는 계속 사용할 수 있습니다."
NO_MODEL_NO_DOCUMENT = ("AI 모델이 설정되지 않아 답변을 생성할 수 없습니다. "
                        "문서를 선택하면 검색 모드는 사용할 수 있습니다.")
UNAVAILABLE_DOCUMENT = "선택한 문서 중 사용할 수 없는 문서가 있습니다."
UNEXPECTED_ERROR = "질문을 처리하지 못했습니다. 서버 실행 창을 확인하세요."
ENGINE_EXPIRED = "작업 결과가 만료되었습니다. 다시 질문해 주세요."
QUERY_INTERRUPTED = "서버가 종료되어 질문을 완료하지 못했습니다. 다시 질문해 주세요."
QUERY_SAVE_FAILED = "답변을 만들었지만 대화 기록에 저장하지 못했습니다. 다시 시도해 주세요."
FOLLOWUP_CLARIFY = "어떤 항목을 이어서 확인할까요? 확인할 대상과 연도를 함께 적어 주세요."
HANDOFF_CHAT_NOTICE = "문서의 수치와 사실은 문서 질문을 통해 확인해 주세요."
WINDOW_FOLD_ATTEMPTS = 4
DENSE_FALLBACK_NOTICE = "로컬 임베딩을 사용할 수 없어 단어 검색(BM25)으로 조회했습니다."
_QUERY_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_VERDICT_LABELS = {"met": "충족", "not_met": "미충족", "undetermined": "미확정", "supported": "지지",
                   "contradicted": "반박", "insufficient": "근거 부족", "error": "검증 오류"}


def jsonable(value: Any) -> Any:
    """엔진 상태(데이터클래스·Enum 포함)를 H-02 JSON으로 옮길 수 있게 바꾼다."""
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def redact(value: Any, secret: str | None) -> Any:
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, dict):
        return {key.replace(secret, "[REDACTED]"): redact(item, secret) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, secret) for item in value]
    return value


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _hash_messages(messages: list[dict[str, str]]) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()[:16]


def render_page_png(path: Path, page_no: int, scale: float, highlight_bboxes: list[list[float]]) -> bytes:
    """해당 페이지를 PNG로 렌더링한다. 하이라이트는 메모리 사본에만 그리고 원본 파일은 바꾸지 않는다."""
    import pymupdf

    with pymupdf.open(path) as doc:
        page = doc[page_no - 1]
        for bbox in highlight_bboxes:
            page.draw_rect(pymupdf.Rect(bbox) + (-2, -2, 2, 2), color=HIGHLIGHT_RGB, fill=HIGHLIGHT_RGB,
                           fill_opacity=0.18, stroke_opacity=0.85, width=0.8, overlay=True)
        longest = max(page.rect.width, page.rect.height) or 1
        eff = min(scale, MAX_RENDER_PX / longest)
        return page.get_pixmap(matrix=pymupdf.Matrix(eff, eff), alpha=False).tobytes("png")


REGION_MARGIN_PT = 6.0


def render_region_png(path: Path, page_no: int, bboxes: list[list[float]], scale: float) -> bytes:
    """인용한 블록들을 감싸는 영역만 잘라 PNG로 렌더링한다(이슈 #57). 하이라이트는 그리지 않는다."""
    import pymupdf

    with pymupdf.open(path) as doc:
        page = doc[page_no - 1]
        area = pymupdf.Rect(bboxes[0])
        for bbox in bboxes[1:]:
            area |= pymupdf.Rect(bbox)
        # 블록 좌표는 회전 전 페이지 기준이다. 잘라 낼 영역은 화면(회전 후) 좌표로 바꾼다.
        area = (area * page.rotation_matrix) + (-REGION_MARGIN_PT, -REGION_MARGIN_PT, REGION_MARGIN_PT, REGION_MARGIN_PT)
        area &= page.rect
        if area.is_empty:
            raise ValueError("잘라 낼 영역이 페이지 밖에 있습니다.")
        longest = max(area.width, area.height) or 1
        eff = min(scale, MAX_RENDER_PX / longest)
        return page.get_pixmap(matrix=pymupdf.Matrix(eff, eff), clip=area, alpha=False).tobytes("png")


def t01_question(question: str, history: list[dict[str, str]], lookup: str | None) -> str | None:
    """Turn an elliptical follow-up into a question the document engine can search."""
    if not is_followup(question):
        return question
    prior = []
    for turn in reversed(history):
        route = turn.get("route")
        if route in ("T-02", "T-03", "T-04", "search"):
            break
        if route == "T-01" or (route is None and router.has_document_signal(turn["question"])):
            prior.append(turn["question"])
    if year := year_followup(question):
        previous = next((item for item in prior if year_followup(item) is None), None)
        if previous:
            return replace_question_year(previous, year)
        return question if re.fullmatch(r"\d{4}\s*년(?:도)?", question.strip()) else None
    if prior and lookup:
        current_numbers = set(_QUERY_NUMBER.findall(question))
        allowed_numbers = current_numbers | set(_QUERY_NUMBER.findall(prior[0]))
        if current_numbers <= set(_QUERY_NUMBER.findall(lookup)) <= allowed_numbers:
            return lookup
    return question


def chunk_bboxes(demo: Any, chunk: dict[str, Any], page: int,
                 block_ids: list[str] | None = None, *, require_all: bool = False) -> list[list[float]]:
    """Use cited blocks when available, including verified adjacent blocks in this document."""
    if block_ids is None:
        block_ids = [span["block_id"] for span in chunk["source_spans"]]
    boxes = {}
    for block_id in dict.fromkeys(block_ids):
        locator = (demo.blocks.get(block_id) or {}).get("source_locator") or {}
        if locator.get("type") == "pdf_page_bbox" and locator.get("pdf_page") == page:
            box = list(locator["bbox"])
            boxes[tuple(box)] = box
        elif require_all:
            return []
    return list(boxes.values())


def _table_context(context: Any) -> dict[str, Any]:
    """청크에 포함된 셀의 표 머리글만 원문 순서로 모은다."""
    if not isinstance(context, dict):
        return {}

    result = {}
    for key, value in (("table_title", context.get("title") or context.get("table_title")),
                       ("unit", context.get("unit"))):
        if isinstance(value, str) and value.strip():
            result[key] = value.strip()

    cells = context.get("cells")
    for axis in ("row", "column"):
        key = f"{axis}_headers"
        headers = context.get(key)
        labels = list(headers) if isinstance(headers, list) else []
        if isinstance(cells, list):
            for cell in cells:
                if not isinstance(cell, dict):
                    continue
                path = cell.get(f"display_{axis}_header_path") or cell.get(f"{axis}_header_path")
                if isinstance(path, list):
                    labels.extend(path)
        distinct = dict.fromkeys(label.strip() for label in labels if isinstance(label, str) and label.strip())
        if distinct:
            result[key] = list(distinct)
    return result


def chunk_detail(demo: Any, chunk: dict[str, Any], document_id: str) -> dict[str, Any]:
    """프론트 `ChunkDetail`: 청크 원문과 블록 위치."""
    if is_search_only_chunk(chunk, demo.blocks):
        return {"chunk_id": chunk["chunk_id"], "document_id": document_id, "document_version": demo.version,
                "pages": chunk["pdf_pages"], "context_text": SEARCH_ONLY_LABEL + chunk["search_text"],
                "source_refs": [], "expanded_source_refs": [], "search_only": True}
    refs = []
    for span in chunk["source_spans"]:
        locator = demo.blocks[span["block_id"]]["source_locator"]
        refs.append({"block_id": span["block_id"], "page": span["pdf_page"], "start_offset": span["start_char"],
                     "end_offset": span["end_char"], "bbox": locator.get("bbox")})
    detail = {"chunk_id": chunk["chunk_id"], "document_id": document_id, "document_version": demo.version,
              "pages": chunk["pdf_pages"], "context_text": chunk["text"], "source_refs": refs,
              "expanded_source_refs": []}
    if context := _table_context(chunk.get("table_context")):
        detail["table_context"] = context
    return detail


def page_text(demo: Any, page: int) -> str:
    from rag.workflows.document_summary import include_table_figure_block

    blocks = [block for block in demo.page_blocks.get((demo.doc_id, demo.version, page), [])
              if not is_search_only(block)]
    has_native_text = any(block["text"].strip() and not block.get("review_required")
                          for block in blocks if not is_table_figure_layer(block))
    return "\n\n".join(block["text"] for block in blocks
                       if not is_table_figure_layer(block)
                       or include_table_figure_block(block, has_native_text=has_native_text))


def document_item(row: dict[str, Any]) -> dict[str, Any]:
    """Workspace 자료함 행 → 프론트 `DocumentItem`."""
    return {"document_id": row["id"], "document_version": row["version"], "title": row["title"],
            "active": row["active"], "page_count": row["page_count"], "chunk_count": row["chunk_count"],
            "block_count": row.get("block_count"), "created_at": row.get("created_at"),
            "extractor": row.get("extractor") or "pymupdf", "ocr_pages": row.get("ocr_pages") or [],
            "ocr_unavailable_pages": row.get("ocr_unavailable_pages") or [],
            "extraction_notice": row.get("extraction_notice"),
            **{field: row[field] for field in ("table_count", "figure_count", "vlm") if field in row}}


def _whole_summary_request(question: str) -> bool:
    """모델 없이도 '문서 전체 요약'이라고 확신할 수 있는 요청. 장·절·쪽을 한정한 요약은 제외한다."""
    scope = router.summary_scope(question)
    if scope in ("none", "partial"):
        return False
    if scope == "whole":
        return True
    try:
        return route_question(question)[0] == "summary"
    except ValueError:
        return False


def _answer_text(review: dict[str, Any]) -> str:
    blocks = []
    for block in (review.get("answer") or {}).get("blocks", []):
        block_type = block["type"]
        if block_type == "paragraph":
            lines = [" ".join(segment["text"].strip() for segment in block["segments"])]
        elif block_type == "comparison":
            lines = [" ".join(segment["text"].strip() for segment in block["sentence"])]
            if formula := block.get("formula"):
                lines.extend(formula[key] for key in ("display", "detail", "baseline_note"))
        elif block_type in ("checklist", "claim_verdicts"):
            lines = [block["summary"]] if block_type == "checklist" else []
            label_key = "label" if block_type == "checklist" else "statement"
            for item in block["items"]:
                lines.extend((f'{item[label_key]} ({_VERDICT_LABELS[item["verdict"]]})', item["detail"]))
        else:  # document_summary
            lines = [block["title"]]
            for section in block["sections"]:
                lines.extend([section["heading"], *(passage["text"] for passage in section["passages"])])
        if text := "\n".join(line for line in lines if line and line.strip()):
            blocks.append(text)
    return "\n\n".join(blocks) or review["summary_text"]


class RagAdapter:
    def __init__(self, settings: Settings, models: ModelManager):
        self.settings = settings
        self.models = models
        self.sessions = models.store.sessions
        vlm_args = ["--run-ocr"]
        if settings.pdf_extractor == "vlm" and settings.vlm_model:
            if is_cloud_model(settings.vlm_model):
                raise ValueError("REPORTANCHOR_VLM_MODEL에 로컬 모델을 지정하세요.")
            vlm_args += ["--run-vlm", "--model", settings.vlm_model]
        pdf_python = settings.vlm_python if settings.pdf_extractor in ("vlm", "table-figure") else None
        retrieval_mode = settings.retrieval_mode
        embedder = reranker = None
        self.retrieval_fallback_reason = None
        if retrieval_mode != "bm25":
            from rag.retrieval.dense import LocalOnlyError, OllamaEmbeddingClient
            from rag.retrieval.reranker import build_reranker

            try:
                embedder = OllamaEmbeddingClient(base_url=settings.embed_base_url, model=settings.embed_model,
                    timeout=settings.embed_timeout, allow_nonlocal=settings.embed_allow_nonlocal)
                reranker = build_reranker(settings.reranker_mode, model=settings.reranker_model,
                    base_url=settings.embed_base_url, timeout=settings.rerank_timeout,
                    allow_nonlocal=settings.embed_allow_nonlocal)
            except LocalOnlyError as exc:
                retrieval_mode = "bm25"
                embedder = reranker = None
                self.retrieval_fallback_reason = str(exc)
        self.workspace = Workspace(settings.data_dir / "library", Demo, pdf_python=pdf_python or sys.executable,
                                   extractor=settings.pdf_extractor, vlm_args=vlm_args, vlm_fallback=True,
                                   ocr_language=settings.ocr_language, ocr_tessdata=settings.ocr_tessdata,
                                   ingest_timeout=settings.ingest_timeout,
                                   private_sink=self._capture, allow_cloud_comparison=settings.allow_cloud,
                                   retrieval_mode=retrieval_mode, embedder=embedder, reranker=reranker,
                                   job_listener=self._engine_job_updated,
                                   vector_db_path=settings.vector_db_path)
        self.pool = ThreadPoolExecutor(max_workers=settings.query_workers, thread_name_prefix="query")
        self.lock = threading.Lock()
        self.submission_lock = threading.Lock()  # 질의 접수와 모델 변경(409)을 직렬화한다
        self.jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.captured: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.engine_waiters: dict[str, tuple[str, threading.Event]] = {}
        self.stopping = threading.Event()

    # ------------------------------------------------------------ 수명·모델
    def start(self) -> None:
        try:
            self.sessions.reconcile_unfinished_turns(error_message=QUERY_INTERRUPTED)
        except Exception:
            logger.exception("Unable to reconcile unfinished conversation turns")
        self.models.initialize()
        self.apply_model(strict=False)  # 엔진이 받지 않는 저장 설정이 있어도 서버는 뜬다(모델 미설정 상태)

    def stop(self) -> None:
        self.stopping.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.workspace.close()

    def apply_model(self, *, strict: bool = True) -> None:
        """ModelManager 설정을 엔진에 반영한다. 사용할 수 없는 설정이면 엔진 모델을 비운다.

        엔진은 Cloud 주소를 `https://ollama.com`으로 제한한다. 거부되면 엔진 모델을 비우고 `strict`일 때 다시 던진다.
        """
        cfg = self.models.get()
        if self.models.enabled(cfg):
            client = ManagedChatClient(self.models, cfg, timeout=self.settings.llm_timeout,
                                       num_ctx=LOCAL_NUM_CTX if cfg.provider == "local" else None)
            try:
                self.workspace.configure_model(cfg.model, cfg.provider, client=client)
                return
            except ValueError:
                self._clear_engine_model()
                if strict:
                    raise
                return
        self._clear_engine_model()

    def _clear_engine_model(self) -> None:
        ws = self.workspace
        with ws.model_lock, ws.lock:
            ws.draft_node = None
            ws.sessions.clear()
            for demo in ws.demos.values():
                demo.draft_node = None
                demo.sessions.clear()

    def has_running_queries(self) -> bool:
        with self.lock:
            return any(job["status"] in ("queued", "running") for job in self.jobs.values())

    # ------------------------------------------------------------ 문서
    def documents(self) -> list[dict[str, Any]]:
        return [document_item(row) for row in self.workspace.list_documents()["documents"]]

    def document_map(self) -> dict[str, dict[str, Any]]:
        return {row["document_id"]: row for row in self.documents()}

    def demo(self, document_id: str):
        """활성 문서의 엔진 자료(청크·블록·PDF). 없거나 제외된 문서면 None."""
        docs = self.document_map()
        if document_id not in docs or not docs[document_id]["active"]:
            return None
        return self.workspace.demo(document_id)

    def upload_job(self, job_id: str) -> dict[str, Any] | None:
        try:
            job = self.workspace.job(job_id)
        except ValueError:
            return None
        if job["kind"] != "upload":  # 엔진 질의 잡의 내부 결과(trace 등)는 공개하지 않는다
            return None
        result = job.get("result")
        return {"job_id": job_id, "kind": "upload", "status": job["status"], "stage": job.get("stage"),
                "progress": None, "result": document_item(result) if result else None,
                "error": job.get("error")}

    # ------------------------------------------------------------ 질의 잡
    def submit_query(self, payload: dict[str, Any]) -> dict[str, str]:
        """`submission_lock`을 잡은 호출자만 부른다."""
        job_id = uuid.uuid4().hex
        accepted = {"job_id": job_id}
        job = {**accepted, "kind": "query", "status": "queued", "stage": "대기 중",
               "progress": None, "result": None, "error": None}
        if session_id := payload.get("session_id"):
            question = payload["raw_question"]
            turn = self.sessions.append_turn(session_id, question=question, mode=payload["mode"],
                request_ref=payload["request_ref"], job_id=job_id, document_scope=payload["document_scope"],
                token_estimate=estimate_tokens(question), status="queued")
            accepted.update(session_id=session_id, turn_id=turn["turn_id"])
            payload = {**payload, "turn_id": turn["turn_id"], "turn_seq": turn["seq"]}
            job["_session"] = {"session_id": session_id, "request_ref": payload["request_ref"], "step_index": 0}
        with self.lock:
            while len(self.jobs) >= MAX_QUERY_JOBS:
                done = next((key for key, job in self.jobs.items() if job["status"] not in ("queued", "running")), None)
                if done is None:
                    break
                del self.jobs[done]
            self.jobs[job_id] = job
        self._checkpoint(job_id, job["stage"], job["status"])
        try:
            future = self.pool.submit(self._run, job_id, payload)
        except RuntimeError:
            if not session_id or not self.stopping.is_set():
                raise
            self._cancel_query(job_id, payload)
        else:
            if session_id:
                def finish_if_cancelled(completed):
                    if completed.cancelled():
                        self._cancel_query(job_id, payload)

                future.add_done_callback(finish_if_cancelled)
        return accepted

    @staticmethod
    def _public_job(job: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in job.items() if not key.startswith("_")}

    def query_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return self._public_job(job) if job else None

    def _checkpoint(self, job_id: str, stage: str, status: str, **state: Any) -> None:
        with self.lock:
            context = self.jobs[job_id].get("_session")
            if context is None:
                return
            context["step_index"] += 1
            session_id, request_ref, step_index = context["session_id"], context["request_ref"], context["step_index"]
        try:
            self.sessions.add_checkpoint(job_id=job_id, session_id=session_id,
                request_ref=request_ref, workflow_name="query", step_name=stage,
                step_index=step_index, status=status, state=dict(stage=stage, status=status, **state))
        except Exception:  # 체크포인트 저장 실패로 질의를 중단하지 않는다.
            logger.warning("Unable to save query checkpoint for job %s", job_id)

    def _update(self, job_id: str, *, record_checkpoint: bool = True, **fields: Any) -> None:
        with self.lock:
            job = self.jobs[job_id]
            updated = {**job, **fields}
        if record_checkpoint and any(updated[key] != job[key] for key in ("stage", "status")):
            route = {"route": updated["_route"]} if updated.get("_route") else {}
            self._checkpoint(job_id, updated["stage"], updated["status"], **route)
        with self.lock:
            job.update(fields)

    def _engine_job_updated(self, engine_id: str, fields: dict[str, Any]) -> None:
        with self.workspace.lock:
            engine = self.workspace.jobs.get(engine_id)
            if engine is None:
                return
            engine_ref, kind, stage, status = (engine.get("request_ref"), engine["kind"],
                                               engine["stage"], engine["status"])
        with self.lock:
            waiter = self.engine_waiters.get(engine_id) or self.engine_waiters.get(engine_ref)
        if waiter:
            job_id, terminal_checkpoint = waiter
            stage_changed = bool(fields.keys() & {"stage", "status", "kind"})
            try:
                for node, state in fields.get("node_steps", {}).items():
                    outcomes = state["status_counts"]
                    node_status = next(iter(outcomes)) if len(outcomes) == 1 else "partial"
                    self._checkpoint(job_id, node, node_status, engine_job_id=engine_id, engine_kind=kind, **state)
                if stage_changed:
                    self._checkpoint(job_id, stage, status, engine_job_id=engine_id, engine_kind=kind, engine_status=status)
            finally:
                if stage_changed and status in ("completed", "error"):
                    terminal_checkpoint.set()

    def _compaction_options(self, cfg: ModelConfig) -> dict[str, Any]:
        enabled = self.models.enabled(cfg)

        def summarize(messages):
            return self.models.chat(messages, json_mode=True, cfg=cfg)

        return dict(llm=summarize if enabled else None, model_used=cfg.model if enabled else None,
                    keep_recent_turns=self.settings.keep_recent_turns)

    def delete_session(self, session_id: str) -> str:
        """Delete a whole session. Returns "deleted", "not_found", or "busy".

        The caller holds `submission_lock`, so no new query for the session can start meanwhile.
        A job stays queued or running until its last checkpoint and turn are saved, so "busy"
        covers every write the job can still make.
        """
        def owned(job):
            return (job.get("_session") or {}).get("session_id") == session_id

        with self.lock:
            if any(owned(job) and job["status"] in ("queued", "running") for job in self.jobs.values()):
                return "busy"
        job_ids = set(self.sessions.session_job_ids(session_id))
        if not self.sessions.delete_session(session_id):
            return "not_found"
        with self.lock:
            for key in [key for key, job in self.jobs.items() if key in job_ids or owned(job)]:
                job_ids.add(key)
                del self.jobs[key]
        for job_id in job_ids:  # 저장된 H-02 산출물에도 질문과 원문 인용이 들어 있다.
            try:
                (self.settings.artifact_dir / "h02" / f"{job_id}.json").unlink(missing_ok=True)
            except OSError:
                logger.warning("Unable to remove artifact for deleted session job %s", job_id)
        return "deleted"

    def compact_session(self, session_id: str) -> dict[str, Any] | None:
        return compact_session(self.sessions, session_id, trigger_reason="manual",
                               **self._compaction_options(self.models.get()))

    def _session_history(self, payload: dict[str, Any], cfg: ModelConfig) -> tuple[list[dict[str, str]], int, str | None]:
        session_id = payload["session_id"]
        scope = {(doc["document_id"], doc["document_version"]) for doc in payload["document_scope"]}
        options = self._compaction_options(cfg)
        maybe_auto_compact(self.sessions, session_id, **options)
        window_options = {key: value for key, value in options.items() if key != "keep_recent_turns"}
        # 라우팅 창(context_turns·context_chars)에서 밀려나는 턴은 버리지 않고 인계 메모로 접는다.
        # 원본 턴은 conversation_turns에 그대로 남고, 압축 경계만 앞으로 옮긴다. 메모가 길어지면 창이
        # 줄어들 수 있으므로 매번 다시 계산하고, 마지막 계산 결과만 돌려준다.
        for attempt in range(WINDOW_FOLD_ATTEMPTS + 1):
            active = build_active_context(self.sessions, session_id, before_seq=payload["turn_seq"],
                                          document_scope=scope)
            raw = [{"question": turn["question"], "answer": turn["answer"] or "", "route": turn["route"]}
                   for turn in active["history"]]
            turns, chars = self.settings.context_turns, self.settings.context_chars
            if block := active["handoff_block"]:
                chars -= len(block)
            recent = router.trim_history(raw, turns, chars)
            first = next((index for index, turn in enumerate(raw) if recent and turn is recent[0]), len(raw))
            dropped = any(turn["question"].strip() and turn["answer"].strip() for turn in raw[:first])
            if not dropped or attempt == WINDOW_FOLD_ATTEMPTS:
                break
            boundary = active["history_seqs"][first] if first < len(raw) else payload["turn_seq"]
            if attempt == WINDOW_FOLD_ATTEMPTS - 1:
                boundary = payload["turn_seq"]  # 마지막 시도는 이전 턴을 모두 메모로 접는다.
            compact_before(self.sessions, session_id, before_seq=boundary, **window_options)
        return recent, len(raw) - len(recent), active["handoff_block"]

    def _finish_turn(self, turn_id: str, question: str, route: str | None, review: dict[str, Any],
                     snapshot: dict[str, Any]) -> None:
        status = review["thread_status"]
        answer = _answer_text(review)
        self.sessions.finish_turn(turn_id, status=status if status in ("error", "clarification") else "completed",
            answer_text=answer, route=route, final_review=review, comparison_memory=review["comparison_memory"],
            evidence_report=review["evidence_audit"], error_message=review["error_message"],
            notice=review["evidence_notice"], token_estimate=estimate_tokens(f"{question}\n{answer}"),
            job_snapshot=snapshot)

    def _complete_query(self, job_id: str, payload: dict[str, Any], review: dict[str, Any]) -> None:
        route = review["route"] or ("search" if payload["mode"] == "search" else None)
        fields = dict(status="completed", stage="완료", result=review, _route=route)
        session_id = payload.get("session_id")
        if payload.get("turn_id"):
            # 대화에 저장되는 답변 원문을 잡 결과에도 실어, 완료 직후 내보내기가 같은 원문을 쓰게 한다.
            fields["answer_text"] = _answer_text(review)
        with self.lock:
            job = self.jobs[job_id]
            snapshot = {**self._public_job({**job, **fields}), "_scope": job.get("_scope"), "_session_id": session_id}
        if turn_id := payload.get("turn_id"):
            for attempt in (1, 2):
                try:
                    self._finish_turn(turn_id, payload["raw_question"], route, review, snapshot)
                except Exception:
                    logger.exception("Unable to finish conversation turn %s (attempt %d)", turn_id, attempt)
                else:
                    self._update(job_id, **fields)
                    return
        try:
            self.sessions.save_job_snapshot(job_id, snapshot, session_id=session_id)
        except Exception:
            logger.exception("Unable to save query snapshot for job %s", job_id)
            if turn_id:
                fields.update(status="error", stage="저장 실패", result=None, error=QUERY_SAVE_FAILED)
        self._update(job_id, **fields)

    def _cancel_query(self, job_id: str, payload: dict[str, Any]) -> None:
        review = PublicAnswer.model_validate(build_review(payload["request_ref"], payload["mode"], "error",
            summary=QUERY_INTERRUPTED, answer=compose_text(QUERY_INTERRUPTED), error_message=QUERY_INTERRUPTED)).model_dump()
        self._complete_query(job_id, payload, review)

    def _capture(self, request_ref: str, kind: str, state: dict[str, Any]) -> None:
        """엔진 private_sink: 검증 직전 원본 상태를 H-02용으로만 보관한다(공개 jobs와 분리)."""
        try:
            entry = {"kind": kind, "state": jsonable(state)}
        except Exception:  # noqa: BLE001 - 보관 실패가 엔진 실행을 멈추지 않게 한다
            entry = {"kind": kind, "error": "capture_failed"}
        with self.lock:
            self.captured[request_ref] = entry
            while len(self.captured) > MAX_QUERY_JOBS:
                self.captured.popitem(last=False)

    def _note_dense_fallback(self, job_id: str, result: Any) -> Any:
        """Remember that a search for this job fell back from Dense/Hybrid to BM25."""
        report = result.get("evidence_report") if isinstance(result, dict) else None
        # 시작할 때 임베딩 설정이 거부되어 자료함 전체가 BM25로 실행되는 경우도 같은 안내를 붙인다.
        startup_fallback = self.settings.retrieval_mode != "bm25" and self.workspace.retrieval_mode == "bm25"
        if isinstance(report, dict) and (report.get("dense_fallback") or startup_fallback):
            with self.lock:
                if job_id in self.jobs:
                    self.jobs[job_id]["_dense_fallback"] = True
        return result

    def _with_dense_fallback_notice(self, job_id: str, review: dict[str, Any]) -> dict[str, Any]:
        if self.settings.retrieval_mode == "bm25":  # 설정이 BM25면 안내하지 않는다.
            return review
        with self.lock:
            fell_back = bool(self.jobs.get(job_id, {}).get("_dense_fallback"))
        answer = review.get("answer")
        if fell_back and isinstance(answer, dict) and not any(
                notice.get("code") == "dense_fallback" for notice in answer["notices"]):
            answer["notices"].append({"code": "dense_fallback", "text": DENSE_FALLBACK_NOTICE})
        return review

    def _run(self, job_id: str, payload: dict[str, Any]) -> None:
        started = time.monotonic()
        self._update(job_id, status="running", stage="질문 확인 중")
        cfg = self.models.get()
        nodes: list[dict[str, Any]] = []
        art: dict[str, Any] = {
            "schema": "h02-run-v1", "run_id": job_id, "request_ref": payload["request_ref"], "created_at": now_iso(),
            "mode": payload["mode"], "question": payload["question"], "document_ids": payload["document_ids"],
            "model": {"provider": cfg.provider, "base_url": cfg.base_url, "model": cfg.model}, "nodes": nodes,
        }
        try:
            if payload.get("session_id") and payload["mode"] != "search":  # 검색만은 대화 기억과 모델을 쓰지 않는다
                history, art["history_trimmed_turns"], handoff = self._session_history(payload, cfg)
                payload = {**payload, "routing_history": history, "handoff": handoff}
            review = self._execute(job_id, payload, cfg, nodes, art)
            review["elapsed_ms"] = int((time.monotonic() - started) * 1000)
            review["model"] = {"provider": cfg.provider, "model": cfg.model} if self.models.enabled(cfg) else None
            review = self._redact_credentials(PublicAnswer.model_validate(review).model_dump())
            review = self._with_dense_fallback_notice(job_id, review)
        except Exception:  # noqa: BLE001 - 내부 예외 문장은 공개하지 않는다
            nodes.append({"node_id": "adapter", "status": "error", "error_code": "unexpected"})
            review = PublicAnswer.model_validate(build_review(
                payload["request_ref"], payload["mode"], "error", summary="답변을 생성하지 못했습니다.",
                answer=compose_text(UNEXPECTED_ERROR), error_message=UNEXPECTED_ERROR)).model_dump()
            review["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        nodes.append({"node_id": "N-11", "status": "success", "output": review})
        try:
            self._save_artifact(job_id, art)
        except Exception:  # noqa: BLE001 - H-02 저장·직렬화 실패가 공개 답변을 막지 않는다
            pass
        finally:
            self._complete_query(job_id, payload, review)

    def _execute(self, job_id: str, payload: dict[str, Any], cfg: Any, nodes: list[dict[str, Any]],
                 art: dict[str, Any]) -> dict[str, Any]:
        ref, mode, question = payload["request_ref"], payload["mode"], payload["question"]
        ids = payload["document_ids"]
        top_k = min(payload["top_k"], MAX_ENGINE_TOP_K)
        docs = self.document_map()
        if any(key not in docs or not docs[key]["active"] for key in ids):  # 접수 후 제외·삭제된 문서
            return build_review(ref, mode, "error", summary="답변을 생성하지 못했습니다.",
                                answer=compose_text(UNAVAILABLE_DOCUMENT), error_message=UNAVAILABLE_DOCUMENT)
        scope = [[key, docs[key]["document_version"]] for key in sorted(ids)]
        self._update(job_id, _scope=scope)
        if mode == "search":
            return self._search_review(job_id, ref, mode, question, top_k, ids, docs, nodes)

        if (pages := evidence_question(question)) is not None and claim_request(question) is None:
            return self._evidence_review(ref, mode, payload.get("previous_job_id"), payload.get("session_id"),
                                         scope, pages[:20], nodes)

        context = payload.get("comparison_context")
        comparison_reference = False
        if context:
            if context.get("choice") and not any(
                    isinstance(record, dict) and record.get("request_ref") == context["choice"]
                    for record in context.get("records") or []):
                context = {**context, "choice": None, "baseline_year": None}
            try:
                turn, records, choice, _ = load_history(context)
            except ValueError as exc:
                message = str(exc)
                return build_review(ref, mode, "clarification", summary=message, answer=compose_text(message),
                                    route="needs_clarification")
            comparison_reference = bool(choice or (records and followup_request(question, records, turn=turn)))
        if "routing_history" in payload:
            history = payload["routing_history"]
        else:
            history = router.trim_history(payload.get("conversation_history", []), self.settings.context_turns,
                                          self.settings.context_chars)
            art["history_trimmed_turns"] = len(payload.get("conversation_history", [])) - len(history)
        handoff = payload.get("handoff")
        routed_question = t01_question(question, history, None) if year_followup(question) and (ids or not handoff) else None
        decision = self._route(job_id, routed_question or question, [docs[key]["title"] for key in ids], cfg, nodes, history,
                               comparison_reference=comparison_reference, handoff=handoff)
        art["n10"] = decision.to_artifact() if isinstance(decision, router.RouteDecision) else None
        if isinstance(decision, ModelError):
            self._checkpoint(job_id, "N-10", "error", error_code=decision.code)
            return build_review(ref, mode, "error", summary="답변을 생성하지 못했습니다.",
                                answer=compose_text(decision.message), error_message=decision.message)
        route = decision.route
        self._checkpoint(job_id, "N-10", "completed", route=route, ai_route=decision.ai_route,
                         executed_tool=decision.executed_tool, guard=decision.guard)
        track_checkpoints = bool(payload.get("session_id"))
        if route == "general_chat":
            reply = decision.chat_reply or ""
            if handoff:
                reply = f"{reply}\n\n{HANDOFF_CHAT_NOTICE}"
            return build_review(ref, mode, "complete", summary=reply, answer=compose_text(reply), route=route,
                                status_label=CHAT_STATUS_LABEL)
        if route in ("needs_clarification", "unsupported_request"):
            status = "clarification" if route == "needs_clarification" else "unsupported"
            message = decision.message or ""
            return build_review(ref, mode, status, summary=message, answer=compose_text(message), route=route)
        if route == router.DECISION_ROUTE:
            return self._run_decision(job_id, ref, mode, question, top_k, ids, docs, nodes,
                                      track_checkpoints=track_checkpoints)
        if not self.models.enabled(cfg) and decision.executed_tool != "T-05":
            if not ids:
                return build_review(ref, mode, "error", summary="답변을 생성하지 못했습니다.", route=route,
                                    answer=compose_text(NO_MODEL_NO_DOCUMENT), error_message=NO_MODEL_NO_DOCUMENT)
            searched = project_search(self._note_dense_fallback(job_id, self.workspace.search(
                question, top_k, ids, include_search_only=False)), docs)
            return build_review(ref, mode, "error", summary="답변을 생성하지 못했습니다.", route=route,
                                notice="AI 응답 없이 검색된 원문만 제공합니다." if searched["sources"] else None,
                                sources=searched["sources"], answer=compose_text(NO_MODEL), error_message=NO_MODEL)
        if decision.guard == "sequential_tools":
            return self._run_sequence(job_id, ref, mode, question, top_k, ids, docs, decision, context, nodes, history,
                                      track_checkpoints=track_checkpoints)
        if decision.executed_tool == "T-04":
            statement = claim_request(question) or quoted_statement(question)
            if statement:
                question = statement
            elif is_plain_question(question):
                decision = self._answer_instead(job_id, decision, art, "no_statement")
            else:
                message = "검증할 문장을 알려 주세요. 예를 들어 ‘검증: 2025년 경상운영비는 5,000백만원이다.’처럼 입력하세요."
                return build_review(ref, mode, "clarification", summary=message, answer=compose_text(message), route=route)
        if decision.executed_tool == "T-02" and is_plain_question(question):
            review = self._run_tool(job_id, ref, mode, question, top_k, ids, docs, decision, context, nodes,
                                    track_checkpoints=track_checkpoints)
            if review["thread_status"] != "clarification":
                return review
            decision = self._answer_instead(job_id, decision, art, "no_criterion")
        if decision.executed_tool == "T-01":
            effective_question = t01_question(question, history, decision.lookup_question)
            if effective_question is None:
                # 최종 경로가 되묻기로 바뀌므로 N-10 체크포인트도 저장될 턴의 경로와 맞춘다.
                self._checkpoint(job_id, "N-10", "completed", route="needs_clarification",
                                 ai_route=decision.ai_route, executed_tool=None, guard="unresolved_followup")
                return build_review(ref, mode, "clarification", summary=FOLLOWUP_CLARIFY,
                                    route="needs_clarification", answer=compose_text(FOLLOWUP_CLARIFY))
            if effective_question != question:
                art["effective_question"] = effective_question
            question = effective_question
        return self._run_tool(job_id, ref, mode, question, top_k, ids, docs, decision, context, nodes,
                              engine_ref=f"q{job_id}a" if decision.guard == "no_criterion" else None,
                              track_checkpoints=track_checkpoints)

    def _answer_instead(self, job_id: str, decision: router.RouteDecision, art: dict[str, Any],
                        guard: str) -> router.RouteDecision:
        """The chosen tool has nothing to check, so a plain question is answered by T-01."""
        decision = replace(decision, route="T-01", target_tool="T-01", executed_tool="T-01", guard=guard)
        art["n10"] = decision.to_artifact()
        # 체크포인트에도 최종 경로를 남겨, 저장된 턴의 경로와 어긋나지 않게 한다.
        self._checkpoint(job_id, "N-10", "completed", route="T-01", ai_route=decision.ai_route,
                         executed_tool="T-01", guard=decision.guard)
        return decision

    def _evidence_review(self, ref, mode, previous_job_id, session_id, scope, pages, nodes):
        prior = None
        with self.lock:
            job = self.jobs.get(previous_job_id)
            if (job and job["status"] == "completed" and job.get("_scope") == scope
                    and job.get("_session", {}).get("session_id") == session_id):
                prior = job.get("result")
        if job is None and previous_job_id:
            snapshot = self.sessions.get_job_snapshot(previous_job_id)
            if (snapshot and snapshot["status"] == "completed" and snapshot.get("_scope") == scope
                    and snapshot.get("_session_id") == session_id):
                prior = snapshot.get("result")
        audit = prior.get("evidence_audit") if prior and not prior.get("audit_of") else None
        if not audit:
            message = "같은 자료 범위에서 조회할 직전 답변이 없어요. 먼저 문서에 질문해 주세요."
            return build_review(ref, mode, "clarification", summary=message, answer=compose_text(message),
                                route="evidence_audit")
        report = {**audit, "citations": [{"pages": [citation["page"]]} for citation in audit["citations"]]}
        checks = audit_evidence({"request_ref": prior["request_ref"], "query": "", "evidence_report": report}, pages)
        summary = ("\n".join(row["message"] for row in checks["checks"])
                   or f'직전 답변의 검색 후보 {len(audit["candidates"])}건, 최종 인용 {len(audit["citations"])}건이에요.')
        nodes.append({"node_id": "evidence_audit", "status": "success", "llm_called": False,
                      "previous_request_ref": prior["request_ref"]})
        review = build_review(ref, mode, "complete", summary=summary, answer=compose_text(summary), route="evidence_audit")
        return {**review, "evidence_audit": audit, "audit_of": prior["request_ref"]}

    def _search_review(self, job_id: str, ref: str, mode: str, question: str, top_k: int, ids: list[str], docs: dict,
                       nodes: list[dict[str, Any]]) -> dict[str, Any]:
        t = time.monotonic()
        result = self._note_dense_fallback(job_id, self.workspace.search(question, top_k, ids))  # 모델 호출 없음
        candidates = [source.get("chunk_id") for source in result.get("sources") or []]
        nodes.append({"node_id": "N-01", "status": "success", "elapsed_ms": int((time.monotonic() - t) * 1000),
                      "output": {"candidates": candidates}})
        self._checkpoint(job_id, "N-01", "completed", candidates=candidates)
        view = project_search(result, docs)
        review = build_review(ref, mode, view["status"], summary=view["summary"], notice=view["notice"],
                              sources=view["sources"], answer=view["answer"])
        return {**review, "evidence_audit": project_evidence_audit(result.get("evidence_report"), compose_text(""), docs)}

    def _related_figures(self, question: str, ids: list[str]) -> list[dict]:
        try:
            search = self.workspace.search(question, MAX_ENGINE_TOP_K, ids, include_search_only=True)
            figures = []
            for source in search.get("sources") or []:
                if not is_search_only(source):
                    continue
                chunk = self.workspace.demo(source["document_key"]).lookup.get(source["chunk_id"])
                if chunk and chunk.get("figure_context"):
                    figures.append(source)
                    if len(figures) == 3:
                        break
            return figures
        except Exception:
            return []

    def _route(self, job_id: str, question: str, titles: list[str], cfg: Any, nodes: list[dict[str, Any]],
               history: list[dict[str, str]], *, comparison_reference: bool,
               handoff: str | None = None) -> router.RouteDecision | ModelError:
        """N-10. 사전 검증 → (모델 설정 시) AI 1회 분류 → Fail-closed 후처리."""
        t = time.monotonic()
        decision = router.precheck(question, has_handoff=bool(handoff), doc_count=len(titles))
        if decision is None and self.settings.zoro_budget_pilot and (guard := decision_support.route_hint(question)):
            route = router.DECISION_ROUTE
            decision = router.RouteDecision(route, None, route, route, guard=guard)
        if decision is None:
            direct_tool = "T-04" if claim_request(question) is not None else "T-03" if comparison_reference else None
            if direct_tool:
                decision = (router.RouteDecision(direct_tool, None, direct_tool, direct_tool, guard="tool_reference")
                            if titles else router.RouteDecision("needs_clarification", None, None, None,
                                message=router.CLARIFY_NO_DOCUMENT, guard="tool_without_document"))
        if decision is None and not self.models.enabled(cfg):
            # 이슈 #58-5: 전체 요약은 모델 없이 동작하므로, 모델이 없어도 요약 요청이 분명하면 T-05로 보낸다.
            decision = (router.RouteDecision("T-05", None, "T-05", "T-05", guard="model_disabled_summary")
                        if titles and _whole_summary_request(question)
                        else router.RouteDecision("T-01", None, "T-01", "T-01", guard="model_disabled"))
        if decision is not None:
            nodes.append({"node_id": "N-10", "status": "success", "llm_called": False,
                          "elapsed_ms": int((time.monotonic() - t) * 1000), "output": decision.to_artifact()})
            return decision
        self._update(job_id, stage="질문 분류 중")
        enabled = self.settings.zoro_budget_pilot
        messages = router.build_n10_messages(question, titles, history, decision_support=enabled, handoff=handoff)
        try:
            decision = router.interpret(self.models.chat_json(messages, cfg=cfg), question, len(titles),
                                        decision_support=enabled, has_handoff=bool(handoff))
        except ModelError as exc:
            nodes.append({"node_id": "N-10", "status": "error", "llm_called": True, "error_code": exc.code,
                          "elapsed_ms": int((time.monotonic() - t) * 1000), "prompt_hash": _hash_messages(messages)})
            if titles and _whole_summary_request(question):
                # 분류가 실패해도 요약 요청이 분명하면 모델 없이 되는 전체 요약을 실행한다(이슈 #58-5).
                decision = router.RouteDecision("T-05", None, "T-05", "T-05", guard="classifier_failed_summary")
                nodes.append({"node_id": "N-10", "status": "success", "llm_called": False,
                              "output": decision.to_artifact()})
                return decision
            return exc
        nodes.append({"node_id": "N-10", "status": "success", "llm_called": True,
                      "elapsed_ms": int((time.monotonic() - t) * 1000), "prompt_hash": _hash_messages(messages),
                      "output": decision.to_artifact()})
        return decision

    def _run_decision(self, job_id, ref, mode, question, top_k, ids, docs, nodes, *, track_checkpoints):
        route = router.DECISION_ROUTE

        def reply(status, message):
            return build_review(ref, mode, status, summary=message, answer=compose_text(message), route=route)

        def withhold(reason, message):  # 보류는 코드가 사유와 함께 기록한다(decision_support.HOLD_REASONS)
            nodes.append({"node_id": "decision_support", "status": "withheld", "reason": reason})
            return reply("clarification", message)

        if not self.settings.zoro_budget_pilot:
            return reply("unsupported", "사업계획 의사결정 지원 파일럿이 꺼져 있어요.")
        budget, missing = decision_support.analyze(question)
        if len(ids) != 1:
            return withhold("request_incomplete", "PDF 한 개만 선택해 주세요. " + decision_support.EXAMPLE)
        if budget is None:
            return withhold("request_incomplete", decision_support.clarification(missing))
        key = ids[0]
        version = docs[key]["document_version"]
        if version not in self.settings.zoro_public_pdf_shas:
            return reply("unsupported", "파일럿 평가용으로 등록된 공개 PDF를 선택해 주세요.")
        with self.workspace.lock:
            revision = self.workspace.review_revision
            demo = self.workspace.demo(key)
        comparison_ref = f"q{job_id}"
        spec = budget.comparison(comparison_ref, demo.doc_id, version)
        try:
            engine_job, job = self._submit_engine(job_id, comparison_ref,
                lambda: self.workspace.compare(spec.original_question, top_k, ids, comparison_ref, resolved_spec=spec),
                track_checkpoints=track_checkpoints)
        except ValueError:
            return reply("error", "비교할 자료와 모델 설정을 확인해 주세요.")
        engine_id = engine_job["id"]
        with self.lock:
            self.captured.pop(comparison_ref, None)
        nodes.append({"node_id": "T-03", "status": job["status"] if job else "expired", "engine_job_id": engine_id})
        if not job or job["status"] != "completed":
            return reply("error", "원문 비교를 완료하지 못했어요. 선택한 자료와 모델 설정을 확인해 주세요.")

        def evidence_current():
            current = self.document_map().get(key)
            return (self.workspace.review_revision == revision and current is not None
                    and current["active"] and current["document_version"] == version)

        with self.workspace.lock:
            if not evidence_current():
                return withhold("state_changed", "실행 중 원문 또는 승인 상태가 바뀌었어요. 다시 검토해 주세요.")
        result = job["result"]
        view = project_t03(result, docs, distinct_targets=True)
        def page_blocks(page):
            return demo.page_blocks.get((demo.doc_id, demo.version, page), [])

        def chunk_for_block(block_id):  # 승인 전(검토 필요) 청크는 근거로 쓰지 않는다
            return next((chunk["chunk_id"] for chunk in demo.chunks if not chunk.get("review_required")
                         and not is_search_only_chunk(chunk, demo.blocks)
                         and any(span["block_id"] == block_id for span in chunk["source_spans"])), None)

        trace = decision_support.augment(result, view, budget, version, key, page_blocks, chunk_for_block)
        nodes.append({"node_id": "decision_support", **trace})
        with self.workspace.lock:
            if not evidence_current():
                return withhold("state_changed", "실행 중 원문 또는 승인 상태가 바뀌었어요. 다시 검토해 주세요.")
            review = build_review(ref, mode, view["status"], summary=view["summary"], answer=view["answer"],
                                  notice=view["notice"], sources=view["sources"], route=route,
                                  error_message=view["error_message"])
            return {**review, "evidence_audit": project_evidence_audit(
                result.get("evidence_report"), view["answer"], docs)}

    def _run_sequence(self, job_id, ref, mode, question, top_k, ids, docs, decision, context, nodes, history, *,
                      track_checkpoints):
        """이슈 #59: 요청한 작업을 순서대로 실행하고, 각 결과를 작업 이름 아래 차례로 이어 붙인다."""
        parts = []
        for index, tool in enumerate(decision.requested_tools, 1):
            step = replace(decision, route=tool, target_tool=tool, executed_tool=tool,
                           lookup_question=decision.lookup_question if tool == "T-01" else None)
            step_question = (t01_question(question, history, step.lookup_question) or question
                             if tool == "T-01" else question)
            review = self._run_tool(job_id, ref, mode, step_question, top_k, ids, docs, step, context, nodes,
                                    engine_ref=f"q{job_id}s{index}", track_checkpoints=track_checkpoints)
            parts.append((router.TOOL_LABELS[tool], review))
        return merge_reviews(ref, mode, parts, route=decision.route)

    def _run_tool(self, job_id: str, ref: str, mode: str, question: str, top_k: int, ids: list[str], docs: dict,
                  decision: router.RouteDecision, context: dict[str, Any] | None,
                  nodes: list[dict[str, Any]], *, engine_ref: str | None = None,
                  track_checkpoints: bool = False) -> dict[str, Any]:
        tool = decision.executed_tool
        # 엔진 request_ref는 질의 잡마다 새로 만든다: 같은 브라우저 ref로 재시도해도 엔진이 이전 잡을 재사용하지 않고,
        # 검증 직전 원본(private_sink)이 항상 이 잡의 것으로 짝지어진다. 여러 작업을 차례로 돌리면 작업마다 다르다.
        engine_ref = engine_ref or f"q{job_id}"
        history = None
        if tool == "T-03" and context is not None:
            history = {"turn": context["turn"], "records": context.get("records") or []}
        try:
            routed, job = self._submit_engine(job_id, engine_ref,
                lambda: self.workspace.submit_task(tool, question, top_k, ids, engine_ref, history=history,
                    choice=(context or {}).get("choice") if tool == "T-03" else None,
                    baseline_year=(context or {}).get("baseline_year") if tool == "T-03" else None),
                track_checkpoints=track_checkpoints)
        except ValueError as exc:  # 엔진 입력 검사 문장은 고정 문구다
            message = str(exc)[:300]
            nodes.append({"node_id": tool, "status": "error", "error_code": "rejected", "message": message})
            return build_review(ref, mode, "error", summary="답변을 생성하지 못했습니다.", route=decision.route,
                                answer=compose_text(message), error_message=message)
        if "job_id" not in routed:  # 엔진이 실행 전에 되묻는 경우(T-03 후보·기준연도 선택 등)
            result = routed["result"]
            nodes.append({"node_id": tool, "status": "success", "output": {"clarification": jsonable(result)}})
            message = result.get("message") or ""
            answer = compose_text(message)
            answer.choices = comparison_choices(result.get("comparison_context"))
            return build_review(ref, mode, "clarification", summary=message, answer=answer, route=decision.route)

        engine_id = routed["job_id"]
        with self.lock:
            captured = self.captured.pop(engine_ref, None)
        nodes.append({"node_id": tool, "status": job["status"] if job else "expired", "engine_job_id": engine_id,
                      "engine_kind": job["kind"] if job else None, "captured": captured,
                      "engine_result": jsonable(job.get("result")) if job else None})
        if job is None or job["status"] != "completed":
            message = (job or {}).get("error") or ENGINE_EXPIRED
            return build_review(ref, mode, "error", summary="답변을 생성하지 못했습니다.", route=decision.route,
                                answer=compose_text(message), error_message=message)
        result = job["result"]
        kind = result.get("kind")
        if kind == "workflow":
            table_check_texts, table_refs = self._table_check_details(captured)
            figures = self._related_figures(question, ids) if result["workflow_result"]["status"] != "error" else []
            view = project_t01(result, docs, self._rejected_texts(captured), table_check_texts=table_check_texts,
                               table_refs=table_refs, related_figures=figures)
        elif kind == "criteria_review":
            view = project_t02(result, docs, self._criteria_labels(captured))
        elif kind == "comparison":
            # Two years read from one PDF block keep separate citations, each quoting its own value.
            view = project_t03(result, docs, distinct_targets=True)
            view["comparison_memory"] = self._reusable_memory(view.get("comparison_memory"))
        elif kind == "claim_verification":
            view = project_t04(result, docs)
        elif kind == "summary":
            view = project_t05(result, docs)
        else:
            raise ValueError(f"unexpected engine result: {kind}")
        review = build_review(ref, mode, view["status"], summary=view["summary"], notice=view["notice"],
                              verified=view.get("verified"), unconfirmed=view.get("unconfirmed"),
                              sources=view["sources"], answer=view["answer"], error_message=view["error_message"],
                              route=decision.route, comparison_memory=view.get("comparison_memory"))
        report = {} if kind == "summary" else result.get("evidence_report")
        return {**review, "evidence_audit": project_evidence_audit(report, view["answer"], docs)}

    def _submit_engine(self, job_id: str, engine_ref: str, submit: Callable[[], dict[str, Any]], *,
                       track_checkpoints: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
        waiter_key = engine_ref
        if track_checkpoints:
            with self.lock:
                # 엔진이 제출 함수 반환 전에 진행하는 단계도 받는다.
                self.engine_waiters[engine_ref] = (job_id, threading.Event())
        try:
            accepted = submit()
            engine_id = accepted.get("job_id") or accepted.get("id")
            if not engine_id:
                return accepted, None
            if track_checkpoints:
                with self.lock:
                    self.engine_waiters[engine_id] = self.engine_waiters.pop(waiter_key)
                    waiter_key = engine_id
            return accepted, self._wait_engine(job_id, engine_id)
        finally:
            if track_checkpoints:
                with self.lock:
                    self.engine_waiters.pop(waiter_key, None)

    def _wait_engine(self, job_id: str, engine_id: str) -> dict[str, Any] | None:
        with self.lock:
            waiter = self.engine_waiters.get(engine_id)
        terminal_checkpoint = waiter[1] if waiter else None
        stage = None
        while not self.stopping.is_set():
            try:
                job = self.workspace.job(engine_id)
            except ValueError:
                return None
            if job.get("stage") and job["stage"] != stage:
                stage = job["stage"]
                self._update(job_id, record_checkpoint=False, stage=stage)
            if job["status"] in ("completed", "error") and (
                    terminal_checkpoint is None or terminal_checkpoint.is_set()):
                self._note_dense_fallback(job_id, job.get("result"))
                return job
            time.sleep(0.05)
        return None

    @staticmethod
    def _table_check_details(captured: dict[str, Any] | None) -> tuple[dict[str, str], set[str]]:
        """Workspace가 반환 전에 지운 표 확인 문장과 N-02 표 근거 ID를 가져온다."""
        state = (captured or {}).get("state") or {}
        items = (state.get("result") or {}).get("unconfirmed_items") or []
        texts = {item["claim_id"]: item["claim_text"] for item in items
                 if item.get("reason_code") == "table_check_needed" and isinstance(item.get("claim_id"), str)
                 and isinstance(item.get("claim_text"), str)}
        if not texts:
            return texts, set()
        evidence = ((state.get("n02") or {}).get("data") or {}).get("evidence_items") or []
        table_refs = {item["chunk_id"] for item in evidence if not is_search_only(item)
                      and any(is_table_figure_layer(ref) for ref in item.get("source_refs") or [])}
        return texts, table_refs

    @staticmethod
    def _rejected_texts(captured: dict[str, Any] | None) -> frozenset[str]:
        """H-02 원본에서 N-03이 반박(contradicted)한 초안 문장.

        같은 문장의 확정 사본을 공개하지 않는 데 쓴다(판정이 충돌한 문장은 보류). 이슈 #58-4: 근거 부족·근거
        없음·검증 실패는 반대 근거가 아니므로 여기에 넣지 않는다. 그런 사본 때문에 확인된 답을 숨기지 않는다.
        """
        state = (captured or {}).get("state") or {}
        texts = set()
        for draft_key, check_key in (("n04", "n03"), ("n04_revision", "n03_recheck")):
            claims = ((state.get(draft_key) or {}).get("data") or {}).get("claims") or []
            checks = ((state.get(check_key) or {}).get("data") or {}).get("checks") or []
            contradicted = {check.get("claim_id") for check in checks if check.get("verdict") == "contradicted"}
            for claim in claims:
                text = claim.get("claim_text") if isinstance(claim, dict) else None
                if isinstance(text, str) and claim.get("claim_id") in contradicted:
                    texts.add(_norm(text))
        return frozenset(texts)

    @staticmethod
    def _reusable_memory(memory: dict[str, Any] | None) -> dict[str, Any] | None:
        """다음 턴의 `load_history`가 다시 받아들이는 비교 이력만 브라우저에 돌려준다."""
        if not isinstance(memory, dict):
            return None
        try:
            load_history({"turn": memory["turn"] + 1, "records": [memory]})
        except (KeyError, TypeError, ValueError):
            return None
        return memory

    @staticmethod
    def _criteria_labels(captured: dict[str, Any] | None) -> dict[str, str]:
        """N-05가 나눈 조건별 source_quote(사용자 기준 문장의 일부). 공개 여부는 project_t02가 다시 검사한다."""
        state = (captured or {}).get("state") or {}
        criteria = ((state.get("n05") or {}).get("data") or {}).get("criteria") or []
        return {condition["condition_id"]: condition["source_quote"] for criterion in criteria
                for condition in criterion.get("conditions") or []
                if isinstance(condition, dict) and isinstance(condition.get("source_quote"), str)}

    def _redact_credentials(self, value: Any) -> Any:
        for secret in {self.settings.api_key, self.models.cloud_key()}:
            value = redact(value, secret)
        return value

    def _save_artifact(self, job_id: str, art: dict[str, Any]) -> None:
        path = self.settings.artifact_dir / "h02" / f"{job_id}.json"
        tmp = path.with_suffix(".tmp")
        art = self._redact_credentials(art)
        with tmp.open("w", encoding="utf-8", errors="backslashreplace") as f:
            json.dump(art, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
