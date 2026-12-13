"""FastAPI 앱: 127.0.0.1 전용 REST API + (있으면) frontend/dist 정적 SPA 서빙.

`rag_adapter.RagAdapter`가 문서·검색·PDF·질의 실행을 맡는다. SQLite는 설정과 대화, 완료된 질의 잡을 보관한다.
"""

from __future__ import annotations

import json
import re
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, SecretStr, field_validator
from starlette.datastructures import UploadFile

from . import VERSION
from .config import DEV_UI_ORIGINS, MAX_UPLOAD_BYTES, Settings
from .llm import ModelError, ModelManager
from .public_view import MAX_CITATION_BLOCKS
from .rag_adapter import (MAX_ENGINE_TOP_K, RagAdapter, chunk_bboxes, chunk_detail, extract_page_text_layer,
                          page_text, render_page_png, render_region_png)
from .credentials import CredentialError
from .plugins import chunk_graph
from .store import Store

from rag.web.compaction import build_active_context

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_SAFE_NAME_RE = re.compile(r"[\x00-\x1f<>:\"|?*]")
SESSION_NOT_FOUND = "대화 세션을 찾을 수 없습니다."


# ---------------------------------------------------------------- 요청 모델
class DocumentPatch(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    active: bool | None = None
    # 질문에서 문서를 지칭할 때 쓰는 이름(예: "H5"). 제목을 바꿔도 유지된다.
    aliases: list[Annotated[str, Field(min_length=1, max_length=40)]] | None = Field(default=None, max_length=8)


class SessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    document_ids: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(default_factory=list, max_length=20)


class SessionPatch(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    status: Literal["active", "archived"] | None = None


class ModelRequest(BaseModel):
    provider: Literal["local", "cloud"]
    model: str = Field(min_length=1, max_length=200)
    base_url: str | None = Field(default=None, max_length=300)


class CloudKeyRequest(BaseModel):
    api_key: SecretStr | None


class HistoryTurn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=4000)
    route: str | None = Field(default=None, max_length=40)


class ComparisonContext(BaseModel):
    """브라우저가 보관한 T-03 비교 이력. 레코드 형식은 엔진(`load_history`)이 다시 검사한다."""
    turn: int = Field(ge=1, le=1_000_000)
    records: list[dict[str, Any]] = Field(default_factory=list, max_length=24)
    choice: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,80}$")
    baseline_year: int | None = Field(default=None, ge=1900, le=2099)

    @field_validator("records")
    @classmethod
    def _bounded_records(cls, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # 레코드 내용은 엔진이 다시 검사한다. 여기서는 크기만 막는다(레코드당 4,000자).
        if any(len(json.dumps(record, ensure_ascii=False)) > 4000 for record in records):
            raise ValueError("비교 이력 레코드가 너무 큽니다.")
        return records


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    # QA 모드는 문서 0건도 허용(N-10 일반 대화·명확화). 검색 모드는 아래에서 1건 이상을 요구한다.
    document_ids: list[str] = Field(default_factory=list, max_length=20)
    mode: Literal["qa", "search"] = "qa"
    top_k: int = Field(default=5, ge=1, le=MAX_ENGINE_TOP_K)
    request_ref: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    conversation_history: list[HistoryTurn] = Field(default_factory=list, max_length=50)
    comparison_context: ComparisonContext | None = None
    previous_job_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    # 후속 맥락(형식 변경·범위 정정·되묻기 수락)의 기준이 되는 바로 앞 턴. 근거 감사 대상(previous_job_id)과 따로 보낸다.
    previous_turn_job_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    session_id: str | None = Field(default=None, pattern=r"^s_[a-f0-9]{24}$")


# ---------------------------------------------------------------- 앱 상태
class AppState:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None):
        settings.ensure_dirs()
        self.settings = settings
        self.store = Store(settings.db_path)
        self.store.init()
        self.models = ModelManager(settings, self.store, transport)
        self.rag = RagAdapter(settings, self.models)

    def start(self) -> None:
        self.rag.start()

    def stop(self) -> None:
        self.rag.stop()


def _hostname(value: str) -> str | None:
    try:
        return urlsplit(f"//{value}").hostname
    except ValueError:
        return None


def _safe_filename(name: str | None) -> str:
    base = re.split(r"[\\/]", name or "")[-1].strip()
    return _SAFE_NAME_RE.sub("_", base)[:180]


def create_app(settings: Settings | None = None, *, ollama_transport: httpx.BaseTransport | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state = AppState(settings, ollama_transport)
    rag = state.rag
    allowed_origins = {
        f"http://127.0.0.1:{settings.port}", f"http://localhost:{settings.port}", *DEV_UI_ORIGINS,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.start()
        try:
            yield
        finally:
            state.stop()

    app = FastAPI(title="ReportAnchor Local Daemon", version=VERSION, lifespan=lifespan)
    app.state.ra = state
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(DEV_UI_ORIGINS),
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type"],
        expose_headers=["X-ReportAnchor-Page-Focus"],
    )

    @app.middleware("http")
    async def loopback_guard(request: Request, call_next):
        # DNS 재바인딩·다른 웹사이트의 요청 위조를 막기 위해 Host와 Origin을 루프백으로 제한한다.
        host = _hostname(request.headers.get("host", ""))
        if host not in LOOPBACK_HOSTS:
            return JSONResponse({"detail": "허용되지 않은 Host입니다."}, status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and origin not in allowed_origins:
            return JSONResponse({"detail": "허용되지 않은 요청 출처입니다."}, status_code=403)
        return await call_next(request)

    # ------------------------------------------------------------ 상태·모델
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        d = state.models.describe()
        result = {"ok": True, "version": VERSION, "ollama_mode": d["provider"], "model": d["model"],
                  "model_configured": d["enabled"]}
        if rag.retrieval_fallback_reason:
            result.update(retrieval_mode=rag.workspace.retrieval_mode, retrieval_fallback_reason=rag.retrieval_fallback_reason)
        return result

    @app.get("/api/models")
    def model_choices(provider: Literal["local", "cloud"] = "local",
                      base_url: str | None = Query(default=None, max_length=300)) -> dict[str, Any]:
        try:
            return state.models.model_choices(provider, base_url)
        except (PermissionError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from None
        except ModelError as exc:
            raise HTTPException(exc.status_code or 503, exc.message) from None

    @app.get("/api/model/connections")
    def model_connections() -> dict[str, Any]:
        return state.models.connections()

    @app.post("/api/model/cloud-key")
    def change_cloud_key(body: CloudKeyRequest) -> dict[str, Any]:
        with rag.submission_lock:
            if rag.has_running_queries():
                raise HTTPException(409, "실행 중인 질문이 끝난 뒤 키를 변경해 주세요.")
            try:
                value = body.api_key.get_secret_value().strip() if body.api_key is not None else None
                state.models.save_cloud_key(value)
            except (PermissionError, ValueError) as exc:
                raise HTTPException(400, str(exc)) from None
            except CredentialError as exc:
                raise HTTPException(503, str(exc)) from None
            except ModelError as exc:
                raise HTTPException(exc.status_code or 503, exc.message) from None
            rag.apply_model(strict=False)
            return state.models.connections()

    @app.post("/api/model")
    def set_model(body: ModelRequest) -> dict[str, Any]:
        with rag.submission_lock:
            if rag.has_running_queries():
                raise HTTPException(409, "실행 중인 질문이 끝난 뒤 모델 설정을 변경해 주세요.")
            previous = state.models.get()
            try:
                state.models.set(body.provider, body.model, body.base_url)
            except PermissionError as exc:
                raise HTTPException(400, str(exc)) from None
            except ValueError as exc:
                raise HTTPException(400, f"잘못된 AI 서버 주소입니다: {exc}") from None
            try:
                rag.apply_model()
            except ValueError:  # 엔진이 거부한 설정은 저장하지 않고 이전 설정으로 되돌린다
                state.models.set(previous.provider, previous.model, previous.base_url)
                rag.apply_model(strict=False)
                raise HTTPException(400, "모델 설정을 확인하세요. Cloud는 서버의 OLLAMA_API_KEY가 필요합니다.") from None
            return state.models.describe()

    # ------------------------------------------------------------ 문서
    def _demo_or_404(document_id: str):
        demo = rag.demo(document_id)
        if demo is None:
            raise HTTPException(404, "문서를 찾을 수 없습니다.")
        return demo

    @app.get("/api/documents")
    def list_documents() -> dict[str, Any]:
        return {"documents": rag.documents(), "model": state.models.describe()}

    @app.post("/api/documents/upload", status_code=202)
    async def upload(request: Request, filename: str | None = None) -> dict[str, Any]:
        ctype = request.headers.get("content-type", "").lower()
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_UPLOAD_BYTES + 1024 * 1024:
            raise HTTPException(413, "PDF는 30MB 이하만 올릴 수 있습니다.")
        if ctype.startswith("multipart/form-data"):
            if not (length and length.isdigit()):  # 본문 전체를 받기 전에 크기를 확인할 수 있어야 한다
                raise HTTPException(411, "업로드 요청에 Content-Length가 필요합니다.")
            form = await request.form(max_files=1, max_fields=5)
            file = form.get("file")
            if not isinstance(file, UploadFile):
                raise HTTPException(400, "multipart 'file' 필드가 필요합니다.")
            name = _safe_filename(file.filename or filename)
            data = await file.read(MAX_UPLOAD_BYTES + 1)
            await file.close()
        elif ctype.startswith("application/pdf"):
            name = _safe_filename(filename)
            buf = bytearray()
            async for part in request.stream():
                buf.extend(part)
                if len(buf) > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "PDF는 30MB 이하만 올릴 수 있습니다.")
            data = bytes(buf)
        else:
            raise HTTPException(415, "multipart/form-data 또는 application/pdf로 올려 주세요.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "PDF는 30MB 이하만 올릴 수 있습니다.")
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, "PDF 파일(.pdf)만 올릴 수 있습니다.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(400, "PDF 형식이 아닌 파일입니다.")
        try:
            job = rag.workspace.upload(name, data)
        except ValueError as exc:  # 엔진 입력 검사 문장(고정 문구)
            raise HTTPException(400, str(exc)) from None
        return {"job_id": job["id"], "status": job["status"]}

    @app.patch("/api/documents/{document_id}")
    def patch_document(document_id: str, body: DocumentPatch) -> dict[str, Any]:
        if document_id not in rag.document_map():
            raise HTTPException(404, "문서를 찾을 수 없습니다.")
        try:
            rag.workspace.update_document(document_id, title=body.title, active=body.active, aliases=body.aliases)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return rag.document_map()[document_id]

    @app.get("/api/documents/{document_id}")
    def get_document(document_id: str) -> dict[str, Any]:
        row = rag.document_map().get(document_id)
        if row is None:
            raise HTTPException(404, "문서를 찾을 수 없습니다.")
        demo = rag.demo(document_id)
        return {**row, "pdf_available": bool(demo is not None and demo.pdf and demo.pdf.is_file())}

    @app.get("/api/documents/{document_id}/page-layouts")
    def get_page_layouts(document_id: str) -> list[dict[str, float]]:
        demo = _demo_or_404(document_id)
        return [{"width": layout["width"], "height": layout["height"]} for layout in demo.page_layouts]

    def _pdf_page_or_404(document_id: str, page: int):
        demo = _demo_or_404(document_id)
        if not 1 <= page <= rag.document_map()[document_id]["page_count"]:
            raise HTTPException(404, "페이지를 찾을 수 없습니다.")
        if not demo.pdf or not demo.pdf.is_file():
            raise HTTPException(404, "원본 PDF가 없습니다.")
        return demo

    @app.get("/api/documents/{document_id}/pages/{page}")
    def get_page(
        document_id: str,
        page: int,
        chunk_id: str | None = None,
        citation_focus: bool = False,
        highlight_block_id: list[str] | None = Query(default=None, max_length=MAX_CITATION_BLOCKS),
        highlight: int = Query(default=1, ge=0, le=1),
        scale: float = Query(default=1.5, ge=0.5, le=4.0),
    ) -> Response:
        demo = _pdf_page_or_404(document_id, page)
        bboxes: list[list[float]] = []
        if chunk_id:
            chunk = demo.lookup.get(chunk_id)
            if chunk is None:
                raise HTTPException(404, "청크를 찾을 수 없습니다.")
            if highlight:
                block_ids = (highlight_block_id or []) if citation_focus else highlight_block_id
                bboxes = chunk_bboxes(demo, chunk, page, block_ids)
        elif highlight and citation_focus and highlight_block_id:
            bboxes = chunk_bboxes(demo, {}, page, highlight_block_id)
        png = render_page_png(demo.pdf, page, scale, bboxes)
        headers = {"Cache-Control": "private, max-age=300"}
        if bboxes and citation_focus:
            import pymupdf

            layout = demo.page_layouts[page - 1]
            rotation = pymupdf.Matrix(*layout["transform"])
            first_y = min((pymupdf.Rect(bbox) * rotation).y0 for bbox in bboxes)
            focus = min(1.0, max(0.0, first_y / layout["height"]))
            headers["X-ReportAnchor-Page-Focus"] = f"{focus:.6f}"
        return Response(png, media_type="image/png", headers=headers)

    @app.get("/api/documents/{document_id}/pages/{page}/text-layer")
    def get_page_text_layer(document_id: str, page: int) -> JSONResponse:
        import pymupdf

        demo = _pdf_page_or_404(document_id, page)
        try:
            layer = extract_page_text_layer(demo.pdf, page)
        except (OSError, pymupdf.FileNotFoundError, pymupdf.FileDataError, IndexError):
            raise HTTPException(404, "원본 PDF를 열 수 없습니다.") from None
        return JSONResponse({"document_id": document_id, "page": page, **layer},
                            headers={"Cache-Control": "private, max-age=300"})

    @app.get("/api/documents/{document_id}/pages/{page}/region")
    def get_page_region(
        document_id: str,
        page: int,
        chunk_id: str | None = None,
        block_id: list[str] | None = Query(default=None),
        scale: float = Query(default=2.0, ge=0.5, le=4.0),
    ) -> Response:
        """인용된 블록 또는 청크의 이 쪽 원본 영역을 잘라 보여 준다."""
        if not block_id and chunk_id is None:
            raise HTTPException(422, "청크 ID 또는 블록 ID가 필요합니다.")
        try:
            demo = _demo_or_404(document_id)
            document = rag.document_map().get(document_id)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(404, "원본 PDF를 열 수 없습니다.") from None
        if document is None:
            raise HTTPException(404, "문서를 찾을 수 없습니다.")
        if not 1 <= page <= document["page_count"]:
            raise HTTPException(404, "페이지를 찾을 수 없습니다.")
        try:
            if not demo.pdf or not demo.pdf.is_file():
                raise HTTPException(404, "원본 PDF가 없습니다.")
            if block_id:
                bboxes = chunk_bboxes(demo, {}, page, block_id, require_all=True)
            else:
                chunk = demo.lookup.get(chunk_id)
                if chunk is None:
                    raise HTTPException(404, "청크를 찾을 수 없습니다.")
                bboxes = chunk_bboxes(demo, chunk, page)
            if not bboxes:
                raise HTTPException(404, "이 쪽에서 인용 영역을 찾지 못했습니다.")
            png = render_region_png(demo.pdf, page, bboxes, scale)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(404, "이 쪽에서 인용 영역을 찾지 못했습니다.") from None
        return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})

    @app.get("/api/documents/{document_id}/pages/{page}/text")
    def get_page_text(document_id: str, page: int) -> dict[str, Any]:
        demo = _demo_or_404(document_id)
        if not 1 <= page <= rag.document_map()[document_id]["page_count"]:
            raise HTTPException(404, "페이지를 찾을 수 없습니다.")
        return {"document_id": document_id, "page": page, "text": page_text(demo, page)}

    @app.get("/api/documents/{document_id}/chunks/{chunk_id}")
    def get_chunk(document_id: str, chunk_id: str) -> dict[str, Any]:
        demo = _demo_or_404(document_id)
        chunk = demo.lookup.get(chunk_id)
        if chunk is None:
            raise HTTPException(404, "청크를 찾을 수 없습니다.")
        return chunk_detail(demo, chunk, document_id)

    # ------------------------------------------------------------ 대화 세션
    sessions = state.store.sessions

    def _session_or_404(session_id: str) -> dict[str, Any]:
        session = sessions.get_session(session_id)
        if session is None:
            raise HTTPException(404, SESSION_NOT_FOUND)
        return session

    @app.get("/api/sessions")
    def list_sessions() -> dict[str, Any]:
        return {"sessions": sessions.list_sessions()}

    @app.post("/api/sessions", status_code=201)
    def create_session(body: SessionCreate) -> dict[str, Any]:
        return sessions.create_session(title=body.title, active_document_ids=list(dict.fromkeys(body.document_ids)),
                                       context_limit_tokens=settings.context_limit_tokens,
                                       buffer_ratio=settings.context_buffer_ratio)

    @app.get("/api/sessions/{session_id}")
    def session_detail(session_id: str, include_checkpoints: bool = False) -> dict[str, Any]:
        session = _session_or_404(session_id)
        active = build_active_context(sessions, session_id)
        budget = {key: active[key] for key in ("active_tokens", "threshold_tokens", "context_limit_tokens",
                                               "buffer_ratio", "needs_compaction")}
        if active["handoff_over_budget"]:
            budget.update({key: active[key] for key in ("handoff_over_budget", "handoff_tokens", "handoff_budget")})
        detail = {"session": session, "turns": sessions.list_turns(session_id), "compaction": active["compaction"],
                  "compaction_count": active["compaction_count"], "budget": budget,
                  "checkpoint_count": sessions.count_checkpoints(session_id)}
        if include_checkpoints:
            detail["checkpoints"] = sessions.list_checkpoints(session_id=session_id)
        return detail

    @app.get("/api/sessions/{session_id}/checkpoints")
    def session_checkpoints(session_id: str) -> dict[str, Any]:
        _session_or_404(session_id)
        return {"session_id": session_id, "checkpoints": sessions.list_checkpoints(session_id=session_id)}

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, Any]:
        with rag.submission_lock:
            outcome = rag.delete_session(session_id)
        if outcome == "not_found":
            raise HTTPException(404, SESSION_NOT_FOUND)
        if outcome == "busy":
            raise HTTPException(409, "답변을 만드는 중인 질문이 있어 대화를 삭제할 수 없습니다. 답변이 끝난 뒤 다시 시도해 주세요.")
        return {"deleted": True, "session_id": session_id}

    @app.patch("/api/sessions/{session_id}")
    def update_session(session_id: str, body: SessionPatch) -> dict[str, Any]:
        session = sessions.update_session(session_id, title=body.title, status=body.status)
        if session is None:
            raise HTTPException(404, SESSION_NOT_FOUND)
        return session

    @app.post("/api/sessions/{session_id}/compact")
    def compact_session(session_id: str) -> dict[str, Any]:
        _session_or_404(session_id)
        result = rag.compact_session(session_id)
        if result is None:
            raise HTTPException(409, "압축할 대화가 아직 없습니다.")
        return result

    # ------------------------------------------------------------ 잡·질의
    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = rag.query_job(job_id) or rag.upload_job(job_id) or sessions.get_job_snapshot(job_id)
        if job is None:
            raise HTTPException(404, "작업을 찾을 수 없습니다.")
        return {key: value for key, value in job.items() if not key.startswith("_")}

    @app.post("/api/queries", status_code=202)
    def create_query(body: QueryRequest) -> dict[str, Any]:
        if body.session_id is not None:
            _session_or_404(body.session_id)
        # 공백뿐인 QA 질문은 N-10 사전 검증이 LLM 없이 `needs_clarification`으로 종료한다.
        question = body.question.strip()
        if body.mode == "search" and not question:
            raise HTTPException(400, "검색어를 입력해 주세요.")
        doc_ids = list(dict.fromkeys(body.document_ids))
        if body.mode == "search" and not doc_ids:
            raise HTTPException(400, "검색할 문서를 선택해 주세요.")
        docs = rag.document_map()
        if any(d not in docs for d in doc_ids):
            raise HTTPException(400, "등록되지 않은 문서가 포함되어 있습니다.")
        if not all(docs[d]["active"] for d in doc_ids):
            raise HTTPException(400, "비활성 문서가 포함되어 있습니다.")
        payload = {"question": question, "document_ids": doc_ids, "mode": body.mode, "top_k": body.top_k,
                   "request_ref": body.request_ref or f"req_{uuid.uuid4().hex[:16]}",
                   "previous_job_id": body.previous_job_id, "previous_turn_job_id": body.previous_turn_job_id,
                   "conversation_history": [turn.model_dump(exclude_none=True) for turn in body.conversation_history],
                   "comparison_context": body.comparison_context.model_dump() if body.comparison_context else None}
        if body.session_id is not None:
            payload.update(session_id=body.session_id, raw_question=body.question, document_scope=[
                {field: docs[key][field] for field in ("document_id", "document_version", "title")} for key in doc_ids
            ])
        with rag.submission_lock:
            if body.session_id is not None:
                _session_or_404(body.session_id)  # 접수 직전에 대화가 삭제됐을 수 있다.
            return rag.submit_query(payload)

    # ------------------------------------------------------------ 플러그인
    # 관계 지도는 읽기 전용 플러그인이다. 꺼져 있으면 status만 enabled=false로 답하고 지도 요청은 막는다.
    app.include_router(chunk_graph.create_router(state))

    # ------------------------------------------------------------ 정적 SPA
    dist = settings.frontend_dist.resolve()
    data_root = settings.data_dir.resolve()
    index = (dist / "index.html").resolve()
    # index.html이 링크로 데이터 디렉터리나 정적 루트 밖을 가리키면 SPA를 서빙하지 않는다.
    if index.is_file() and index.is_relative_to(dist) and not index.is_relative_to(data_root):

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(404, "Not Found")
            target = (dist / full_path).resolve()
            # 데이터 디렉터리(H-02·PDF·DB)가 정적 루트 아래로 설정돼도 정적 서빙으로 읽히지 않게 한다.
            if target.is_relative_to(data_root):
                raise HTTPException(404, "Not Found")
            if full_path and target.is_file() and target.is_relative_to(dist):
                return FileResponse(target)
            return FileResponse(index)

    return app
