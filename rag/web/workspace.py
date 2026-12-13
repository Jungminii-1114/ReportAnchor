"""문서 목록·업로드·범위 선택과 비동기 검토 실행을 관리하는 로컬 어댑터."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

from rag.ingest.limits import MAX_PDF_PAGES
from rag.contracts import (ComparisonTask, ContextExpansionConfig, CriteriaReviewTask, DocumentRef, NodeResult,
                           RetrievalRequest, RoutedTask, is_search_only, is_table_figure_layer)
from rag.evidence_visual import visual_flags
from rag.nodes.draft_answer import DraftAnswerNode
from rag.nodes.get_source_context import anchored_table_cells, anchored_table_unit, build_chunk_lookup, get_source_context, load_block_lookup
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.nodes.verify_grounding import VerifyGroundingNode, _validate_client_config
from rag.retrieval.bm25 import (BM25Retriever, covered_by_native_text, evidence_candidates, is_native_text_chunk,
                                is_search_only_chunk, native_text_pages)
from rag.retrieval.profile import retrieval_profile
from rag.retrieval.tokenizer import tokenize
from rag.workflows.document_qa import DocumentQAWorkflow
from rag.workflows.comparative_analysis import ComparativeAnalysisWorkflow
from rag.workflows.criteria_review import MAX_CRITERIA, CriteriaReviewWorkflow
from rag.workflows.claim_verification import ClaimReviewTask, ClaimScope, ClaimVerificationWorkflow
from rag.workflows.document_summary import SummaryDocument, split_summary_and_amounts, summarize_document
from rag.workflows.summary_writer import (SUMMARY_CONFIG, GroundedSummaryWriter,
                                          OutputFormat, SummaryCache, SummaryCacheKey)
from rag.web.document_scope import ScopeDocument, document_names, extract_topic_terms
from rag.nodes._claim_guards import asks_for_whole_document
from rag.web.conversation import (audit_evidence, comparison_followup, evidence_question, is_followup,
                                  resolve_followup, summarize_evidence, summarize_searches)
from rag.web.comparison_context import (comparison_memory, describe_spec, followup_request, load_history,
                                        prepare_spec, rank_candidates)
from rag.web.chat import confirms_reference, conversational_reply, is_document_request, is_social, load_turns, lookup_history
from rag.web.query_router import route_question

ROOT = Path(__file__).resolve().parents[2]


# Older reviews supplied an explicit scope even for projections without table metadata.
_LEGACY_REVIEW_SCOPES = ("지출", "수입", "기관 전체")


def _table_scope(chunk, blocks):
    """Suggest a label for review. A caption or shared header cannot confirm aggregation scope."""
    context = chunk.get("table_context") or {}
    title = context.get("title")
    if isinstance(title, str) and title.strip():
        source = context.get("title_source")
        if source is None:
            return title.strip()
        block = blocks.get(source.get("block_id")) if isinstance(source, dict) else None
        if (block and not is_search_only(block) and block.get("pdf_page") in chunk["pdf_pages"]
                and (block.get("doc_id"), block.get("version_sha256")) == (chunk["doc_id"], chunk["version_sha256"])
                and title.strip() in block.get("text", "")):
            return title.strip()
    if not context.get("cells"):
        return None
    facts = anchored_table_cells(chunk, blocks)
    if not facts or len(facts) != len(context["cells"]):
        return None
    for axis in ("column_headers", "row_headers"):
        for level in zip(*(fact[axis] for fact in facts)):
            labels = {span.text.strip() for span in level}
            if len(labels) != 1:
                break
            label, = labels
            if not re.fullmatch(r"[’'‘]?\d+(?:년(?:도)?|분기|월|일)?", label):
                return label
    return None


def _valid_review_scope(scope, chunk, blocks):
    return scope is None or scope in _LEGACY_REVIEW_SCOPES or scope == _table_scope(chunk, blocks)


def _record_node(steps, node, result=None, *, status="success", error_code=None, **counts):
    """Collect only metadata for the current node transition."""
    step = steps.setdefault(node, {"run_count": 0, "status_counts": {}})
    step["run_count"] += 1
    errors = {error_code} if error_code else set()
    if result is not None:
        status = result.status
        if result.outcome:
            outcomes = step.setdefault("outcomes", [])
            if result.outcome not in outcomes:
                outcomes.append(result.outcome)
    if isinstance(result, NodeResult):
        for diagnostic in result.diagnostics.values():
            if diagnostic.error_code:
                errors.add(diagnostic.error_code)
            errors.update(item.error_code for item in diagnostic.failed_items)
        for data_key, count_key in (("candidates", "candidate_count"), ("evidence_items", "evidence_count"),
                                    ("claims", "claim_count"), ("checks", "check_count")):
            if (items := getattr(result.data, data_key, None)) is not None:
                counts[count_key] = len(items)
    if errors:
        step["error_codes"] = sorted(errors.union(step.get("error_codes", [])))
    status_counts = step["status_counts"]
    status_counts[status] = status_counts.get(status, 0) + 1
    for name, count in counts.items():
        step[name] = step.get(name, 0) + count


def _graph_node_steps(node, update):
    update = update or {}
    steps = {}
    if node == "N-03" and "records" in update:  # T-02 verifies all criteria in one graph node.
        for record in update["records"]:
            if (verified := record.get("n03")) is not None:
                _record_node(steps, node, verified)
        if not steps:
            _record_node(steps, node, status="skipped")
        return steps
    result = update.get("result") or next((item for item in update.values() if isinstance(item, NodeResult)), None)
    error = update.get("validation_error") or next(
        (item for item in reversed(update.get("errors", [])) if item.node == node), None)
    _record_node(steps, node, result, status="error" if error else "success",
                 error_code=error.error_code if error else None)
    return steps


class _ClaimSearchLog:
    """Observe T-04's retrieval result when it is appended, before source lookup."""

    def __init__(self, searches, report):
        self.searches = searches
        self.report = report

    def append(self, search):
        self.searches.append(search)
        self.report("N-01", search[1])


class _ReportingClaimVerification(ClaimVerificationWorkflow):
    """Report T-04 transitions via its search log and verifier without changing its review logic."""

    def __init__(self, *args, report, **kwargs):
        super().__init__(*args, **kwargs)
        self.report = report
        verify = self.verifier.run

        def report_verification(request_ref, draft, evidence, **options):
            if not self.context_reported:
                self.report("N-02")
            self.context_reported = True
            result = verify(request_ref, draft, evidence, **options)
            if result.status != "error" and not result.data.checks:
                self.report("N-03", status="error", error_code="CLAIM_VERIFICATION_FAILED")
            else:
                self.report("N-03", result)
            return result

        self.verifier.run = report_verification

    def _review(self, task, index, statement, searches):
        if index == 1:
            self.report("validate_input")
        self.context_reported = False
        previous_count = len(searches)
        finding = super()._review(task, index, statement, _ClaimSearchLog(searches, self.report))
        if not self.context_reported and len(searches) > previous_count and searches[-1][1].status != "error":
            if finding.error_stage == "N-02":
                self.report("N-02", status="error", error_code="SOURCE_CONTEXT_FAILED")
            else:
                self.report("N-02")
        return finding

    def _prepare(self, task, index, atom, searches, origin_refs):
        # 묶음 경로(원자 분해·2-4건 N-03)는 _review를 거치지 않으므로 검색·원문 조회를 여기서 보고한다.
        if isinstance(searches, _ClaimSearchLog):
            return super()._prepare(task, index, atom, searches, origin_refs)
        previous_count = len(searches)
        prepared = super()._prepare(task, index, atom, _ClaimSearchLog(searches, self.report), origin_refs)
        if len(searches) > previous_count and searches[-1][1].status != "error":
            if atom.error_stage == "N-02":
                self.report("N-02", status="error", error_code="SOURCE_CONTEXT_FAILED")
            else:
                self.report("N-02")
            self.context_reported = True  # 묶음 N-03 호출에서 N-02를 다시 보고하지 않는다
        return prepared

    def run(self, task, **options):
        self.context_reported = False
        if task.mode == "document_claims" or self.decompose or self.batch_size != 1:
            self.report("validate_input")
        result = super().run(task, **options)
        self.report("assemble_result", status=result.status, claim_count=len(result.findings))
        return result


def _context_source_spans(item, blocks):
    """Map an N-02 context window back to its source blocks for the viewer."""
    spans = []
    for span in item.context_spans:
        end = span.source_start + span.context_end - span.context_start
        spans.append(dict(block_id=span.block_id, start_char=span.source_start, end_char=end,
                          text=blocks[span.block_id]["text"][span.source_start:end],
                          source_locator=span.source_locator))
    return spans
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


def document_key(doc_id, version):
    return "d_" + hashlib.sha256((doc_id + ":" + version).encode()).hexdigest()[:24]



_TITLE_TEXT = re.compile(r"[가-힣A-Za-z]{2}")


def _cover_profile(path):
    """PDF 1-2쪽에서 표지 제목(가장 큰 글자 2단계)과 주제어 후보 줄(본문보다 큰 글자)을 뽑는다."""
    import pymupdf

    with pymupdf.open(path) as pdf:
        pages = []
        for index in range(min(2, pdf.page_count)):
            lines = []
            for block in pdf[index].get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    spans = [span for span in line.get("spans", []) if span.get("text", "").strip()]
                    text = re.sub(r"\s+", " ", "".join(span["text"] for span in spans)).strip()
                    if spans and _TITLE_TEXT.search(text) and len(text) <= 80:
                        lines.append((max(span["size"] for span in spans), line["bbox"][1], line["bbox"][0], text))
            pages.append(lines)
        toc = [title for level, title, *_ in pdf.get_toc() if level == 1][:8]
        meta_title = (pdf.metadata or {}).get("title") or ""
    sizes = sorted(size for lines in pages for size, *_ in lines)
    first = pages[0] if pages else []
    largest = max((size for size, *_ in first), default=0)
    body = sizes[len(sizes) // 2] if sizes else 0
    if body >= largest:
        body = sizes[0] if sizes else 0  # 줄이 적으면 중앙값이 제목 크기일 수 있다: 가장 작은 글자를 본문으로 본다
    tiers = sorted({round(size, 1) for size, *_ in first if size >= body * 1.3}, reverse=True)[:2]
    if not tiers and first and len(first) <= 3 and largest >= 18:
        tiers = [round(largest, 1)]  # 큰 글자만 있는 표지: 그 줄들이 제목이다(본문 크기 글자는 제목으로 보지 않음)
    title_lines = sorted((row for row in first if round(row[0], 1) in tiers), key=lambda row: (row[1], row[2]))[:4]
    content_title = " ".join(row[3] for row in title_lines) or None
    headings = [row[3] for lines in pages for row in sorted(lines, key=lambda r: -r[0]) if row[0] >= body * 1.15][:12]
    candidates = [content_title or "", meta_title, *toc, *headings]
    return dict(content_title=content_title, topic_terms=tuple(extract_topic_terms([c for c in candidates if c])))


class Workspace:
    def __init__(self, directory: Path, factory, *, seed=None, seed_paths=None,
                 pdf_python=None, context_config=None, draft_node=None,
                 extractor="pymupdf", vlm_args=None, ingest_timeout=180,
                 ocr_language="kor+eng", ocr_tessdata=None, vlm_fallback=False,
                 private_sink=None, allow_cloud_comparison: bool = False,
                 retrieval_mode: str = "bm25", embedder=None, reranker=None,
                 embed_cache_dir: Path | None = None, rrf_k: int = 60, job_listener=None,
                 vector_db_path: Path | None = None):
        self.directory = Path(directory).resolve()
        if retrieval_mode not in ("bm25", "dense", "hybrid"):
            raise ValueError("검색 모드는 bm25, dense, hybrid 중 하나여야 합니다.")
        self.retrieval_mode = retrieval_mode
        self.embedder = embedder
        self.reranker = reranker
        # 기본은 재생성 가능한 sqlite-vec 저장소이고, `.npy` 캐시는 호출자가 경로를 넘길 때만 쓴다.
        self.embed_cache_dir = Path(embed_cache_dir) if embed_cache_dir is not None else None
        self.vector_db_path = (Path(vector_db_path) if vector_db_path is not None
                               else self.directory / "vectors" / "vectors.db")
        self._vector_store = None
        self.rrf_k = rrf_k
        # private_sink(request_ref, kind, state): 검증 직전 원본 상태를 공개 jobs 밖에 보관하는 선택 훅.
        self.private_sink = private_sink
        self.job_listener = job_listener
        self.allow_cloud_comparison = allow_cloud_comparison
        self.directory.mkdir(parents=True, exist_ok=True)
        self.factory = factory
        self.pdf_python = str(pdf_python) if pdf_python else None
        if extractor not in ("pymupdf", "auto", "vlm", "table-figure"):
            raise ValueError("추출기는 pymupdf, auto, vlm, table-figure 중 하나여야 합니다.")
        self.extractor = extractor
        self.vlm_args = list(vlm_args or [])
        self.ocr_language = ocr_language
        self.ocr_tessdata = ocr_tessdata
        self.vlm_fallback = vlm_fallback
        self.ingest_timeout = ingest_timeout
        self.context_config = context_config or ContextExpansionConfig()
        self.draft_node = draft_node
        self.lock = threading.RLock()
        self.model_lock = threading.Lock()
        self.upload_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-ingest")
        self.qa_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-qa")
        # 긴 T-05 생성 요약은 별도 줄에서 돌려, 짧은 질의가 그 뒤에 줄 서지 않게 한다.
        # 두 줄은 모델 잠금을 나눠 쓰고, 요약은 Map 호출 사이마다 잠금을 내준다.
        self.summary_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-summary")
        self.summary_cache = SummaryCache()
        self._model_waiting = 0  # model_lock을 기다리는 작업 수(긴 요약이 양보할지 판단)
        self._pdf_meta = OrderedDict()
        self._profiles = OrderedDict()
        self._profile_lock = threading.Lock()  # 같은 표지를 동시에 두 번 읽지 않는다
        self.jobs = OrderedDict()
        self.demos = {}
        self.indexes = OrderedDict()
        self.sessions = OrderedDict()
        self.review_revision = 0
        self.review_pdf_hashes = {}
        catalog = self.directory / "catalog.json"
        if catalog.exists():
            value = json.loads(catalog.read_text(encoding="utf-8"))
            if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
                raise ValueError("자료함 목록 파일의 형식을 확인하세요.")
            self.records = {row["id"]: row for row in value}
            for key, row in self.records.items():
                if not re.fullmatch(r"d_[a-f0-9]{24}", key) or row.get("kind") not in ("upload", "seed"):
                    raise ValueError("자료함 식별자 형식을 확인하세요.")
                if row["kind"] == "upload":
                    for field in ("chunks", "blocks", "pdf"):
                        self._owned_path(row[field])
        else:
            self.records = {}
        # Seed paths come from the CLI, never from the browser or catalog.
        self.seed_paths = seed_paths
        self.seed_key = None
        if seed is not None:
            key = document_key(seed.doc_id, seed.version)
            self.seed_key = key
            old = self.records.get(key, {})
            details = seed.info()
            self.records[key] = dict(id=key, kind="seed", title=old.get("title", details["pdf_name"] or details["title"]),
                active=old.get("active", True), doc_id=seed.doc_id, version=seed.version,
                page_count=details["page_count"], chunk_count=details["chunk_count"],
                block_count=details["block_count"], created_at=old.get("created_at", self._now()))
            if review_count := sum(bool(chunk.get("review_required")) for chunk in seed.chunks):
                self.records[key].update(extractor="nw-vlm-pipeline", review_chunks=review_count)
            if "human_approvals" in old:
                self.records[key]["human_approvals"] = old["human_approvals"]
            self.demos[key] = seed
        self._save()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def _owned_path(self, relative):
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError("자료함 경로가 올바르지 않습니다.")
        path = (self.directory / relative).resolve()
        if not path.is_relative_to(self.directory) or path == self.directory:
            raise ValueError("자료함 바깥의 파일은 사용할 수 없습니다.")
        return path

    def _save(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.directory, delete=False) as stream:
            path = Path(stream.name)
            json.dump(list(self.records.values()), stream, ensure_ascii=False, indent=2)
        os.replace(path, self.directory / "catalog.json")

    def close(self):
        self.upload_pool.shutdown(wait=True, cancel_futures=True)
        self.qa_pool.shutdown(wait=True, cancel_futures=True)
        self.summary_pool.shutdown(wait=True, cancel_futures=True)
        if self._vector_store is not None:
            self._vector_store.close()

    def _dense_vector_store(self):
        if self._vector_store is None:
            from rag.retrieval.vector_store import SqliteVecStore

            self._vector_store = SqliteVecStore(self.vector_db_path)
        return self._vector_store

    def _active_scopes(self):
        # 교체된 기본 자료(현재 seed_key가 아닌 seed 행)는 요청할 수 없으므로 활성 범위에서 뺀다.
        return {(row["doc_id"], row["version"]) for key, row in self.records.items()
                if row.get("active", True) and row.get("doc_id") and row.get("version")
                and (row.get("kind") == "upload" or key == self.seed_key)}

    def _uses_vector_store(self):
        return self.retrieval_mode != "bm25" and self.embedder is not None and self.embed_cache_dir is None

    def _drop_vectors(self, operation, *args):
        # 벡터 저장소는 청크에서 다시 만들 수 있으므로 정리 실패가 자료 작업을 막지 않는다.
        if not self._uses_vector_store():
            return
        self._dense_vector_store()
        from rag.retrieval.vector_store import VectorStoreError

        try:
            getattr(self._vector_store, operation)(*args)
        except VectorStoreError:
            pass

    def generation_info(self):
        node = self.draft_node
        return dict(enabled=node is not None, model=node.model if node else None,
                    provider=node.provider if node else "local", semantic_verification="available_in_t01",
                    data_handling=("클라우드 모드: 질문과 선택한 원문을 Ollama Cloud로 전송합니다."
                        if node and node.provider == "cloud" else "자료 저장·검색·기본 모델 처리는 로컬 환경을 사용합니다."))

    def list_documents(self):
        with self.lock:
            visible = [self._public(row) for key, row in self.records.items()
                       if row["kind"] == "upload" or key == self.seed_key]
        return dict(documents=visible, generation=self.generation_info(),
                    upload=dict(enabled=bool(self.pdf_python), max_bytes=MAX_UPLOAD_BYTES, max_pages=MAX_PDF_PAGES),
                    context_config=asdict(self.context_config))

    @staticmethod
    def _public(row):
        fields = ("id", "kind", "title", "active", "doc_id", "version", "page_count", "chunk_count", "block_count",
                  "created_at", "no_native_text_pages", "extractor", "review_chunks",
                  "ocr_pages", "ocr_unavailable_pages", "extraction_notice", "table_count", "figure_count", "vlm",
                  "original_filename", "aliases")
        return {key: deepcopy(row[key]) for key in fields if key in row}

    def _record(self, key, *, active=True):
        if not isinstance(key, str) or key not in self.records:
            raise ValueError("자료를 찾을 수 없습니다.")
        row = self.records[key]
        if row["kind"] == "seed" and key != self.seed_key:
            raise ValueError("현재 서버에 연결되지 않은 기본 자료입니다.")
        if active and not row["active"]:
            raise ValueError("목록에서 제외된 자료입니다. 복원 후 사용하세요.")
        return row

    def update_document(self, key, *, title=None, active=None, aliases=None):
        with self.lock:
            row = self._record(key, active=False)
            if title is not None:
                if not isinstance(title, str) or not title.strip() or len(title) > 120:
                    raise ValueError("자료 이름은 1~120자로 입력하세요.")
            # 모든 입력을 먼저 검사한 뒤 바꾼다. 하나라도 거부되면 자료 목록은 그대로다.
            if aliases is not None and (not isinstance(aliases, list) or len(aliases) > 8 or any(
                    not isinstance(alias, str) or not 0 < len(alias.strip()) <= 40 for alias in aliases)):
                raise ValueError("별칭은 1-40자로 최대 8개까지 입력하세요.")
            if active is not None and type(active) is not bool:
                raise ValueError("자료 상태가 올바르지 않습니다.")
            before = dict(row)
            if title is not None:
                # 제목을 바꿔도 처음 이름은 남겨 "H5 문서" 같은 지칭이 계속 맞게 한다.
                row.setdefault("original_filename", row["title"])
                row["title"] = title.strip()
            if aliases is not None:
                row["aliases"] = list(dict.fromkeys(alias.strip() for alias in aliases))
            if active is not None:
                row["active"] = active
            try:
                self._save()
            except Exception:
                row.clear()
                row.update(before)  # 저장에 실패하면 메모리 목록도 되돌린다
                raise
            if active is False and row.get("doc_id") and row.get("version"):
                self._drop_vectors("delete_scope", row["doc_id"], row["version"])
            return self._public(row)

    def demo(self, key):
        with self.lock:
            row = self._record(key)
            if key not in self.demos:
                self.demos[key] = self.factory(self._owned_path(row["chunks"]), self._owned_path(row["blocks"]),
                    self._owned_path(row["pdf"]), pdf_python=Path(self.pdf_python) if self.pdf_python else None,
                    context_config=self.context_config, draft_node=self.draft_node)
                self.demos[key].page_count_override = row["page_count"]
            self.demos[key].draft_node = self.draft_node
            return self.demos[key]

    def info(self, key=None):
        with self.lock:
            if key is None:
                key = next((row["id"] for row in self.list_documents()["documents"] if row["active"]), None)
            if key is None:
                return dict(document_key=None, title="나의 자료함", page_count=0, chunk_count=0,
                    block_count=0, pdf_available=False, generation=self.generation_info(),
                    context_config=asdict(self.context_config))
            row = self._record(key)
            result = self.demo(key).info()
            result.update(document_key=key, title=row["title"], pdf_name=row["title"], generation=self.generation_info(),
                          extractor=row.get("extractor", "pymupdf"))
            return result

    def preview(self, key, page, chunk_id=None, highlight=True):
        demo = self.demo(key)
        if chunk_id:
            return demo.preview(chunk_id, page, highlight)
        return demo.page(page)

    def configure_model(self, model, provider="local", client=None):
        if not isinstance(model, str) or not model.strip() or len(model) > 200:
            raise ValueError("설치된 Ollama 모델 이름을 입력하세요.")
        if provider not in ("local", "cloud"):
            raise ValueError("모델 실행 방식을 확인하세요.")
        if client is not None:
            # 주입 클라이언트(예: 앱의 모델 관리자)가 주소·인증을 담당한다.
            node = DraftAnswerNode(model.strip(), client.base_url, provider=provider, api_key=client.api_key,
                                   timeout=client.timeout, client=client)
        else:
            node = DraftAnswerNode(model.strip(), "https://ollama.com" if provider == "cloud" else "http://localhost:11434",
                provider=provider, api_key=os.environ.get("OLLAMA_API_KEY") if provider == "cloud" else None)
        try:
            _validate_client_config(node.client)
        except (TypeError, ValueError):
            raise ValueError("모델 설정을 확인하세요. Cloud는 서버의 OLLAMA_API_KEY가 필요합니다.") from None
        with self.model_lock, self.lock:
            self.draft_node = node
            self.sessions.clear()
            for demo in self.demos.values():
                demo.draft_node = node
                demo.sessions.clear()
        return self.generation_info()

    def _new_job(self, kind):
        with self.lock:
            running = sum(job["status"] in ("queued", "running") for job in self.jobs.values())
            if running >= 4:
                raise ValueError("처리 중인 작업이 많습니다. 현재 작업이 끝난 뒤 다시 시도하세요.")
            while len(self.jobs) >= 32:
                done = next((key for key, job in self.jobs.items() if job["status"] not in ("queued", "running")), None)
                if done is None:
                    break
                del self.jobs[done]
            key = uuid4().hex
            self.jobs[key] = dict(id=key, kind=kind, status="queued", stage="대기 중", started_at=time.monotonic())
            return key

    def job(self, key):
        with self.lock:
            if key not in self.jobs:
                raise ValueError("작업이 만료되었습니다. 다시 실행하세요.")
            result = deepcopy(self.jobs[key])
            result["elapsed_ms"] = round((time.monotonic() - result.pop("started_at")) * 1000)
            return result

    def _update_job(self, key, *, node_steps=None, **kwargs):
        with self.lock:
            self.jobs[key].update(kwargs)
        if self.job_listener is not None:
            try:
                if node_steps:
                    kwargs["node_steps"] = node_steps
                self.job_listener(key, dict(kwargs))
            except Exception:
                pass

    def _report_node(self, key, node, result=None, **state):
        if self.job_listener is not None:
            steps = {}
            _record_node(steps, node, result, **state)
            self._update_job(key, node_steps=steps)

    def upload(self, filename, content):
        if not self.pdf_python:
            raise ValueError("PDF 업로드에는 PyMuPDF 환경이 필요합니다. --pdf-python을 지정하세요.")
        if (not isinstance(filename, str) or not filename.lower().endswith(".pdf")
                or any(char in filename for char in ("/", "\\", "\x00")) or len(filename) > 180):
            raise ValueError("PDF 파일 이름을 확인하세요.")
        if not 0 < len(content) <= MAX_UPLOAD_BYTES or b"%PDF-" not in content[:1024]:
            raise ValueError("30MB 이하의 올바른 PDF 파일을 사용하세요.")
        version = hashlib.sha256(content).hexdigest()
        key = self._new_job("upload")
        with self.lock:
            existing = next((row for row in self.records.values() if row.get("version") == version
                             and (row["kind"] == "upload" or row["id"] == self.seed_key)), None)
            if existing:
                existing["active"] = True
                self._save()
                result = self._public(existing)
        if existing:
            self._update_job(key, status="completed", stage="이미 등록된 자료", result=result)
            return self.job(key)
        self.upload_pool.submit(self._upload_worker, key, filename, content, version)
        return self.job(key)

    def _upload_worker(self, key, filename, content, version):
        temporary = Path(tempfile.mkdtemp(prefix=".upload-", dir=self.directory))
        try:
            stage = ("PDF 레이아웃·표·이미지 추출 중" if self.extractor in ("vlm", "table-figure")
                     else "PDF 텍스트 추출·청킹 중")
            self._update_job(key, status="running", stage=stage)
            pdf = temporary / "document.pdf"
            pdf.write_bytes(content)
            folder = self.directory / ("pdf_" + version)
            command = [self.pdf_python, str(ROOT / "scripts/ingest_uploaded_pdf.py"),
                "--pdf", str(pdf), "--out", str(temporary), "--final-pdf", str(folder / "document.pdf"),
                "--extractor", self.extractor]
            if self.extractor == "vlm":
                command += [f"--vlm-arg={value}" for value in self.vlm_args]
            if self.extractor in ("vlm", "table-figure"):
                command += ["--vlm-timeout", str(self.ingest_timeout)]
            use_vlm_fallback = self.extractor == "vlm" and self.vlm_fallback
            if use_vlm_fallback:
                command.append("--vlm-fallback")
            if self.extractor in ("auto", "table-figure") or use_vlm_fallback:
                command += ["--ocr-language", self.ocr_language]
                if self.ocr_tessdata:
                    command += ["--ocr-tessdata", self.ocr_tessdata]
            # NW가 전체 제한에 도달해도 로컬 OCR/기본 색인을 만들 시간이 필요하다.
            fallback_window = 180 if use_vlm_fallback else 0
            process = subprocess.run(command, capture_output=True, timeout=self.ingest_timeout + fallback_window + 60)
            try:
                stdout_text = process.stdout.decode("utf-8") if isinstance(process.stdout, bytes) else process.stdout
                try:
                    report = json.loads(stdout_text)
                except ValueError:
                    # Docling 등 외부 라이브러리가 표준 출력에 경고 줄을 섞어 내더라도 마지막 JSON 응답 줄을 읽는다.
                    lines = [line.strip() for line in stdout_text.splitlines() if line.strip()]
                    if not lines:
                        raise
                    report = json.loads(lines[-1])
                if not isinstance(report, dict):
                    raise ValueError("응답이 JSON 객체가 아닙니다.")
            except (ValueError, UnicodeError):
                raise ValueError("PDF 처리에 실패했습니다. PyMuPDF 환경과 파일을 확인하세요.") from None
            if process.returncode or report.get("status") != "success":
                raise ValueError(report.get("error", "PDF를 처리하지 못했습니다."))
            data = report["data"]
            if data.get("version") != version:
                raise ValueError("업로드한 PDF와 추출 결과의 버전이 일치하지 않습니다.")
            self._update_job(key, stage="검색 색인 준비 중")
            doc_key = document_key(data["doc_id"], data["version"])
            with self.lock:
                duplicate = doc_key in self.records
                if duplicate:
                    self.records[doc_key]["active"] = True
                else:
                    if folder.exists():
                        raise ValueError("이전 업로드 파일이 남아 있습니다. 자료함 저장 경로를 확인하세요.")
                    os.replace(temporary, folder)
                    row = dict(id=doc_key, kind="upload", title=filename, original_filename=filename, active=True,
                        pdf=str((folder / "document.pdf").relative_to(self.directory)),
                        chunks=str((folder / data["chunks"]).relative_to(self.directory)),
                        blocks=str((folder / data["blocks"]).relative_to(self.directory)),
                        created_at=self._now(), doc_id=data["doc_id"], version=version,
                        page_count=data["page_count"], chunk_count=data["chunk_count"], block_count=data["block_count"],
                        no_native_text_pages=data["no_native_text_pages"],
                        extractor=data.get("extractor", "pymupdf"), review_chunks=data.get("review_chunks", 0),
                        ocr_pages=data.get("ocr_pages", []), ocr_unavailable_pages=data.get("ocr_unavailable_pages", []),
                        extraction_notice=data.get("extraction_notice"))
                    row.update({field: data[field] for field in ("table_count", "figure_count", "vlm") if field in data})
                    self.records[doc_key] = row
                    try:
                        self.demo(doc_key)
                    except Exception:
                        del self.records[doc_key]
                        shutil.rmtree(folder)
                        raise ValueError("텍스트는 추출했지만 검색 색인을 만들지 못했습니다.") from None
                self._save()
                result = self._public(self.records[doc_key])
            stage = "이미 등록된 자료" if duplicate else "자료 추가 완료"
            self._update_job(key, status="completed", stage=stage, result=result)
        except (ValueError, subprocess.SubprocessError, OSError) as error:
            message = str(error) if isinstance(error, ValueError) else "PDF 처리 시간이 초과되었거나 저장하지 못했습니다."
            self._update_job(key, status="error", stage="추가 실패", error=message)
        except Exception:
            self._update_job(key, status="error", stage="추가 실패", error="자료를 추가하지 못했습니다.")
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    @staticmethod
    def _review_fingerprint(demo, chunk):
        spans = chunk["source_spans"]
        blocks = [(s["block_id"], demo.blocks[s["block_id"]]["text"], demo.blocks[s["block_id"]]["source_locator"])
                  for s in spans]
        payload = (chunk["doc_id"], chunk["version_sha256"], chunk["chunk_id"], chunk["text"],
                   chunk.get("search_text"), spans, blocks, chunk.get("table_context"))
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _review_pdf_matches(self, key, demo):
        if not demo.pdf:
            return False
        try:
            stat = demo.pdf.stat()
            signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            cached = self.review_pdf_hashes.get(key)
            if cached is None or cached[0] != signature:
                with demo.pdf.open("rb") as pdf:
                    cached = (signature, hashlib.file_digest(pdf, "sha256").hexdigest())
                self.review_pdf_hashes[key] = cached
            return cached[1] == demo.version
        except OSError:
            return False

    def _review_approvals(self, key, demo):
        approvals = self.records.get(key, {}).get("human_approvals", {})
        if not isinstance(approvals, dict) or not approvals or not self._review_pdf_matches(key, demo):
            return {}
        restored = {}
        for chunk_id, approval in approvals.items():
            chunk = demo.lookup.get(chunk_id)
            if (not isinstance(approval, dict) or not chunk or not chunk.get("review_required")
                    or is_search_only_chunk(chunk, demo.blocks)
                    or approval.get("fingerprint") != self._review_fingerprint(demo, chunk)):
                continue
            scope = approval.get("table_scope")
            if not _valid_review_scope(scope, chunk, demo.blocks):
                continue
            # Earlier inferred labels had no confirmation flag. Preserve the review
            # without treating such a label as a reviewer-confirmed scope.
            if scope and scope not in _LEGACY_REVIEW_SCOPES and approval.get("table_scope_confirmed") is not True:
                approval = dict(approval, table_scope=None)
            restored[chunk_id] = approval
        return restored

    @staticmethod
    def _review_lines(demo, chunk):
        if facts := anchored_table_cells(chunk, demo.blocks):
            cells = {(span.start_char, span.end_char): span for fact in facts
                     for span in [fact["value"], *fact["row_headers"], *fact["column_headers"]]}
            if unit := anchored_table_unit(chunk, demo.blocks):
                # The approver sees the unit label that answers will carry with these cells.
                cells = {(unit.block_id, unit.start_char): unit, **cells}
            return [dict(id=index, text=span.text, block_id=span.block_id, start_char=span.start_char,
                         end_char=span.end_char, source_locator=span.source_locator)
                    for index, span in enumerate(cells.values())]
        lines = []
        if len(chunk["source_spans"]) != 1:
            return lines
        span, = chunk["source_spans"]
        block = demo.blocks[span["block_id"]]
        locator = block["source_locator"]
        if locator.get("type") != "pdf_page_bbox":
            return lines
        start = span["start_char"]
        for raw in block["text"][start:span["end_char"]].splitlines(keepends=True):
            text = raw.strip()
            if text:
                left = start + len(raw) - len(raw.lstrip())
                lines.append(dict(id=len(lines), text=text, block_id=span["block_id"], start_char=left,
                                  end_char=left + len(text), source_locator=locator))
            start += len(raw)
        return lines

    def _review_focus_regions(self, demo, chunk, requested):
        if requested is None or requested == []:
            return []
        if not isinstance(requested, list) or len(requested) > 32:
            raise ValueError("원문에서 표시할 줄은 최대 32개까지 고를 수 있습니다.")
        lines = self._review_lines(demo, chunk)
        selected = {}
        for region in requested:
            index = region.get("line") if isinstance(region, dict) else None
            if type(index) is not int or not 0 <= index < len(lines) or index in selected:
                raise ValueError("표시할 추출 줄을 확인하세요.")
            bbox = region.get("bbox")
            if (not isinstance(bbox, list) or len(bbox) != 4
                    or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in bbox)
                    or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
                raise ValueError("원문 페이지 안에서 표시할 상자를 선택하세요.")
            row = lines[index]
            locator = row["source_locator"]
            layout = demo.page_layouts[locator["pdf_page"] - 1]
            a, b, c, d, e, f = layout["transform"]
            det = a * d - b * c
            corners = []
            for x in (bbox[0], bbox[2]):
                for y in (bbox[1], bbox[3]):
                    u, v = x * layout["width"] - e, y * layout["height"] - f
                    corners.append(((d*u - c*v)/det, (a*v - b*u)/det))
            xs, ys = zip(*corners)
            within = [min(xs), min(ys), max(xs), max(ys)]
            boundary = locator["bbox"]
            if (within[0] < boundary[0] - 1 or within[1] < boundary[1] - 1
                    or within[2] > boundary[2] + 1 or within[3] > boundary[3] + 1):
                raise ValueError("초록색으로 표시된 원문 추출 영역 안에서 줄 또는 셀을 골라주세요.")
            selected[index] = dict(row, bbox=bbox, source_locator=dict(locator, bbox=within))
        return list(selected.values())

    def review_queue(self, key, *, page=None, offset=0, status="pending"):
        if (status not in {"pending", "approved", "all"} or type(offset) is not int or offset < 0
                or (page is not None and (type(page) is not int or page < 1))):
            raise ValueError("검토 상태와 페이지 범위를 확인하세요.")
        with self.lock:
            demo = self.demo(key)
            approvals = self._review_approvals(key, demo)
            counts = {}
            visible = []
            for chunk in demo.chunks:
                if not chunk.get("review_required") or is_search_only_chunk(chunk, demo.blocks):
                    continue
                pending = chunk["chunk_id"] not in approvals
                if status == "pending" and not pending or status == "approved" and pending:
                    continue
                for pdf_page in chunk["pdf_pages"]:
                    counts[pdf_page] = counts.get(pdf_page, 0) + 1
                if page is None or page in chunk["pdf_pages"]:
                    visible.append(chunk)
            visible.sort(key=lambda chunk: (chunk["pdf_pages"][0], chunk["chunk_id"]))
            entries = []
            for chunk in visible[offset:offset + 8]:
                spans = chunk["source_spans"]
                entries.append(dict(document_key=key, title=self.records[key]["title"], chunk_id=chunk["chunk_id"],
                    text=chunk["text"], pages=chunk["pdf_pages"], review_required=chunk["chunk_id"] not in approvals,
                    suggested_table_scope=_table_scope(chunk, demo.blocks),
                    human_review=approvals.get(chunk["chunk_id"]), fingerprint=self._review_fingerprint(demo, chunk),
                    focus_lines=[dict(id=line["id"], text=line["text"])
                                 for line in self._review_lines(demo, chunk)],
                    source_spans=[dict(block_id=s["block_id"], source_locator=demo.blocks[s["block_id"]]["source_locator"])
                                  for s in spans], text_origin=chunk.get("text_origin")))
            return dict(page=page, offset=offset, total=len(visible), status=status, entries=entries,
                        pages=[dict(page=n, count=counts[n]) for n in sorted(counts)])

    def decide_review(self, key, chunk_id, fingerprint, approved, *, table_scope=None, focus_regions=None):
        if type(approved) is not bool:
            raise ValueError("검토 판정 또는 표의 범위가 올바르지 않습니다.")
        with self.model_lock, self.lock:
            demo = self.demo(key)
            chunk = demo.lookup.get(chunk_id) if isinstance(chunk_id, str) else None
            if chunk and is_search_only_chunk(chunk, demo.blocks):
                raise ValueError("검색 전용 항목은 원문 근거로 승인할 수 없습니다.")
            if not chunk or not chunk.get("review_required") or fingerprint != self._review_fingerprint(demo, chunk):
                raise ValueError("검토 대상이 바뀌었습니다. 내용을 다시 열어 원문을 확인하세요.")
            if not _valid_review_scope(table_scope, chunk, demo.blocks):
                raise ValueError("검토 판정 또는 표의 범위가 올바르지 않습니다.")
            original = self.records[key].get("human_approvals", {})
            approvals = dict(original)
            if approved:
                if not self._review_pdf_matches(key, demo):
                    raise ValueError("추출에 사용한 원문 PDF와 현재 PDF가 일치해야 승인할 수 있습니다.")
                if len(chunk["pdf_pages"]) != 1 or not chunk["source_spans"] or any(
                    demo.blocks[s["block_id"]]["source_locator"].get("type") != "pdf_page_bbox"
                    for s in chunk["source_spans"]
                ):
                    raise ValueError("PDF 원문 영역과 연결된 추출만 승인할 수 있습니다.")
                focus = self._review_focus_regions(demo, chunk, focus_regions)
                approvals[chunk_id] = dict(fingerprint=fingerprint, approved_at=self._now(), table_scope=table_scope)
                if table_scope is not None and table_scope not in _LEGACY_REVIEW_SCOPES:
                    approvals[chunk_id]["table_scope_confirmed"] = True
                if focus:
                    approvals[chunk_id]["focus_regions"] = focus
            else:
                approvals.pop(chunk_id, None)
            self.records[key]["human_approvals"] = approvals
            try:
                self._save()
            except OSError:
                self.records[key]["human_approvals"] = original
                raise
            self.review_revision += 1
            self.indexes.clear()
            self.sessions.clear()
            return dict(chunk_id=chunk_id, human_review=approvals.get(chunk_id))

    def _selected_demos(self, ids):
        if not isinstance(ids, list) or not ids or len(ids) > 20 or any(not isinstance(key, str) for key in ids):
            raise ValueError("검색할 자료를 1~20개 선택하세요.")
        with self.lock:
            return [(key, self.demo(key)) for key in dict.fromkeys(ids)]

    def _inputs(self, ids, source_mode="all", *, approval_snapshot=None):
        with self.lock:
            demos = self._selected_demos(ids)
            approvals = {ref: value for key, demo in demos
                         for ref, value in self._review_approvals(key, demo).items()}
            if approval_snapshot is not None and source_mode != "review":
                approval_snapshot.update(deepcopy(approvals))
            approval_key = tuple(sorted((ref, entry["fingerprint"]) for ref, entry in approvals.items()))
            cache_key = (self.retrieval_mode, source_mode, tuple(sorted(key for key, _ in demos)), approval_key)
            if cache_key not in self.indexes:
                index_chunks = []
                for _, demo in demos:
                    if source_mode == "all":
                        index_chunks.extend(demo.chunks)
                        continue
                    eligible = [c for c in demo.chunks if not is_search_only_chunk(c, demo.blocks)]
                    # 이슈 #56: 승인 여부로 답변 근거를 막지 않는다. 원문 텍스트가 이미 있는 쪽의 OCR·VLM 보완본만
                    # (승인되지 않았으면) 답변 인덱스에서 빼고 검토 목록에 남긴다.
                    native_pages = native_text_pages(eligible)
                    has_native = any(is_native_text_chunk(c) for c in eligible)
                    duplicate = {c["chunk_id"] for c in eligible
                                 if covered_by_native_text(c, native_pages, has_native) and c["chunk_id"] not in approvals}
                    if source_mode == "primary":
                        index_chunks.extend(c for c in eligible if c["chunk_id"] not in duplicate)
                    elif source_mode == "review":
                        index_chunks.extend(c for c in eligible if c["chunk_id"] in duplicate)
                    else:
                        index_chunks.extend(eligible)
                indexed_scope = (frozenset((demo.doc_id, demo.version) for _, demo in demos)
                                 if source_mode != "all" else None)
                if self.retrieval_mode == "bm25" or self.embedder is None:
                    self.indexes[cache_key] = BM25Retriever(index_chunks, indexed_scope=indexed_scope)
                else:
                    from rag.retrieval.hybrid import build_retriever

                    if self.embed_cache_dir is not None:
                        from rag.retrieval.dense import EmbeddingCache

                        vectors = EmbeddingCache(self.embed_cache_dir)
                    else:
                        vectors = self._dense_vector_store()
                        # 목록에서 빠졌거나 교체된 자료 버전의 벡터를 새 검색기를 만들 때 정리한다.
                        self._drop_vectors("delete_stale", self._active_scopes()
                                           | {(demo.doc_id, demo.version) for _, demo in demos})
                    self.indexes[cache_key] = build_retriever(
                        index_chunks, mode=self.retrieval_mode, embedder=self.embedder,
                        cache=vectors, reranker=self.reranker,
                        indexed_scope=indexed_scope, rrf_k=self.rrf_k)
                while len(self.indexes) > 4:
                    self.indexes.popitem(last=False)
            retriever = self.indexes[cache_key]
        chunks = {chunk_id: chunk for _, demo in demos for chunk_id, chunk in demo.lookup.items()}
        blocks = {block_id: block for _, demo in demos for block_id, block in demo.blocks.items()}
        scope = [DocumentRef(demo.doc_id, demo.version) for _, demo in demos
                 if source_mode != "review" or any(c.get("review_required") and not is_search_only_chunk(c, demo.blocks)
                                                   for c in demo.chunks)]
        return demos, retriever, chunks, blocks, scope

    def _retrieval_profile(self, bm25_profile="bm25-baseline-v1"):
        if self.embedder is None:
            return bm25_profile
        return retrieval_profile(self.retrieval_mode, bm25_profile)

    def _review_sources(self, demos, query, top_k, request_ref, tokens):
        ids = [key for key, demo in demos if any(c.get("review_required") and not is_search_only_chunk(c, demo.blocks)
                                                for c in demo.chunks)]
        if not ids:
            return []
        selected, retriever, chunks, blocks, scope = self._inputs(ids, "review")
        request = RetrievalRequest(request_ref, query, scope, self._retrieval_profile("bm25-review-v1"))
        retrieval = retrieve_evidence(request, retriever, top_k=top_k)
        context = get_source_context(retrieval.data, chunks, blocks, document_scope=scope,
                                     config=self.context_config) if retrieval.data else None
        return self._sources(selected, retrieval, context, tokens)

    @staticmethod
    def _validate_query(query, top_k):
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError("질문을 1~4,000자로 입력하세요.")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("검색 결과 수는 1~10개로 선택하세요.")

    def _sources(self, demos, retrieval, context, tokens, *, include_search_only=False):
        if not retrieval or not retrieval.data:
            return []
        items = {item.chunk_id: item for item in context.data.evidence_items} if context and context.data else {}
        by_identity = {(demo.doc_id, demo.version): (key, demo) for key, demo in demos}
        result = []
        for candidate in retrieval.data.candidates:
            key, demo = by_identity[(candidate.document_id, candidate.document_version)]
            item = items.get(candidate.chunk_id)
            search_only = is_search_only_chunk(demo.lookup[candidate.chunk_id], demo.blocks)
            if not (include_search_only if search_only else item is not None):
                continue
            source = demo.source_for_candidate(candidate, item, tokens)
            source.update(document_key=key, title=self.records[key]["title"])
            result.append(source)
        return result

    def search(self, query, top_k, ids, *, include_search_only=True):
        self._validate_query(query, top_k)
        started = time.monotonic()
        approvals = {}
        with self.lock:
            review_revision = self.review_revision
            demos, retriever, chunks, blocks, scope = self._inputs(
                ids, "all" if include_search_only else "evidence", approval_snapshot=approvals)
        request = RetrievalRequest("ui_" + uuid4().hex[:16], query, scope, self._retrieval_profile())
        result = retrieve_evidence(request, retriever, top_k=top_k)
        context = None
        if result.data:
            evidence = evidence_candidates(result.data, chunks, blocks)
            context = get_source_context(evidence, chunks, blocks, document_scope=scope,
                                         config=self.context_config, human_approvals=approvals)
        tokens = tokenize(query)
        with self.lock:
            if review_revision == self.review_revision and context is not None and context.data is not None:
                self.sessions[request.request_ref] = dict(question=query, context=context, draft=None)
                while len(self.sessions) > 16:
                    self.sessions.popitem(last=False)
        return dict(kind="search", query=query, request_ref=request.request_ref, document_ids=ids,
            query_tokens=tokens, retrieval=asdict(result), source_context=asdict(context) if context else None,
            evidence_report=summarize_searches([(None, result)], chunks,
                {(demo.doc_id, demo.version): (key, self.records[key]["title"]) for key, demo in demos}),
            sources=self._sources(demos, result, context, tokens, include_search_only=include_search_only), draft=None,
            elapsed_ms=round((time.monotonic() - started) * 1000), generation=self.generation_info())

    def draft(self, request_ref):
        with self.model_lock:
            if self.draft_node is None:
                raise ValueError("먼저 모델을 설정하세요.")
            with self.lock:
                session = self.sessions.get(request_ref)
            if session is None:
                raise ValueError("검색 결과가 만료되었습니다. 다시 검색하세요.")
            if session["draft"] is None:
                result = self.draft_node.run(request_ref, session["question"], session["context"].data)
                if result.status == "success":
                    session["draft"] = result
            else:
                result = session["draft"]
            return dict(request_ref=request_ref, draft=asdict(result), generation=self.generation_info())

    def ask(self, query, top_k, ids, request_ref, *, previous_request_ref=None, comparison_context=None,
            conversation_history=None):
        self._validate_query(query, top_k)
        turns = None if conversation_history is None else load_turns(conversation_history)
        if turns is not None:
            if not isinstance(ids, list):
                raise ValueError("선택 자료의 형식을 확인하세요.")
            if recall := lookup_history(query.strip(), turns):
                message, questions = recall
                return dict(route="history", result=dict(kind="history", query=query, request_ref=request_ref,
                    sources=[], elapsed_ms=0, message=message, questions=questions))
            if (turns and confirms_reference(query.strip())
                    and turns[-1].kind in ("workflow", "comparison", "criteria_review", "claim_verification")):
                previous = self._previous_result(previous_request_ref, ids, ("qa",))
                claims = previous["workflow_result"]["verified_claims"] if previous else []
                if turns[-1].kind == "workflow" and len(claims) == 1:
                    job = self.verify(claims[0]["claim_text"], top_k, ids, request_ref)
                    return dict(route=job["kind"], job_id=job["id"])
                return dict(route="clarification", result=dict(kind="clarification", query=query,
                    request_ref=request_ref, sources=[], elapsed_ms=0,
                    message="앞선 답변 중 어떤 문장이나 수치가 맞는지 확인할까요?"))
        route, text = route_question(query)
        audit = evidence_question(text) is not None
        turn = None
        if route in ("qa", "comparison") and not audit:
            if comparison_context is not None:
                turn, history, choice, baseline = load_history(comparison_context)
                followup = followup_request(text, history, turn=turn)
                if choice or (followup and (history or route == "comparison" or followup.result_request)):
                    if turns is not None and not ids:
                        return self._document_required(query, request_ref)
                    return self._comparison_from_history(query, top_k, ids, request_ref,
                                                         turn, history, followup, choice, baseline)
                if route == "comparison" and (turns is None or is_document_request(text, route, turns)):
                    if turns is not None and not ids:
                        return self._document_required(query, request_ref)
                    return self._new_browser_comparison(query, top_k, ids, request_ref, turn)
            else:
                followup = followup_request(text, [])
                if followup and not followup.unsupported:
                    rewritten = comparison_followup(text, self._previous_result(previous_request_ref, ids, ("comparison",)))
                    if rewritten:
                        job = self.compare(rewritten, top_k, ids, request_ref, conversation=dict(
                            previous_request_ref=previous_request_ref, effective_query=rewritten, method="comparison_reference"))
                        return dict(route=job["kind"], job_id=job["id"])
        if turns is not None:
            direct_chat = is_social(text)
            qa_followup = (route == "qa" and previous_request_ref and is_followup(text)
                           and turns and turns[-1].kind == "workflow")
            if direct_chat or not (audit or qa_followup or is_document_request(text, route, turns)):
                job = self._submit_review("chat", query, top_k, ids, request_ref,
                    previous_request_ref=previous_request_ref, chat_context=(turns, direct_chat, route, text, turn))
                return dict(route=job["kind"], job_id=job["id"])
            if not ids:
                return self._document_required(query, request_ref)
        if route == "search":
            return dict(route=route, result=self.search(text, top_k, ids))
        if route == "clarification":
            self._selected_demos(ids)
            return dict(route=route, result=dict(kind=route, query=query, sources=[], elapsed_ms=0,
                message="문서 전체 요약과 정량 비교가 함께 요청됐어요. 먼저 할 작업을 한 가지 골라 주세요."))
        if route == "qa":
            job = self.qa(text, top_k, ids, request_ref, previous_request_ref=previous_request_ref)
        else:
            run = {"comparison": self.compare, "claim_verification": self.verify, "summary": self.summary,
                   "criteria_review": self.review_criteria}[route]
            job = run(text, top_k, ids, request_ref)
        return dict(route=job["kind"], job_id=job["id"])

    def _comparison_clarification(self, query, request_ref, reason, message, *, candidates=()):
        return dict(route="clarification", result=dict(kind="clarification", request_ref=request_ref, query=query,
            sources=[], elapsed_ms=0, message=message, comparison_context=dict(reason=reason, candidates=list(candidates))))

    @staticmethod
    def _document_required(query, request_ref):
        return dict(route="clarification", result=dict(kind="clarification", query=query, request_ref=request_ref,
            sources=[], elapsed_ms=0, message="어느 자료를 확인할까요? 왼쪽에서 문서를 추가하거나 선택해 주세요."))

    @staticmethod
    def _title_in_query(title, query):
        """질문에 적힌 문서 이름. 업로드 제목은 파일 이름이라 확장자를 뺀 이름으로도 찾는다."""
        if title in query:
            return title
        stem = Path(title).stem.strip()
        return stem if stem != title and len(stem) >= 2 and stem in query else None

    def _new_browser_comparison(self, query, top_k, ids, request_ref, turn):
        demos = self._selected_demos(ids)
        named = [(key, written) for key, _ in demos if (written := self._title_in_query(self.records[key]["title"], query))]
        if len(named) != 1 and len(demos) == 2 and (paired := self._period_documents(demos)):
            # 이슈 #59: 연도가 다른 PDF 두 개는 연도마다 제 문서에서 값을 찾는다. 비교 이력은 문서 하나 기준이라 남기지 않는다.
            job = self.compare(query, top_k, [key for key, _ in demos], request_ref, period_documents=paired)
            return dict(route=job["kind"], job_id=job["id"])
        if len(named) > 1 or (not named and len(demos) != 1):
            return self._comparison_clarification(query, request_ref, "document_required",
                "선택한 자료 중 비교할 PDF 한 개의 이름을 질문에 적어 주세요.")
        key = named[0][0] if named else demos[0][0]
        effective = query.replace(named[0][1], "해당 문서") if named else query
        job = self.compare(effective, top_k, [key], request_ref,
                           conversation=dict(original_query=query, turn=turn))
        return dict(route=job["kind"], job_id=job["id"])

    def _comparison_from_history(self, query, top_k, ids, request_ref, turn, history, followup, choice, baseline):
        demos = dict(self._selected_demos(ids))
        ranked = rank_candidates(history, turn, {key: demo.version for key, demo in demos.items()},
                                 followup.metric if followup else None)
        if followup is None or (choice and all(item[0].request_ref != choice for item in ranked)):
            return self._comparison_clarification(query, request_ref, "choice_unavailable",
                "이 비교 선택을 현재 자료에서 사용할 수 없어요. 질문을 다시 실행해 주세요.")
        if followup.unsupported:
            return self._comparison_clarification(query, request_ref, "unsupported_operation",
                "정량 비교에서 지원하는 계산은 두 값의 차이와 증감률이에요.")
        if not ranked:
            return self._comparison_clarification(query, request_ref, "context_unavailable",
                "현재 선택한 자료에서 이어갈 비교를 찾지 못했어요. 비교할 지표와 두 연도를 알려 주세요.")

        candidates = [
            dict(ref=record.request_ref, document_key=record.document_key, title=self.records[record.document_key]["title"],
                 version=record.version, metric=record.metric, years=list(record.years), baseline_year=record.baseline_year,
                 constraints=[asdict(value) for value in record.constraints], score=score, recent_rank=recent_rank)
            for record, score, recent_rank in ranked
        ]
        if choice:
            chosen = next(record for record, _, _ in ranked if record.request_ref == choice)
        else:
            recent = [record for record, _, _ in ranked if record.turn == turn - 1]
            if followup.explicitly_previous and recent:
                chosen = recent[0]
            elif (followup.result_request and followup.explicitly_previous
                  and any(record.turn == turn - 1 for record in history)):
                return self._comparison_clarification(query, request_ref, "context_unavailable",
                    "방금 비교한 문서가 검색 범위에 없어요. 해당 문서를 다시 선택해 주세요.")
            elif len(ranked) == 1:
                chosen = ranked[0][0]
            else:
                return self._comparison_clarification(query, request_ref, "comparison_choice_required",
                    "앞에서 두 가지 이상 비교했어요. 아래에서 어떤 항목을 다시 볼지 골라 주세요.", candidates=candidates)

        if baseline is not None and baseline not in chosen.years:
            raise ValueError("기준연도는 비교 기간에 포함되어야 합니다.")
        key = chosen.document_key
        spec = prepare_spec(chosen, followup, request_ref, query, demos[key].doc_id, baseline)
        if spec is None:
            options = [dict(next(c for c in candidates if c["ref"] == chosen.request_ref), baseline_year=year)
                       for year in chosen.years]
            return self._comparison_clarification(query, request_ref, "baseline_required",
                "어느 해를 기준으로 볼까요? 기준연도를 골라 주시면 계산해 볼게요.", candidates=options)
        job = self.compare(query, top_k, [key], request_ref, resolved_spec=spec, conversation=dict(
            original_query=query, turn=turn, method="comparison_reference", storage="request",
            previous_request_ref=chosen.request_ref, effective_query=describe_spec(spec),
            document_title=self.records[key]["title"], context_confirmed=bool(choice or followup.metric),
            candidates=candidates))
        return dict(route=job["kind"], job_id=job["id"])

    def qa(self, query, top_k, ids, request_ref, *, previous_request_ref=None):
        self._validate_query(query, top_k)
        pages = evidence_question(query)
        if pages is not None:
            return self._submit_review("evidence_audit", query, top_k, ids, request_ref,
                                       previous_request_ref=previous_request_ref, audit_pages=pages)
        explicit_summary = isinstance(query, str) and asks_for_whole_document(query)
        if explicit_summary and not split_summary_and_amounts(query):
            return self.summary(query, top_k, ids, request_ref)
        return self._submit_review("qa", query, top_k, ids, request_ref, previous_request_ref=previous_request_ref)

    def summary(self, query, top_k, ids, request_ref, *, view="overview", output_format=None, deadline=None):
        if not isinstance(query, str):
            raise ValueError("문서 요약 요청을 확인하세요.")
        options = dict(view=view, output_format=output_format, deadline=deadline)
        return self._submit_review("summary", query.strip() or "문서 전체 요약", top_k, ids, request_ref,
                                   task_options=options)

    _TITLE_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")

    def _period_documents(self, demos):
        """선택한 두 문서의 제목에 서로 다른 연도가 하나씩만 적혀 있으면 ((연도, 문서), ...)."""
        paired = []
        for key, demo in demos:
            years = set(self._TITLE_YEAR.findall(self.records[key]["title"]))
            if len(years) != 1:
                return None
            paired.append((int(years.pop()), DocumentRef(demo.doc_id, demo.version)))
        return tuple(sorted(paired, key=lambda item: item[0])) if paired[0][0] != paired[1][0] else None

    def compare(self, query, top_k, ids, request_ref, *, conversation=None, resolved_spec=None, period_documents=()):
        if not isinstance(query, str) or len(query) > 1000:
            raise ValueError("정량 비교 질문을 1~1,000자로 입력하세요.")
        if not isinstance(ids, list) or len(ids) != (2 if period_documents else 1):
            raise ValueError("정량 비교에서는 PDF 한 개를 선택하세요.")
        return self._submit_review("comparison", query, top_k, ids, request_ref, conversation=conversation,
                                   resolved_spec=resolved_spec, period_documents=period_documents)

    def _emit_private(self, request_ref, kind, state):
        """private_sink 호출. 보관 훅의 실패가 엔진 잡을 실패시키지 않는다."""
        if self.private_sink is None:
            return
        try:
            self.private_sink(request_ref, kind, state)
        except Exception:
            pass

    def submit_task(self, tool, query, top_k, ids, request_ref, *, history=None, choice=None, baseline_year=None,
                    view="overview", output_format=None, deadline=None, claim_mode="user_statements", claim_pages=(),
                    search_hint=None):
        """앞단 라우터가 고른 도구를 그대로 실행한다. 반환 형식은 `ask()`와 같다.

        T-01은 `qa()`의 감사·전체 요약 재분기 없이 문서 질의만 실행하고 요약 발췌를 섞지 않는다.
        T-03의 `history`는 브라우저가 보관한 비교 이력(`turn`, `records`)이다.
        T-05의 `view`·`output_format`과 T-04·T-05의 `deadline`(time.monotonic 기준)은 해당 도구에만 전달한다.
        """
        if tool == "T-01":
            job = self._submit_review("qa", query, top_k, ids, request_ref, split_summary=False,
                                      task_options={"search_hint": search_hint} if search_hint else None)
        elif tool == "T-02":
            job = self.review_criteria(query, top_k, ids, request_ref)
        elif tool == "T-04":
            job = self.verify(query, top_k, ids, request_ref, deadline=deadline, mode=claim_mode, pages=claim_pages,
                              focus_text=query if claim_mode == "document_claims" else None)
        elif tool == "T-05":
            job = self.summary(query, top_k, ids, request_ref, view=view, output_format=output_format,
                               deadline=deadline)
        elif tool == "T-03":
            self._validate_query(query, top_k)
            if isinstance(ids, list) and not ids:
                return self._document_required(query, request_ref)
            turn = None
            if history is not None or choice is not None:
                context = dict(history or {})
                context.update(choice=choice, baseline_year=baseline_year)
                turn, records, choice, baseline = load_history(context)
                followup = followup_request(query.strip(), records, turn=turn)
                if choice or followup:  # ask()의 comparison 경로와 같은 조건
                    return self._comparison_from_history(query, top_k, ids, request_ref,
                                                         turn, records, followup, choice, baseline)
            return self._new_browser_comparison(query, top_k, ids, request_ref, turn)
        else:
            raise ValueError("실행할 도구를 확인하세요.")
        return dict(route=job["kind"], job_id=job["id"])

    def _previous_result(self, request_ref, ids, kinds):
        """The completed result of an earlier turn on the same documents, or None."""
        if not isinstance(request_ref, str) or not isinstance(ids, list):
            return None
        with self.lock:
            return next((job["result"] for job in self.jobs.values()
                         if job.get("request_ref") == request_ref and job["kind"] in kinds
                         and job["status"] == "completed" and set(job["result"]["document_ids"]) == set(ids)), None)

    def verify(self, query, top_k, ids, request_ref, *, mode="user_statements", pages=(), focus_text=None,
               deadline=None):
        """T-04. mode="document_claims"이면 선택 문서 한 개의 지정 쪽에서 주장을 뽑아 검증한다."""
        if not isinstance(query, str):
            raise ValueError("검증할 문장을 입력하세요.")
        if mode == "document_claims":
            if not isinstance(ids, list) or len(ids) != 1:
                raise ValueError("주장을 뽑아 검증할 문서 한 개를 선택하거나 질문에 적어 주세요.")
            options = dict(mode=mode, pages=sorted({int(page) for page in pages}), focus_text=focus_text,
                           deadline=deadline)
            return self._submit_review("claim_verification", query, top_k, ids, request_ref, task_options=options)
        statements = [line.strip() for line in query.splitlines() if line.strip()]
        if not 1 <= len(statements) <= 8 or any(len(line) > 1000 for line in statements):
            raise ValueError("한 줄에 한 문장씩, 최대 8개를 입력하세요. 문장당 최대 1,000자입니다.")
        options = dict(deadline=deadline) if deadline is not None else None
        return self._submit_review("claim_verification", query, top_k, ids, request_ref, task_options=options)

    def review_criteria(self, query, top_k, ids, request_ref):
        return self._submit_review("criteria_review", query, top_k, ids, request_ref)

    def _submit_review(self, kind, query, top_k, ids, request_ref, *, previous_request_ref=None, audit_pages=None,
                       conversation=None, resolved_spec=None, chat_context=None, split_summary=True,
                       period_documents=(), task_options=None):
        self._validate_query(query, top_k)
        refs = [request_ref] if previous_request_ref is None else [request_ref, previous_request_ref]
        if any(not isinstance(ref, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", ref) for ref in refs):
            raise ValueError("요청 식별자가 올바르지 않습니다.")
        if kind != "chat" or ids:
            self._selected_demos(ids)  # Reject archived/unknown IDs before enqueueing.
        if self.draft_node is None and kind not in ("summary", "evidence_audit"):
            raise ValueError("왼쪽 모델 설정에서 Ollama 모델을 적용하세요.")
        if kind == "comparison" and self.draft_node.provider != "local" and not self.allow_cloud_comparison:
            raise ValueError("정량 비교는 로컬 Ollama 모델을 사용합니다.")
        with self.lock:
            chat_key = None
            if chat_context is not None:
                turns, *routing = chat_context
                chat_key = [[asdict(turn) for turn in turns], *routing]
            fingerprint = hashlib.sha256(json.dumps(
                [kind, query, top_k, ids, self.review_revision, previous_request_ref, conversation,
                 asdict(resolved_spec) if resolved_spec else None, chat_key,
                 [[year, doc.document_id, doc.document_version] for year, doc in period_documents],
                 {name: value for name, value in (task_options or {}).items() if name != "deadline"} or None],
                ensure_ascii=False).encode()).hexdigest()
            existing = next((job for job in self.jobs.values() if job.get("request_ref") == request_ref), None)
            if existing:
                if existing.get("fingerprint") != fingerprint:
                    raise ValueError("같은 요청 ID로 다른 질문을 실행할 수 없습니다.")
                return self.job(existing["id"])
            previous = next((job["result"] for job in self.jobs.values()
                             if job.get("request_ref") == previous_request_ref and job["kind"] == "qa"
                             and job["status"] == "completed" and set(job["result"]["document_ids"]) == set(ids)), None)
            key = self._new_job(kind)
            self.jobs[key].update(request_ref=request_ref, fingerprint=fingerprint)
            if kind == "evidence_audit":
                response = dict(kind=kind, query=query, request_ref=request_ref, document_ids=ids,
                    evidence_audit=audit_evidence(previous, audit_pages), sources=[], elapsed_ms=0)
        if kind == "evidence_audit":
            self._update_job(key, status="completed", stage="직전 근거 조회 완료", result=response)
            return self.job(key)
        worker = {"qa": self._qa_worker, "comparison": self._comparison_worker,
                  "claim_verification": self._claim_worker, "summary": self._summary_worker,
                  "criteria_review": self._criteria_worker, "chat": self._chat_worker}[kind]
        context_args = ((previous, previous_request_ref, split_summary, (task_options or {}).get("search_hint"))
                        if kind == "qa"
                        else (conversation, resolved_spec, period_documents) if kind == "comparison"
                        else (chat_context, previous, previous_request_ref) if kind == "chat"
                        else (task_options,) if kind in ("summary", "claim_verification") and task_options else ())
        pool = self.summary_pool if kind == "summary" else self.qa_pool
        pool.submit(worker, key, query, top_k, list(ids), request_ref, *context_args)
        return self.job(key)

    def _chat_worker(self, key, query, top_k, ids, request_ref, context, previous, previous_request_ref):
        started = time.monotonic()
        turns, direct, hint, tool_query, turn = context
        try:
            self._update_job(key, status="running", stage="대화 내용 확인 중")
            with self._model_turn(key):
                provider = self.draft_node.provider
                route, answer = conversational_reply(self.draft_node.client, query, turns, direct=direct,
                                                      documents_selected=bool(ids))
            if route == "document":
                if not ids:
                    answer = self._document_required(query, request_ref)["result"]["message"]
                elif hint == "comparison" and (len(ids) != 1 or provider != "local" or len(query) > 1000):
                    answer = "비교할 PDF 한 개를 선택하고 로컬 모델을 연결한 뒤, 두 기간과 항목을 알려주세요."
                else:
                    selected = hint if hint in ("comparison", "claim_verification", "summary") else "qa"
                    self._update_job(key, kind=selected)
                    if selected == "comparison":
                        context = dict(original_query=query, turn=turn) if turn else None
                        return self._comparison_worker(key, query, top_k, ids, request_ref, conversation=context)
                    if selected == "claim_verification":
                        if len(tool_query) > 1000:
                            raise ValueError("Claim is too long")
                        return self._claim_worker(key, tool_query, top_k, ids, request_ref)
                    if selected == "summary":
                        # 긴 요약은 요약 줄에서 돌려 이 QA 줄을 비운다.
                        self.summary_pool.submit(self._summary_worker, key, query, top_k, ids, request_ref)
                        return
                    return self._qa_worker(key, query, top_k, ids, request_ref, previous, previous_request_ref)
                route = "clarification"
            response = dict(kind=route, query=query, request_ref=request_ref, document_ids=ids, sources=[],
                elapsed_ms=round((time.monotonic() - started) * 1000))
            response["answer" if route == "chat" else "message"] = answer
            self._update_job(key, status="completed", stage="대화 완료", result=response)
        except (OSError, ValueError, TypeError, KeyError):
            self._update_job(key, status="error", stage="대화 실패", error="모델 응답을 받지 못했어요. 연결 상태를 확인해 주세요.")

    @contextmanager
    def _model_turn(self, key):
        """모델 잠금. 앞 작업이 잠금을 쓰는 중이면 기다리는 동안 단계를 '앞 작업 처리 중'으로 보인다."""
        if not self.model_lock.acquire(blocking=False):
            self._update_job(key, stage="앞 작업 처리 중")
            with self.lock:
                self._model_waiting += 1
            try:
                self.model_lock.acquire()
            finally:
                with self.lock:
                    self._model_waiting -= 1
        try:
            yield
        finally:
            self.model_lock.release()

    def _yield_model_lock(self, key, *, patience=2.0):
        """잠금을 기다리는 작업이 있을 때만 model_lock을 내주고, 그 작업이 잠금을 잡은 뒤 다시 기다린다.

        threading.Lock은 공정하지 않아 놓자마자 다시 잡을 수 있으므로, 대기 수가 줄어드는 것을 확인한다.
        """
        with self.lock:
            waiting = self._model_waiting
        if not waiting:
            return
        self.model_lock.release()
        try:
            self._update_job(key, stage="다른 질문을 먼저 처리하는 중")
            limit = time.monotonic() + patience
            while time.monotonic() < limit:
                with self.lock:
                    if self._model_waiting < waiting:
                        break
                time.sleep(0.01)
        finally:
            with self.lock:
                self._model_waiting += 1
            try:
                self.model_lock.acquire()
            finally:
                with self.lock:
                    self._model_waiting -= 1
        self._update_job(key, stage="절별 요약 문장을 만드는 중")

    def scope_documents(self, ids):
        """질문의 문서 지칭을 해석할 선택 문서 목록(document_scope.ScopeDocument)."""
        with self.lock:
            rows = [(key, self.records[key]) for key in ids if key in self.records]
        return [ScopeDocument(key, row["title"], row.get("original_filename"), tuple(row.get("aliases") or ()),
                              row.get("doc_id")) for key, row in rows]

    def _gate_names(self, demos):
        """N-03 문서 게이트용 문서 ID별 이름(제목·원래 파일명·별칭·자동 식별자)."""
        return {demo.doc_id: document_names(ScopeDocument(key, self.records[key]["title"],
                    self.records[key].get("original_filename"), tuple(self.records[key].get("aliases") or ()),
                    demo.doc_id)) for key, demo in demos}

    def _pdf_metadata(self, demo):
        """PDF 개요(get_toc)와 내장 쪽 라벨. 문서 버전마다 한 번만 읽는다. 읽지 못하면 (None, {})."""
        identity = demo.doc_id, demo.version
        with self.lock:
            if identity in self._pdf_meta:
                return self._pdf_meta[identity]
        outline, labels = None, {}
        if demo.pdf:
            try:
                import pymupdf

                with pymupdf.open(demo.pdf) as pdf:
                    outline = [(int(level), str(title), int(page)) for level, title, page, *_ in pdf.get_toc()] or None
                    for index, page in enumerate(pdf, 1):
                        label = page.get_label()
                        if label and label != str(index):
                            labels[(demo.doc_id, index)] = label
            except Exception:
                outline, labels = None, {}
        with self.lock:
            self._pdf_meta[identity] = (outline, labels)
            while len(self._pdf_meta) > 32:
                self._pdf_meta.popitem(last=False)
        return outline, labels

    def document_profile(self, key):
        """표지 제목과 주제어. 파일 이름에 없는 한국어 문서 지칭("청소년 건강조사 문서")을 해석하는 데 쓴다.

        1-2쪽에서 글자가 큰 줄(표지 제목·표제)을 읽는다. 문서 버전마다 한 번만 읽고, 읽지 못하면 빈 값이다.
        """
        with self.lock:
            row = self.records.get(key)
            if row is None or not row.get("pdf"):
                return dict(content_title=None, topic_terms=())
            identity = row.get("doc_id"), row.get("version")
            if identity in self._profiles:
                return self._profiles[identity]
            path = self._owned_path(row["pdf"])
        with self._profile_lock:
            with self.lock:
                if identity in self._profiles:
                    return self._profiles[identity]
            profile = dict(content_title=None, topic_terms=())
            try:
                profile = _cover_profile(path)
            except Exception:
                pass
            with self.lock:
                self._profiles[identity] = profile
                while len(self._profiles) > 512:
                    self._profiles.popitem(last=False)
        return profile

    def _page_labels(self, demos):
        labels = {}
        for _, demo in demos:
            labels.update(self._pdf_metadata(demo)[1])
        return labels

    def _summary_payload(self, demos, approvals, *, plan_budget=False, view="overview", writer=None,
                         request_ref=None, output_format=None, deadline=None, between=None):
        """문서별 쪽 순회 결과와(모델이 있으면) 검증된 요약 문장. plan_budget은 하위 호환용으로만 받는다."""
        summaries = []
        sources = []
        for position, (document_key, demo) in enumerate(demos):
            if position and between is not None:
                between()  # 문서와 문서 사이에서도 기다리는 짧은 질문에 모델을 내준다
            record = self.records[document_key]
            page_count = len(demo.page_layouts) if demo.pdf else getattr(demo, "page_count_override", None)
            document = SummaryDocument(DocumentRef(demo.doc_id, demo.version), record["title"], page_count)
            metadata = getattr(self, "_pdf_metadata", None)  # 단위 테스트의 가벼운 자료함 대역도 받는다
            outline = metadata(demo)[0] if metadata else None
            summary = summarize_document(document, demo.blocks, demo.chunks, approvals, view=view, outline=outline)
            entry = asdict(summary)
            entry["document_key"] = document_key
            entry["themes"] = []
            extra = {}
            if writer is not None:
                written = writer(document_key, demo, summary, request_ref, output_format, deadline)
                extra = written.excerpts
                entry["written"] = dict(mode=written.mode, sentences=[asdict(item) for item in written.sentences],
                    omitted_pages=list(written.omitted_pages), model_calls=written.model_calls,
                    verify_calls=written.verify_calls, reasons=list(written.reasons),
                    output_format=asdict(written.output_format))
            summaries.append(entry)
            listed = set()
            # 쪽 발췌, 표 머리글·단위, 요약 문장이 인용한 발췌를 한 번씩만 원문 목록에 올린다.
            passages = [passage for page in summary.pages
                        for passage in (*page.passages, *getattr(page, "table_labels", ()))]
            passages += list(extra.values())
            for passage in passages:
                if passage.ref in listed:
                    continue
                listed.add(passage.ref)
                ref = dict(passage.source_ref, text=passage.text,
                           start_char=passage.source_ref["start_offset"],
                           end_char=passage.source_ref["end_offset"])
                sources.append(dict(summary_passage=True, document_key=document_key,
                    title=document.title, chunk_id=passage.ref, pages=[passage.pdf_page],
                    context_text=passage.text, text=passage.text, source_spans=[ref],
                    context_source_spans=[ref], human_review=ref.get("human_reviewed", False),
                    **visual_flags({}, demo.blocks, [passage.source_ref["block_id"]])))
        return dict(documents=summaries), sources

    def _summary_writer(self, key, client, revision=None):
        """문서마다 GroundedSummaryWriter를 실행하는 함수. 모델 잠금은 Map 호출 사이마다 내준다."""
        budget = SUMMARY_CONFIG.cloud if client.provider == "cloud" else SUMMARY_CONFIG.local

        progress = {"title": "", "steps": 0}

        def yield_lock():
            # 모델 호출 사이마다 불린다: 기다리는 질문에 잠금을 내주고, 화면에는 몇 번째 단계인지 보여 준다.
            self._yield_model_lock(key)
            progress["steps"] += 1
            self._update_job(key, stage=f'{progress["title"]} 요약 문장 작성 중 ({progress["steps"]}단계 완료)')

        def write(document_key, demo, summary, request_ref, output_format, deadline):
            progress.update(title=re.sub(r"\.pdf$", "", self.records[document_key]["title"], flags=re.IGNORECASE)[:30],
                            steps=0)
            self._update_job(key, stage=f'{progress["title"]} 요약 문장 작성 중')
            verifier = VerifyGroundingNode(client, source_blocks=demo.blocks, batch_size=SUMMARY_CONFIG.verify_batch_size,
                                           document_names=self._gate_names([(document_key, demo)]),
                                           page_labels=self._page_labels([(document_key, demo)]))
            writer = GroundedSummaryWriter(client, verifier=verifier, budget=budget, cache=self.summary_cache,
                                           yield_lock=yield_lock)
            record = self.records[document_key]
            cache_key = SummaryCacheKey(demo.doc_id, demo.version,
                f'{record.get("extractor") or "pymupdf"}:{len(demo.blocks)}:{len(demo.chunks)}',
                str(self.review_revision if revision is None else revision), "t05-structure-v2",
                f"{client.provider}:{client.model}")
            fmt = OutputFormat(**output_format) if output_format else OutputFormat()
            return writer.write(summary, demo.blocks, request_ref=f"{request_ref}:{demo.doc_id}",
                                cache_key=cache_key, output_format=fmt, deadline=deadline)

        return write

    def _summary_worker(self, key, query, top_k, ids, request_ref, options=None):
        started = time.monotonic()
        options = options or {}
        try:
            self._update_job(key, status="running", stage="PDF 전체 페이지의 원문을 읽는 중")
            with self.lock:
                demos = self._selected_demos(ids)
                approvals = {ref: value for doc_key, demo in demos
                             for ref, value in self._review_approvals(doc_key, demo).items()}
                revision = self.review_revision  # 승인 스냅숏과 같은 시점의 검토 리비전(요약 캐시 키)
                client = getattr(self.draft_node, "client", None)
                if not callable(getattr(client, "chat", None)) or getattr(client, "provider", None) not in ("local", "cloud"):
                    client = None  # 모델이 없으면 #58-5대로 원문 발췌만 만든다
            view = options.get("view") if options.get("view") in ("overview", "by_page") else "overview"
            if client is not None and view == "overview":
                # 생성 요약은 모델 잠금 안에서 만들고, 쪽별 개요와 모델 없는 경우는 원문 발췌만 쓴다(#58-5).
                with self._model_turn(key):
                    self._update_job(key, stage="절별 요약 문장을 만드는 중")
                    summary, sources = self._summary_payload(demos, approvals, view=view,
                        writer=self._summary_writer(key, client, revision), request_ref=request_ref,
                        output_format=options.get("output_format"), deadline=options.get("deadline"),
                        between=lambda: self._yield_model_lock(key))
            else:
                summary, sources = self._summary_payload(demos, approvals, view=view)
            summary["view"] = view
            summary["output_format"] = options.get("output_format")
            self._report_node(key, "summarize_document", document_count=len(summary["documents"]),
                              passage_count=len(sources))
            response = dict(kind="summary", query=query, request_ref=request_ref, document_ids=ids,
                summary_result=summary, sources=sources, elapsed_ms=round((time.monotonic() - started) * 1000))
            self._update_job(key, status="completed", stage="문서 요약 완료", result=response)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            self._report_node(key, "summarize_document", status="error", error_code="DOCUMENT_SUMMARY_FAILED")
            self._update_job(key, status="error", stage="실행 실패", error="문서 전체의 원문을 읽지 못했습니다.")
        except Exception:  # noqa: BLE001 - 예상 못 한 예외도 잡을 종료 상태로 남겨 대기가 끝나게 한다
            self._report_node(key, "summarize_document", status="error", error_code="DOCUMENT_SUMMARY_FAILED")
            self._update_job(key, status="error", stage="실행 실패", error="문서 요약을 완료하지 못했습니다.")

    def _claim_worker(self, key, query, top_k, ids, request_ref, task_options=None):
        started = time.monotonic()
        task_options = task_options or {}
        try:
            with self._model_turn(key):
                self._update_job(key, status="running", stage="개별 주장과 원문을 대조하는 중")
                approvals = {}
                demos, retriever, chunks, blocks, scope = self._inputs(ids, "primary", approval_snapshot=approvals)
                # 복합 문장은 원자 주장으로 나누고, N-03은 2-4건씩 묶어 문서·쪽 게이트와 함께 판정한다.
                options = dict(top_k=top_k, context_config=self.context_config, human_approvals=approvals,
                               batch_size=3, decompose=True, document_names=self._gate_names(demos))
                if labels := self._page_labels(demos):
                    options["page_labels"] = labels
                if self.job_listener is None:
                    workflow = ClaimVerificationWorkflow(retriever, chunks, blocks, self.draft_node.client, **options)
                else:
                    def report(node, *args, **state):
                        self._report_node(key, node, *args, **state)

                    workflow = _ReportingClaimVerification(retriever, chunks, blocks, self.draft_node.client,
                                                           report=report, **options)
                if task_options.get("mode") == "document_claims":
                    task = ClaimReviewTask(request_ref, [], scope, mode="document_claims",
                        claim_scope=ClaimScope(scope[0], tuple(task_options.get("pages") or ())),
                        focus_text=task_options.get("focus_text"))
                else:
                    statements = [line.strip() for line in query.splitlines() if line.strip()]
                    task = ClaimReviewTask(request_ref, statements, scope)
                deadline = task_options.get("deadline")
                result = workflow.run(task, deadline=deadline) if deadline is not None else workflow.run(task)
                by_identity = {(demo.doc_id, demo.version): doc_key for doc_key, demo in demos}
                sources = []
                listed = set()

                def claim_sources(finding):
                    # 부모 문장 인용과 원자별 지지·반증 인용을 각 주장 ID로 함께 싣는다.
                    yield finding.claim_id, finding.sources
                    atoms = getattr(finding, "atoms", None) or []
                    for atom in atoms if len(atoms) > 1 else ():  # 원자가 하나면 부모 문장과 같다
                        yield atom.claim_id, [*atom.support_sources, *atom.counter_sources]
                    # 문서에서 뽑은 주장의 원래 위치(교차 근거가 없을 때 "원문 기재 확인"의 링크가 된다)
                    yield finding.claim_id, list(getattr(finding, "origin_sources", None) or [])
                    for atom in atoms if len(atoms) > 1 else ():
                        yield atom.claim_id, list(getattr(atom, "origin_sources", None) or [])

                for claim_id, claim_list in (pair for finding in result.findings for pair in claim_sources(finding)):
                    for source in claim_list:
                        marker = (claim_id, source.chunk_id, json.dumps(source.source_refs, sort_keys=True, default=str))
                        if marker in listed:
                            continue
                        listed.add(marker)
                        doc_key = by_identity[(source.document_id, source.document_version)]
                        refs = [dict(ref, text=blocks[ref["block_id"]]["text"]
                                         [ref["start_offset"]:ref["end_offset"]])
                                for ref in source.source_refs]
                        pages = sorted({ref["source_locator"]["pdf_page"] for ref in refs})
                        sources.append(dict(claim_id=claim_id, document_key=doc_key,
                            title=self.records[doc_key]["title"], chunk_id=source.chunk_id, pages=pages,
                            source_spans=refs, text="\\n".join(ref["text"] for ref in refs),
                            human_review=approvals.get(source.chunk_id),
                            **visual_flags(chunks[source.chunk_id], blocks, (ref["block_id"] for ref in refs))))
                response = dict(kind="claim_verification", query=query, request_ref=request_ref, document_ids=ids,
                    claim_result=dict(request_ref=result.request_ref, status=result.status,
                                      findings=[asdict(item) for item in result.findings],
                                      mode=getattr(result, "mode", "user_statements"),
                                      unprocessed=list(getattr(result, "unprocessed", []) or []),
                                      model_calls=getattr(result, "model_calls", 0),
                                      reason=getattr(result, "reason", None)),
                    sources=sources, evidence_report=summarize_searches(result.searches, chunks,
                        {identity: (doc_key, self.records[doc_key]["title"]) for identity, doc_key in by_identity.items()}),
                    elapsed_ms=round((time.monotonic() - started) * 1000))
                self._update_job(key, status="completed", stage="주장 검증 완료", result=response)
        except Exception:
            self._update_job(key, status="error", stage="실행 실패", error="주장 검증을 완료하지 못했습니다.")

    def _criteria_worker(self, key, query, top_k, ids, request_ref):
        started = time.monotonic()
        try:
            with self._model_turn(key):
                self._update_job(key, status="running", stage="검토 기준과 원문을 대조하는 중")
                approvals = {}
                demos, retriever, chunks, blocks, scope = self._inputs(ids, "primary", approval_snapshot=approvals)
                retrieval_profile = self._retrieval_profile()
                workflow = CriteriaReviewWorkflow(retriever, chunks, blocks, self.draft_node.client,
                    top_k=top_k, retrieval_profile=retrieval_profile,
                    context_profiles={"fixed-context-v1": self.context_config}, human_approvals=approvals)
                task = CriteriaReviewTask(request_ref, query, [query], scope, retrieval_profile=retrieval_profile)
                if self.job_listener is None:
                    state = workflow.run_with_state(task)
                else:
                    state = {"task": task, "index": 0, "records": []}
                    for mode, event in workflow.graph.stream(state, stream_mode=["updates", "values"],
                                                             config={"recursion_limit": MAX_CRITERIA * 5 + 10}):
                        if mode == "values":
                            state = event
                        else:
                            for node, update in event.items():
                                steps = _graph_node_steps(node, update)
                                if node == "assemble_result":
                                    steps[node]["criterion_count"] = len(state["records"])
                                self._update_job(key, node_steps=steps)
                self._emit_private(request_ref, "criteria_review", state)
                result = asdict(state["result"])
                documents = {(demo.doc_id, demo.version): doc_key for doc_key, demo in demos}
                contexts = {item.chunk_id: item for record in state["records"]
                            if (n02 := record.get("n02")) is not None and n02.data is not None
                            for item in n02.data.evidence_items}
                sources = []
                for finding in result["findings"]:
                    for condition in finding["conditions"]:
                        if condition["verdict"] == "undetermined":
                            condition.update(quotes=[], sources=[], evidence_refs=[], verification=None)
                            continue
                        for source in condition["sources"]:
                            doc_key = documents[(source["document_id"], source["document_version"])]
                            spans = [dict(ref, text=blocks[ref["block_id"]]["text"]
                                          [ref["start_offset"]:ref["end_offset"]]) for ref in source["source_refs"]]
                            text = "\n".join(span["text"] for span in spans)
                            # source_spans are the verified quote; the context fields keep N-02's wider window
                            # so units and footnotes around the quote stay visible.
                            item = contexts.get(source["chunk_id"])
                            context_text = item.context_text if item else text
                            context_spans = _context_source_spans(item, blocks) if item else spans
                            sources.append(dict(claim_id=condition["claim_id"], document_key=doc_key,
                                document_version=source["document_version"], title=self.records[doc_key]["title"],
                                chunk_id=source["chunk_id"], pages=sorted({s["source_locator"]["pdf_page"] for s in spans}),
                                text=text, context_text=context_text, source_spans=spans,
                                context_source_spans=context_spans,
                                human_review=approvals.get(source["chunk_id"]),
                                **visual_flags(chunks[source["chunk_id"]], blocks,
                                               (span["block_id"] for span in spans))))
                n05 = state.get("n05")
                trace = {"n05": dict(status=n05.status, outcome=n05.outcome)} if n05 else {}
                criteria_trace = []
                for record in state["records"]:
                    stages = {name: dict(status=node.status, outcome=node.outcome)
                              for name in ("n01", "n02", "n06", "n03") if (node := record.get(name)) is not None}
                    context = record.get("n02")
                    criteria_trace.append(dict(criterion_id=record["criterion"].criterion_id, stages=stages,
                        context_truncated_count=sum(item.context_truncated for item in context.data.evidence_items)
                        if context and context.data else 0))
                response = dict(kind="criteria_review", query=query, request_ref=request_ref, document_ids=ids,
                    criteria_result=result, sources=sources, trace=trace, criteria_trace=criteria_trace,
                    evidence_report=summarize_searches(
                        [(f"기준 {number}", record.get("n01")) for number, record in enumerate(state["records"], 1)],
                        chunks, {identity: (doc_key, self.records[doc_key]["title"]) for identity, doc_key in documents.items()}),
                    elapsed_ms=round((time.monotonic() - started) * 1000))
                self._update_job(key, status="completed", stage="기준 검토 완료", result=response)
        except Exception:
            self._update_job(key, status="error", stage="실행 실패", error="기준 검토를 완료하지 못했습니다.")

    def _qa_worker(self, key, query, top_k, ids, request_ref, previous, previous_request_ref=None, split_summary=True,
                   search_hint=None):
        started = time.monotonic()
        try:
            with self._model_turn(key):
                self._update_job(key, status="running", stage="선택한 자료 검색 중")
                approvals = {}
                demos, retriever, chunks, blocks, scope = self._inputs(ids, "primary", approval_snapshot=approvals)
                retrieval_profile = self._retrieval_profile()
                workflow = DocumentQAWorkflow(retriever, chunks, blocks, self.draft_node, top_k=top_k,
                    retrieval_profile=retrieval_profile, context_profiles={"fixed-context-v1": self.context_config},
                    human_approvals=approvals)
                subrequests = split_summary_and_amounts(query) if split_summary else None
                qa_query, method = resolve_followup(subrequests[1] if subrequests else query,
                                                     previous, self.draft_node.client)
                task = RoutedTask(request_ref, qa_query, scope, retrieval_profile, "fixed-context-v1",
                                  search_hint=search_hint if qa_query == query else None)
                state = {"task": task, "revision_attempted": False}
                labels = {"validate_input": "입력 확인 완료", "N-01": "검색 완료 · 원문 문맥 조회 중",
                          "N-02": "원문 연결 완료 · 답변 초안 작성 중", "N-04": "주장 생성 완료 · 원문 대조 중",
                          "N-03": "판정 완료 · 필요 시 1회 보정 중", "assemble_result": "결과 정리 완료"}
                for event in workflow.graph.stream(state, config={"recursion_limit": 16}, stream_mode="updates"):
                    for node, update in event.items():
                        if update is not None:
                            state.update(update)
                        self._update_job(key, stage=labels.get(node, "처리 중"),
                                         node_steps=_graph_node_steps(node, update))
                self._emit_private(request_ref, "qa", state)
                tokens = tokenize(qa_query)
                sources = self._sources(demos, state.get("n01"), state.get("n02"), tokens)
                present = {source["chunk_id"] for source in sources}
                sources.extend(source for source in self._review_sources(demos, qa_query, top_k, request_ref, tokens)
                               if source["chunk_id"] not in present)
                public_result = asdict(state["result"])
                for item in public_result["unconfirmed_items"]:
                    if item["claim_text"] is not None:
                        item["claim_text"] = None
                        if item["reason_code"] == "insufficient":
                            item["reason"] = "확보한 원문으로는 이 항목을 확인하지 못했습니다."
                documents = {(demo.doc_id, demo.version): (doc_key, self.records[doc_key]["title"])
                             for doc_key, demo in demos}
                report = summarize_evidence(state.get("n01"), chunks, public_result["verified_claims"], documents)
                response = dict(kind="workflow", query=query, request_ref=request_ref, document_ids=ids,
                    query_tokens=tokens, workflow_result=public_result,
                    sources=sources, evidence_report=report,
                    generation=self.generation_info(), elapsed_ms=round((time.monotonic() - started) * 1000),
                    # Status only: N-04 drafts include sentences N-03 rejected, which must not reach the UI or exports.
                    trace={name: dict(status=state[name].status, outcome=state[name].outcome) for name in
                        ("n01", "n02", "n04", "n03", "n04_revision", "n03_recheck") if name in state})
                if method:
                    response["conversation"] = dict(previous_request_ref=previous["request_ref"],
                                                    effective_query=qa_query, method=method)
                elif previous is None and previous_request_ref is not None and is_followup(qa_query):
                    # The UI sent a prior turn, but it ran on other documents or did not finish.
                    response["conversation"] = dict(previous_request_ref=previous_request_ref,
                                                    effective_query=qa_query, method="context_unavailable")
                if subrequests:
                    summary, summary_sources = self._summary_payload(demos, approvals,
                        plan_budget="사업계획" in "".join(subrequests[0].split()) and "예산" in subrequests[0])
                    response["summary_result"] = summary
                    response["sources"].extend(summary_sources)
                self._update_job(key, status="completed", stage="검토 완료", result=response)
        except (TypeError, ValueError):
            self._update_job(key, status="error", stage="실행 실패", error="선택한 자료와 모델 설정을 확인하세요.")
        except Exception:
            self._update_job(key, status="error", stage="실행 실패", error="검토를 완료하지 못했습니다. 서버 실행 창을 확인하세요.")

    def _comparison_worker(self, key, query, top_k, ids, request_ref, conversation=None, resolved_spec=None,
                           period_documents=()):
        started = time.monotonic()
        try:
            with self._model_turn(key):
                self._update_job(key, status="running", stage="비교 요청 해석 중")
                approvals = {}
                demos, retriever, chunks, blocks, scope = self._inputs(ids, "primary", approval_snapshot=approvals)
                if self.draft_node is None or (self.draft_node.provider != "local" and not self.allow_cloud_comparison):
                    raise ValueError("정량 비교는 로컬 Ollama 모델을 사용합니다.")
                workflow = ComparativeAnalysisWorkflow(retriever, chunks, blocks, self.draft_node.client,
                                                       top_k=top_k, prefer_source_evidence=True, human_approvals=approvals)
                task = ComparisonTask(request_ref, query, scope, resolved_spec=resolved_spec,
                                      retrieval_profile=self._retrieval_profile(), period_documents=period_documents)
                state = dict(task=task, index=0, target_bundles=[], errors=[])
                labels = {"N-07": "비교 기준 정리 완료", "N-01": "관련 근거 검색 완료",
                          "N-02": "원문 문맥 연결 완료", "N-08": "비교 가능성 검사 완료",
                          "N-09": "비교 결과 구성 완료", "N-03": "원문 대조 완료", "assemble": "결과 정리 완료"}
                for event in workflow.graph.stream(state, stream_mode="updates"):
                    for node, update in event.items():
                        state.update(update or {})
                        stage = {"stage": labels[node]} if node in labels else {}
                        self._update_job(key, node_steps=_graph_node_steps(node, update), **stage)
                self._emit_private(request_ref, "comparison", state)
                result = state["result"]
                reported_changes = []
                for change in result.reported_changes:
                    block = blocks[change.source_ref["block_id"]]
                    if not is_table_figure_layer(block) and not is_search_only(block):
                        reported_changes.append(change)
                result = replace(result, reported_changes=reported_changes)
                sources = []
                selected_docs = {(demo.doc_id, demo.version): (doc_key, demo) for doc_key, demo in demos}
                if result.spec:
                    targets = {target.target_id: target for target in result.spec.targets}
                    for value in result.verified_values:
                        anchor = value.anchors.get("value")
                        locator = anchor.source_locator if anchor else None
                        if not locator:
                            continue
                        target = targets[value.target_id]
                        doc_key, demo = selected_docs[(target.document_id, target.document_version)]
                        source_chunk = demo.lookup[anchor.chunk_id]
                        page = locator["pdf_page"]
                        sources.append(dict(target_id=value.target_id, document_key=doc_key,
                            title=self.records[doc_key]["title"], chunk_id=anchor.chunk_id, pages=[page],
                            context_text=anchor.text, text=anchor.text,
                            score=None, verification_status="unverified", human_review=approvals.get(anchor.chunk_id),
                            highlight_chunk=any(s["block_id"] == anchor.block_id
                                and s["start_char"] <= anchor.source_start < anchor.source_end <= s["end_char"]
                                for s in source_chunk["source_spans"]),
                            source_spans=[], context_source_spans=[dict(block_id=anchor.block_id,
                                start_char=anchor.source_start, end_char=anchor.source_end, text=anchor.text)],
                            **visual_flags(source_chunk, demo.blocks, [anchor.block_id])))
                    for index, change in enumerate(result.reported_changes):
                        ref = change.source_ref
                        block = blocks[ref["block_id"]]
                        doc_key, _ = selected_docs[(block["doc_id"], block["version_sha256"])]
                        span = dict(ref, text=change.reported_text, verified_anchor=True)
                        sources.append(dict(reported_change=index, document_key=doc_key,
                            title=self.records[doc_key]["title"], chunk_id=f'reported-{index}',
                            pages=[block["pdf_page"]], text=change.reported_text, context_text=change.reported_text,
                            source_spans=[span], context_source_spans=[span],
                            **visual_flags({}, blocks, [ref["block_id"]])))
                source_query = (conversation or {}).get("effective_query", query)
                sources.extend(self._review_sources(demos, source_query, top_k, request_ref, tokenize(source_query)))
                original = (conversation or {}).get("original_query", query)
                response = dict(kind="comparison", query=original, request_ref=request_ref, document_ids=ids,
                    comparison_result=asdict(result), sources=sources,
                    evidence_report=summarize_searches(
                        [(f"비교 대상 {number}", hit) for number, hit in enumerate(state.get("searches", []), 1)],
                        chunks, {identity: (doc_key, self.records[doc_key]["title"])
                                 for identity, (doc_key, _) in selected_docs.items()}),
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                    trace={name: dict(status=state[name].status, outcome=state[name].outcome)
                           for name in ("n07", "n08", "n09", "n03") if name in state})
                if conversation and conversation.get("method"):
                    response["conversation"] = conversation
                if conversation and conversation.get("turn") and result.spec and result.status != "error":
                    metric = "".join(result.spec.metric.split()).casefold()
                    context_confirmed = conversation.get("context_confirmed") or (
                        not conversation.get("previous_request_ref") and metric in "".join(original.split()).casefold())
                    response["comparison_memory"] = comparison_memory(
                        result.spec, ids[0], conversation["turn"], confirmed=bool(context_confirmed))
                self._update_job(key, status="completed", stage="비교 완료", result=response)
        except (TypeError, ValueError):
            self._update_job(key, status="error", stage="실행 실패", error=(
                "비교할 문서와 모델 설정을 확인하세요." if self.allow_cloud_comparison
                else "비교할 문서와 로컬 모델 설정을 확인하세요."))
        except Exception:
            self._update_job(key, status="error", stage="실행 실패", error="비교를 완료하지 못했습니다. 서버 실행 창을 확인하세요.")
