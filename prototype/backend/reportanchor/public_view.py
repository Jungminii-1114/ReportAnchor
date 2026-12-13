"""공개 FinalReview와 AnswerView 스키마 및 조립 함수.

엔진(`rag.web.workspace`) 결과는 이 모듈의 `project_*` 함수가 화이트리스트 필드만 골라 공개 형태로 바꾼다.
표 확인이 필요한 주장은 안내 문단에만 표시한다. 그 밖의 탈락 주장 원문·모델 자유 사유·trace는 H-02에만 보관한다.
"""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from rag.contracts import is_search_only, is_table_figure_layer

EXCERPT_CHARS = 300
STATUS_LABELS = {"complete": "답변 완료", "partial": "일부 확인", "insufficient": "근거 부족",
                 "clarification": "확인 필요", "unsupported": "미지원", "error": "오류"}
CHAT_STATUS_LABEL = "대화"
NO_VERIFIED_ANSWER = "근거로 확인된 답변이 없습니다."
CLAIMS_EXCLUDED_NOTICE = "일부 항목은 문서에서 충분한 근거를 확인하지 못해 제외했습니다."
UNCONFIRMED_REASONS = {
    "contradicted": "근거 원문과 일치하지 않습니다.",
    "insufficient": "근거만으로 주장을 확인할 수 없습니다.",
    "no_evidence_ref": "인용한 근거를 확인할 수 없습니다.",
    "verification_failed": "검증 결과가 없습니다.",
    "table_check_needed": "표의 값, 항목 또는 연도를 확인하지 못했습니다. 표 원본을 확인해 주세요.",
}


class AnswerSegment(BaseModel):
    text: str
    cite: list[int]


class ParagraphBlock(BaseModel):
    type: Literal["paragraph"] = "paragraph"
    segments: list[AnswerSegment]


ChecklistVerdict = Literal["met", "not_met", "undetermined"]


class ChecklistItem(BaseModel):
    label: str
    verdict: ChecklistVerdict
    detail: str | None
    cite: list[int]


class ChecklistBlock(BaseModel):
    type: Literal["checklist"] = "checklist"
    summary: str
    items: list[ChecklistItem]


class ComparisonFormula(BaseModel):
    display: str
    detail: str | None
    baseline_note: str | None


class ComparisonBlock(BaseModel):
    type: Literal["comparison"] = "comparison"
    sentence: list[AnswerSegment]
    formula: ComparisonFormula | None


ClaimNote = Literal["same_document_consistency", "single_occurrence_uncorroborated"]


class ClaimAtomItem(BaseModel):
    text: str
    verdict: Literal["supported", "contradicted", "insufficient", "error"]
    detail: str
    cite: list[int]
    note: ClaimNote | None = None


class ClaimVerdictItem(BaseModel):
    statement: str
    verdict: Literal["supported", "contradicted", "insufficient", "error"]
    detail: str
    cite: list[int]
    # 복합 문장의 원자 주장별 판정(둘 이상일 때만)과 "N개 중 M개 확인" 문구.
    atoms: list[ClaimAtomItem] = Field(default_factory=list, exclude_if=lambda value: not value)
    confirmed_label: str | None = Field(default=None, exclude_if=lambda value: value is None)
    note: ClaimNote | None = Field(default=None, exclude_if=lambda value: value is None)


class ClaimVerdictBlock(BaseModel):
    type: Literal["claim_verdicts"] = "claim_verdicts"
    items: list[ClaimVerdictItem]


class SummarySection(BaseModel):
    heading: str
    passages: list[AnswerSegment]


class SummaryPageRow(BaseModel):
    page: int = Field(ge=1)
    status: str
    segments: list[AnswerSegment]


class DocumentSummaryBlock(BaseModel):
    type: Literal["document_summary"] = "document_summary"
    title: str
    page_count: int | None
    examined_count: int
    unavailable_pages: list[int]
    pending_pages: list[int]
    sections: list[SummarySection]
    # T-05 정식 요약: 검증된 요약 문장(본문)과 접어 둘 원문 발췌, 쪽별 보기 행.
    mode: Literal["generated", "extractive", "mixed"] = "extractive"
    form: Literal["sentences", "bullets", "table", "outline"] = "sentences"
    view: Literal["overview", "by_page"] = "overview"
    sentences: list[AnswerSegment] = Field(default_factory=list)
    excerpts: list[SummarySection] = Field(default_factory=list)
    pages: list[SummaryPageRow] = Field(default_factory=list)
    notice: str | None = None


AnswerBlock = Annotated[
    ParagraphBlock | ChecklistBlock | ComparisonBlock | ClaimVerdictBlock | DocumentSummaryBlock,
    Field(discriminator="type"),
]


class Citation(BaseModel):
    n: int = Field(ge=1)
    document_id: str
    document_version: str
    title: str
    chunk_id: str
    page: int = Field(ge=1)
    quote: str = Field(max_length=EXCERPT_CHARS)
    highlight_block_ids: list[str]
    block_only: bool = False
    # 이슈 #57: 표·그림·스캔 근거는 원본 영역 이미지를 함께 보여 준다(GET …/pages/{page}/region).
    region_image: bool = Field(default=False, exclude_if=lambda value: not value)
    # 이슈 #56: OCR·VLM으로 읽은 근거는 승인 대신 작은 '이미지 판독' 배지로 구분한다.
    image_reading: bool = Field(default=False, exclude_if=lambda value: not value)


class EvidenceCandidate(BaseModel):
    document_id: str
    document_version: str
    title: str
    chunk_id: str
    pages: list[int]
    rank: int = Field(ge=1)
    score: float | None
    group: str | None = None


class EvidenceAudit(BaseModel):
    search_status: Literal["success", "partial", "error"] | None
    candidates: list[EvidenceCandidate]
    citations: list[Citation]


class ReviewModel(BaseModel):
    provider: Literal["local", "cloud"]
    model: str


class AnswerNotice(BaseModel):
    code: str
    text: str


class AnswerChoice(BaseModel):
    """T-03 후보 선택 칩. 누르면 같은 질문을 `comparison_context.choice`로 다시 보낸다."""
    label: str
    choice: str
    baseline_year: int | None


class AnswerView(BaseModel):
    blocks: list[AnswerBlock]
    citations: list[Citation]
    notices: list[AnswerNotice]
    choices: list[AnswerChoice] = Field(default_factory=list)


class ComparisonConstraintView(BaseModel):
    type: str
    value: str


class ComparisonMemory(BaseModel):
    """브라우저가 다음 T-03 후속 질문에 돌려보내는 비교 이력 1건(문서 사실·주장 문장 없음)."""
    turn: int
    request_ref: str
    document_key: str
    version: str
    metric: str
    years: list[int]
    baseline_year: int | None
    baseline_source: str | None
    constraints: list[ComparisonConstraintView]
    operations: list[str]
    confirmed: bool


class VerifiedClaim(BaseModel):
    claim_id: str
    claim_text: str
    verdict: Literal["supported"]
    reason: None
    evidence_refs: list[str]


class UnconfirmedItem(BaseModel):
    claim_id: str
    claim_text: None
    verdict: Literal["contradicted", "insufficient"]
    reason_code: Literal["contradicted", "insufficient", "no_evidence_ref", "verification_failed", "table_check_needed"]
    reason: str
    evidence_refs: list[str]


class ReviewSource(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    document_version: str
    pages: list[int]
    excerpt: str
    expanded_pages: list[int]
    block_only: bool = False
    highlight_block_ids: list[str] = Field(default_factory=list)
    search_only: bool = Field(default=False, exclude_if=lambda value: not value)


class PublicAnswer(BaseModel):
    schema_version: Literal["1.1"]
    request_ref: str
    mode: Literal["qa", "search"]
    thread_status: Literal["complete", "partial", "insufficient", "clarification", "unsupported", "error"]
    status_label: str
    summary_text: str
    evidence_incomplete: bool
    evidence_notice: str | None
    elapsed_ms: int
    verified_claims: list[VerifiedClaim]
    unconfirmed_items: list[UnconfirmedItem]
    sources: list[ReviewSource]
    error_message: str | None
    route: str | None
    answer: AnswerView | None = None
    scope_notice: str | None = None
    comparison_memory: ComparisonMemory | None = None
    evidence_audit: EvidenceAudit | None = None
    audit_of: str | None = None
    model: ReviewModel | None = None


def unconfirmed_item(claim_id: str, refs: list[str], reason_code: str) -> dict:
    return {
        "claim_id": claim_id, "claim_text": None, "evidence_refs": refs,
        "verdict": "contradicted" if reason_code == "contradicted" else "insufficient",
        "reason_code": reason_code, "reason": UNCONFIRMED_REASONS[reason_code],
    }


MAX_CITATION_BLOCKS = 32


class CitationRegistry:
    def __init__(self, ev_by_id: dict[str, dict], docs: dict, *, distinct_targets: bool = False):
        self._evidence = ev_by_id
        self._docs = docs
        self._distinct_targets = distinct_targets
        self._by_key: dict[tuple[str, int, str, tuple[str, ...], str], Citation] = {}

    def numbers(self, refs: list[str], *, allow_search_only: bool = False) -> list[int]:
        numbers: dict[int, None] = {}
        for ref in refs:
            ev = self._evidence.get(ref)
            if ev is None or (is_search_only(ev) and not allow_search_only):
                continue
            document_id, page, chunk_id = ev["document_id"], ev["pages"][0], ev["chunk_id"]
            blocks = list(dict.fromkeys(ref["block_id"] for ref in ev["source_refs"]))[:MAX_CITATION_BLOCKS]
            quote = ev["chunk_text"][:EXCERPT_CHARS]
            key = (document_id, page, chunk_id, tuple(sorted(blocks)), ref if self._distinct_targets else "")
            citation = self._by_key.get(key)
            if citation is None:
                citation = Citation(
                    n=len(self._by_key) + 1, document_id=document_id, document_version=ev["document_version"],
                    title=self._docs[document_id]["title"], chunk_id=chunk_id, page=page,
                    quote=quote,
                    highlight_block_ids=blocks,
                    block_only=ev.get("block_only", False),
                    region_image=bool(ev.get("visual_region")),
                    image_reading=bool(ev.get("image_reading")),
                )
                self._by_key[key] = citation
            numbers[citation.n] = None
        return list(numbers)

    def citations(self) -> list[Citation]:
        return list(self._by_key.values())


def compose_paragraph(parts: list[tuple[str, list[str]]], ev_by_id: dict[str, dict], docs: dict, *,
                      allow_search_only: bool = False) -> AnswerView:
    registry = CitationRegistry(ev_by_id, docs)
    segments = [AnswerSegment(text=text, cite=registry.numbers(refs, allow_search_only=allow_search_only))
                for text, refs in parts]
    return AnswerView(blocks=[ParagraphBlock(segments=segments)], citations=registry.citations(), notices=[])


def compose_t01(verified: list[dict], ev_by_id: dict[str, dict], docs: dict, excluded_count: int,
                cite_refs: dict[str, list[str]] | None = None, *, fallback_text: str = NO_VERIFIED_ANSWER,
                table_checks: list[tuple[str, list[str]]] | None = None,
                figures: dict[str, dict] | None = None) -> AnswerView:
    cite_refs = cite_refs or {}
    figures = figures or {}
    registry = CitationRegistry({**figures, **ev_by_id}, docs)
    parts = [(claim["claim_text"], cite_refs.get(claim.get("claim_id"), claim["evidence_refs"])) for claim in verified]
    blocks = [ParagraphBlock(segments=[AnswerSegment(text=text, cite=registry.numbers(refs))
                                      for text, refs in parts or [(fallback_text, [])]])]
    notices = []
    if excluded_count:
        notices.append(AnswerNotice(code="claims_excluded", text=CLAIMS_EXCLUDED_NOTICE))
    if table_checks:
        blocks.extend(ParagraphBlock(segments=[AnswerSegment(text=text, cite=registry.numbers(refs))])
                      for text, refs in table_checks)
        notices.append(AnswerNotice(code="table_check_needed", text=UNCONFIRMED_REASONS["table_check_needed"]))
    if figures:
        segments = [AnswerSegment(text="관련 그림", cite=[])]
        segments.extend(AnswerSegment(text=f"{figure['pages'][0]}쪽",
                                      cite=registry.numbers([ref], allow_search_only=True))
                        for ref, figure in figures.items())
        blocks.append(ParagraphBlock(segments=segments))
        notices.append(AnswerNotice(code="related_figures", text="그림 설명은 자동으로 읽은 내용입니다. PDF 원본을 확인해 주세요."))
    return AnswerView(blocks=blocks, citations=registry.citations(), notices=notices)


def compose_text(text: str) -> AnswerView:
    return compose_paragraph([(text, [])], {}, {})


def compose_search(sources: list[dict], docs: dict) -> AnswerView:
    if not sources:
        return compose_text("선택한 문서에서 관련 원문을 찾지 못했습니다.")
    ev_by_id = {ev["chunk_id"]: ev for ev in sources}
    kind = "검색 결과" if any(is_search_only(source) for source in sources) else "관련 원문"
    return compose_paragraph([(f"{kind} {len(sources)}건을 찾았습니다.", list(ev_by_id))], ev_by_id, docs,
                             allow_search_only=True)


def compose_checklist(summary: str, items: list[dict], ev_by_id: dict[str, dict], docs: dict) -> AnswerView:
    registry = CitationRegistry(ev_by_id, docs)
    entries = [ChecklistItem(label=item["label"], verdict=item["verdict"], detail=item["detail"],
                             cite=registry.numbers(item["evidence_refs"])) for item in items]
    return AnswerView(blocks=[ChecklistBlock(summary=summary, items=entries)],
                      citations=registry.citations(), notices=[])


def compose_comparison(sentence_parts: list[tuple[str, list[str]]], formula: ComparisonFormula | None,
                       ev_by_id: dict[str, dict], docs: dict, *, distinct_targets: bool = False) -> AnswerView:
    registry = CitationRegistry(ev_by_id, docs, distinct_targets=distinct_targets)
    sentence = [AnswerSegment(text=text, cite=registry.numbers(refs)) for text, refs in sentence_parts]
    return AnswerView(blocks=[ComparisonBlock(sentence=sentence, formula=formula)],
                      citations=registry.citations(), notices=[])


# ---------------------------------------------------------------- 엔진(Workspace) 결과 투영
SCOPE_LIMITED_NOTICE = "검색으로 찾은 근거 범위에서 확인한 내용이며 문서 전체를 요약한 결과가 아닙니다."
DIFFERING_VALUES_NOTICE = ("같은 항목과 연도에 원문 값이 둘 이상 있어 모두 보여 드려요. "
                           "값마다 붙은 인용에서 기준(표 열 제목, 문단)을 확인해 주세요.")
UNDETERMINED_DETAIL = "근거로 판정하지 못했습니다."
UNPROCESSED_NOTICE = "처리하지 못한 기준이 있습니다. 기준을 더 구체적으로 적어 주세요."
PARTIAL_CRITERIA_NOTICE = "일부 기준은 근거 확인을 끝내지 못했습니다."
COMPARISON_WITHHELD_NOTICE = "원문 수치는 확인했지만 계산 결과는 확정하지 않았습니다."
REPORTED_CHANGE_NOTICE = "문서에 적힌 증감 수치와 계산 결과가 달라 계산 결과를 확정하지 않았습니다."


_BASIS_LABELS = {"value_nature": "값의 성격", "aggregation_scope": "집계 범위"}


def table_row_basis_notice(issues) -> str | None:
    """같은 표 같은 행의 두 칸을 표 기준으로 비교했을 때의 안내(이슈 #59)."""
    names = [_BASIS_LABELS[i["dimension"]] for i in issues or []
             if i.get("code") == "SAME_TABLE_ROW_BASIS" and i.get("dimension") in _BASIS_LABELS]
    if not names:
        return None
    basis = "·".join(dict.fromkeys(names))
    return (f"두 값은 같은 표의 같은 행에서 읽었어요. 표에 {basis} 표시가 따로 없어, "
            "같은 표가 정한 같은 기준의 값으로 보고 계산했어요.")


def reported_rounding_notice(changes) -> str | None:
    """원문 증감 수치가 계산값과 마지막 자리만 다를 때의 안내. 계산은 원문 금액 기준이다."""
    pairs = [f"{c['reported_text']} → {c['calculation_at_reported_precision']}" for c in changes or []
             if not c.get("matches", True) and c.get("rounding_only")]
    if not pairs:
        return None
    return (f"문서에 적힌 증감 수치와 금액으로 계산한 값이 마지막 자리만 달라요({', '.join(pairs)}). "
            "원문이 반올림·절사한 차이로 보고, 계산은 원문 금액 기준으로 했어요.")
COMPARISON_CLARIFY = "비교할 지표와 두 연도를 질문에 함께 적어 주세요. 증감률은 기준연도도 알려 주세요."
COMPARISON_UNSUPPORTED = "이 비교 요청은 지원하지 않습니다. 두 시점의 같은 지표 금액 차이나 증감률을 물어 주세요."
NO_COMPARISON_VALUE = "비교할 원문 수치를 확인하지 못했습니다."
NO_EVIDENCE = "선택한 문서에서 질문과 관련된 근거를 찾지 못했습니다."
_CONTRADICTED_CODES = {"contradicted", "revision_failed", "revision_unavailable"}
_PASSTHROUGH_CODES = {"no_evidence_ref", "verification_failed", "table_check_needed"}
_VERDICTS = ("met", "not_met", "undetermined")


def _value(item: Any) -> Any:
    """엔진 Enum(str) 값을 평범한 문자열로 바꾼다."""
    return getattr(item, "value", item)


def public_code(engine_code: str) -> str:
    """엔진 미확인 사유를 공개 코드로 바꾼다(사유 문장은 고정 문구만 쓴다)."""
    if engine_code in _CONTRADICTED_CODES:
        return "contradicted"
    return engine_code if engine_code in _PASSTHROUGH_CODES else "insufficient"


def build_review(request_ref: str, mode: str, status: str, *, summary: str, answer: AnswerView,
                 notice: str | None = None, verified: list | None = None, unconfirmed: list | None = None,
                 sources: list | None = None, error_message: str | None = None, route: str | None = None,
                 status_label: str | None = None, comparison_memory: dict | None = None,
                 scope_notice: str | None = None) -> dict:
    unconfirmed = unconfirmed or []
    return {
        "schema_version": "1.1", "request_ref": request_ref, "mode": mode, "thread_status": status,
        "status_label": status_label or STATUS_LABELS[status], "summary_text": summary,
        "evidence_incomplete": (status not in ("complete", "clarification", "unsupported") or bool(unconfirmed))
                               and status_label != CHAT_STATUS_LABEL,
        "evidence_notice": notice, "elapsed_ms": 0, "verified_claims": verified or [],
        "unconfirmed_items": unconfirmed, "sources": sources or [], "error_message": error_message,
        "route": route, "answer": answer, "comparison_memory": comparison_memory, "scope_notice": scope_notice,
    }


def _evidence_entry(source: dict, docs: dict, *, summary: bool = False, include_search_only: bool = False) -> dict | None:
    chunk_id, key = source.get("chunk_id"), source.get("document_key")
    pages = [p for p in source.get("pages") or [] if type(p) is int and p >= 1]
    if (not isinstance(chunk_id, str) or key not in docs or not pages
            or bool(source.get("summary_passage")) != summary or source.get("reported_change") is not None):
        return None
    search_only = is_search_only(source)
    if search_only and not include_search_only:
        return None
    spans = source.get("source_spans") or source.get("context_source_spans") or []
    with_text = [*(source.get("context_source_spans") or []), *spans]
    source_refs = []
    for span in spans:
        # The region endpoint requires every highlighted block to be on the citation page.
        page = (span.get("source_locator") or {}).get("pdf_page") or span.get("pdf_page")
        if isinstance(span.get("block_id"), str) and (page is None or page == pages[0]):
            source_refs.append({"block_id": span["block_id"]})
    return {
        "block_texts": {s["block_id"]: s["text"] for s in with_text
                        if isinstance(s.get("block_id"), str) and isinstance(s.get("text"), str)},
        "block_pages": {s["block_id"]: page for s in with_text if isinstance(s.get("block_id"), str)
                        and type(page := (s.get("source_locator") or {}).get("pdf_page") or s.get("pdf_page")) is int},
        "chunk_id": chunk_id, "document_id": key, "document_version": docs[key]["document_version"],
        "pages": pages, "chunk_text": source.get("context_text" if search_only else "text") or "", "expanded_pages": [],
        "review_required": search_only or source.get("review_required", False),
        "search_only": search_only,
        "visual_region": bool(source.get("visual_region")),
        "image_reading": bool(source.get("image_reading")),
        "source_refs": source_refs,
    }


def evidence_index(sources: list[dict], docs: dict, *, include_search_only: bool = False,
                   by_claim: bool = False) -> dict[str, dict]:
    """엔진 sources를 청크별로 색인한다. 판정별 근거가 있으면 같은 청크의 주장별 원문도 보관한다."""
    index: dict[str, dict] = {}
    for source in sources:
        entry = _evidence_entry(source, docs, include_search_only=include_search_only)
        if entry is None:
            continue
        chunk_id = entry["chunk_id"]
        index.setdefault(chunk_id, entry)
        if by_claim and isinstance(claim_id := source.get("claim_id"), str):
            index.setdefault(f"{chunk_id}@{claim_id}", entry)
    return index


_HIGHLIGHT_YEAR = re.compile(r"(?<!\d)(?:\d{4}|[’'‘]\d{2})\s*년(?:도)?")
_HIGHLIGHT_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_HIGHLIGHT_WORD = re.compile(r"[^\W\d_]{2,}")
_HIGHLIGHT_ENDING = re.compile(r"(?:입니다|이다|에서|으로|은|는|이|가|을|를|의)$")


_LINE_CONTINUES = re.compile(r"(?:(?:^|\s|\))(?:및|또는|등)|[가-힣](?:을|를|의|와|과)|,)$")


def _citation_signature(text: str) -> tuple[set[str], set[str], set[str]]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    years = {re.sub(r"\D", "", year) for year in _HIGHLIGHT_YEAR.findall(normalized)}
    years = {f"20{year}" if len(year) == 2 else year for year in years}
    body = _HIGHLIGHT_YEAR.sub(" ", normalized)
    amounts = {amount.replace(",", "") for amount in _HIGHLIGHT_NUMBER.findall(body)}
    words = {_HIGHLIGHT_ENDING.sub("", word) for word in _HIGHLIGHT_WORD.findall(body)}
    return years, amounts, {word for word in words if len(word) >= 2}


def _focused_blocks(refs: list[dict], texts: dict[str, str], claim_text: str) -> list[str]:
    """Choose display boxes within verified evidence, without changing the verdict."""
    anchored = list(dict.fromkeys(ref["block_id"] for ref in refs if ref.get("verified_anchor") is True))
    if anchored:
        return anchored
    block_ids = list(dict.fromkeys(ref["block_id"] for ref in refs))
    if len(block_ids) <= 1 or not claim_text:
        return block_ids[:1]

    years, amounts, words = _citation_signature(claim_text)
    ranked = []
    for block_id in block_ids:
        text = texts.get(block_id, "")
        block_years, block_amounts, _ = _citation_signature(text)
        compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
        term_score = sum(min(len(word), 6) for word in words if word in compact)
        if years and block_years and not years & block_years:
            continue
        matches = amounts & block_amounts
        if (amounts and matches) or (not amounts and term_score):
            ranked.append((block_id, matches, term_score + 3 * len(years & block_years)))
    ranked.sort(key=lambda item: (len(item[1]), item[2]), reverse=True)
    if not amounts:
        return [item[0] for item in ranked[:1]]
    selected, covered = [], set()
    for block_id, matches, _ in ranked:
        if matches - covered:
            selected.append(block_id)
            covered.update(matches)
            if len(selected) == 3 or covered == amounts:
                break
    return selected


def _rows_with_missing_numbers(blocks: list[str], claim_text: str, texts: dict[str, str],
                               pages: dict[str, int], page: int) -> list[str]:
    """인용 문장의 수치가 고른 블록에 없으면 같은 쪽에서 그 수치와 행 이름이 함께 맞는 블록을 더한다.

    "국제교통비 제외 US$1,342.0"이 "포함" 행만 강조하던 문제를 막는다. 쪽이 확인된 블록만 보고, 수치가 같은
    블록이 여럿이면 문장의 낱말(행 제목)이 더 많이 겹치는 하나를 고른다. 겹침이 같아 고를 수 없으면 더하지 않는다.
    """
    if not claim_text:
        return blocks
    _, amounts, words = _citation_signature(claim_text)
    amounts = {amount for amount in amounts if len(amount.replace(".", "")) >= 2}  # 한 자리 수는 행을 특정하지 못한다
    covered = set().union(*(_citation_signature(texts.get(block, ""))[1] for block in blocks)) if blocks else set()
    added = list(blocks)
    for amount in sorted(amounts - covered):
        candidates = []
        for block_id, text in texts.items():
            if block_id in added or pages.get(block_id) != page:
                continue
            if amount in _citation_signature(text)[1]:
                compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
                candidates.append((sum(min(len(word), 6) for word in words if word in compact), block_id))
        candidates.sort(reverse=True)
        if candidates and candidates[0][0] > 0 and (len(candidates) == 1 or candidates[0][0] > candidates[1][0]):
            added.append(candidates[0][1])
    return added[:MAX_CITATION_BLOCKS]


def _whole_lines(blocks: list[str], refs: list[dict], texts: dict[str, str]) -> list[str]:
    """줄 중간에서 잘린 인용에 같은 쪽의 앞뒤 줄을 붙인다. 괄호가 열리거나 닫히지 않았거나 조사·접속어로 끝난 줄만 해당한다."""
    order = list(dict.fromkeys(ref["block_id"] for ref in refs))
    result: dict[str, None] = {}
    for block in blocks:
        first = last = order.index(block)
        text = lambda: " ".join(texts.get(item, "") for item in order[first:last + 1]).strip()
        while last - first < 2 and first > 0 and text().count(")") > text().count("("):
            first -= 1
        while last - first < 2 and last + 1 < len(order) and (
                text().count("(") > text().count(")") or _LINE_CONTINUES.search(text())):
            last += 1
        result.update(dict.fromkeys(order[first:last + 1]))
    return list(result)


def located_refs(verified_sources: list[dict] | None, refs: list[str], evidence: dict[str, dict],
                 claim_text: str = "", *, claim_id: str | None = None) -> list[str]:
    """검증 단계가 확인한 원문 위치(source_refs의 PDF 쪽·블록)로 각주 근거 키를 만든다.

    청크가 여러 쪽에 걸쳐도 각주는 실제로 확인된 쪽을 가리킨다. 위치 정보가 없으면 청크 첫 쪽을 쓴다.
    """
    keys: list[str] = []
    for source in verified_sources or []:
        chunk_id = source.get("chunk_id") if isinstance(source, dict) else None
        if not isinstance(chunk_id, str):
            continue
        claim_ref = f"{chunk_id}@{claim_id}"
        base_ref = claim_ref if claim_id is not None and claim_ref in evidence else chunk_id
        base = evidence.get(base_ref)
        if base is None:
            continue
        by_page: dict[int, list[dict]] = {}
        for ref in source.get("source_refs") or []:
            page = (ref.get("source_locator") or {}).get("pdf_page") if isinstance(ref, dict) else None
            if type(page) is int and page >= 1 and isinstance(ref.get("block_id"), str):
                by_page.setdefault(page, []).append(ref)
        for page, spans in sorted(by_page.items()):
            texts = base.get("block_texts") or {}
            blocks = _whole_lines(_focused_blocks(spans, texts, claim_text), spans, texts)
            blocks = _rows_with_missing_numbers(blocks, claim_text, texts, base.get("block_pages") or {}, page)
            key = f"{base_ref}@{page}:{tuple(sorted(blocks))!r}"
            excerpt = "\n".join(texts.get(block, "") for block in blocks).strip()
            evidence.setdefault(key, {**base, "pages": [page], "chunk_text": excerpt or base["chunk_text"],
                                      "source_refs": [{"block_id": block} for block in blocks]})
            keys.append(key)
        if not by_page:
            keys.append(base_ref)
    if keys:
        return list(dict.fromkeys(keys))
    return [f"{ref}@{claim_id}" if claim_id is not None and f"{ref}@{claim_id}" in evidence else ref
            for ref in refs if ref in evidence]


def cited_evidence(evidence: dict[str, dict], cited_chunks: set[str]) -> list[dict]:
    """각주에 쓰인 청크의 원문 목록(청크당 1건, 위치 별칭 제외)."""
    return [ev for ref, ev in evidence.items() if ref == ev["chunk_id"] and ref in cited_chunks]


def review_sources(evidence: list[dict], docs: dict) -> list[dict]:
    return [{"chunk_id": ev["chunk_id"], "document_id": ev["document_id"],
             "document_title": docs[ev["document_id"]]["title"], "document_version": ev["document_version"],
             "pages": ev["pages"], "excerpt": ev["chunk_text"][:EXCERPT_CHARS], "expanded_pages": [],
             "block_only": ev.get("block_only", False),
             "highlight_block_ids": [span["block_id"] for span in ev["source_refs"]] if ev.get("block_only") else [],
             **({"search_only": True} if is_search_only(ev) else {})}
            for ev in evidence]


def project_evidence_audit(report: dict | None, answer: AnswerView, docs: dict) -> EvidenceAudit | None:
    if report is None:
        return None
    candidates = []
    for row in report.get("candidates") or []:
        doc = docs.get(row.get("document_key"))
        rank, chunk, score = row.get("rank"), row.get("chunk_id"), row.get("score")
        if doc is None or type(rank) is not int or rank < 1 or not isinstance(chunk, str):
            continue
        pages = [p for p in row.get("pages") or [] if type(p) is int and 1 <= p <= doc["page_count"]]
        if pages:
            candidates.append(EvidenceCandidate(document_id=doc["document_id"], document_version=doc["document_version"],
                title=doc["title"], chunk_id=chunk, pages=pages, rank=rank, group=row.get("group"),
                score=score if type(score) in (int, float) and math.isfinite(score) else None))
    # Keep final references identical to the public inline citations, including their focused blocks.
    return EvidenceAudit(search_status=report.get("search_status"), candidates=candidates, citations=answer.citations)


SINGLE_OCCURRENCE = "single_occurrence_uncorroborated"
SAME_DOCUMENT = "same_document_consistency"
SUMMARY_SUBSTITUTED_NOTICE = "검증을 마치지 못한 문장은 같은 근거의 원문 발췌로 대신했습니다."
SUMMARY_OMITTED_NOTICE = "모델 입력 한도 안에 담지 못한 쪽이 있어 원문 발췌로 정리했습니다."


def _quoted(refs: list[str], evidence: dict[str, dict]) -> list[str]:
    """원문 문장과 위치(블록)가 모두 있는 인용만 남긴다."""
    return [ref for ref in refs if ref in evidence and (evidence[ref].get("chunk_text") or "").strip()
            and evidence[ref].get("source_refs")]


def _claim_verdict(verdict: str | None, refs: list[str], error: bool) -> tuple[str, str, list[str]]:
    """판정과 인용을 공개 규칙에 맞춘다. 실제 인용이 없는 확정 판정은 보류로 낮춘다."""
    if error or verdict is None:
        return "error", "이 주장에 대한 검증을 완료하지 못했습니다.", []
    if verdict == "supported" and refs:
        return "supported", "선택한 원문이 이 주장을 지지합니다.", refs
    if verdict == "contradicted" and refs:
        return "contradicted", UNCONFIRMED_REASONS["contradicted"], refs
    return "insufficient", UNCONFIRMED_REASONS["insufficient"], []


SINGLE_OCCURRENCE_DETAIL = "원문 기재 확인 (교차 근거 없음)"


def _origin_refs(entry: dict, evidence: dict[str, dict]) -> list[str]:
    """문서에서 뽑은 주장이 원래 적혀 있던 위치의 인용."""
    return _quoted(located_refs(entry.get("origin_sources"), [], evidence, entry.get("claim_text")
                                or entry.get("statement") or "", claim_id=entry.get("claim_id")), evidence)


def _claim_note(entry: dict) -> str | None:
    codes = [*(entry.get("reason_codes") or []), entry.get("evidence_note")]
    if SINGLE_OCCURRENCE in codes:
        return SINGLE_OCCURRENCE
    if SAME_DOCUMENT in codes:
        return SAME_DOCUMENT
    return None


def _claim_scope_example(docs: dict) -> str:
    fallback = "선택한 문서의 특정 쪽 주장을 뽑아 검증해 줘"
    if len(docs) != 1:
        return fallback
    key, doc = next(iter(docs.items()))
    title = re.sub(r"\.pdf$", "", (doc.get("title") or "").strip(), flags=re.IGNORECASE)
    # 업로드 파일 이름 앞에 붙은 문서 식별자는 예시에서 제외한다.
    title = re.sub(r"^[A-Za-z]{1,3}\d{1,3}(?:[_\s.-]+|$)", "", title).strip()
    if not title or title == key or title == doc.get("document_id"):
        return fallback
    count = doc.get("page_count")
    page = "1쪽" if type(count) is int and count > 0 else "특정 쪽"
    return f"‘{title}’ 문서 {page}의 주장을 뽑아 검증해 줘"


def project_t04(result: dict, docs: dict) -> dict:
    engine_sources = result.get("sources") or []
    evidence = evidence_index(engine_sources, docs, by_claim=True)
    # The same PDF block can be quoted at different offsets for separate claims.
    registry = CitationRegistry(evidence, docs, distinct_targets=True)
    items = []
    for finding in result["claim_result"]["findings"]:
        statement = finding["statement"]
        refs = _quoted(located_refs(finding.get("sources"), [], evidence, statement,
                                    claim_id=finding.get("claim_id")), evidence)
        verdict, detail, refs = _claim_verdict(finding.get("verdict"), refs, bool(finding.get("error_stage")))
        atoms = []
        raw_atoms = finding.get("atoms") or []
        if len(raw_atoms) > 1:
            for atom in raw_atoms:
                atom_sources = [*(atom.get("support_sources") or []), *(atom.get("counter_sources") or [])]
                atom_refs = _quoted(located_refs(atom_sources, [], evidence, atom["claim_text"],
                                                 claim_id=atom.get("claim_id")), evidence)
                atom_verdict, atom_detail, atom_refs = _claim_verdict(atom.get("verdict"), atom_refs,
                                                                      bool(atom.get("error_stage")))
                if _claim_note(atom) == SINGLE_OCCURRENCE and atom_verdict == "insufficient":
                    atom_detail, atom_refs = SINGLE_OCCURRENCE_DETAIL, _origin_refs(atom, evidence)
                atoms.append(ClaimAtomItem(text=atom["claim_text"], verdict=atom_verdict, detail=atom_detail,
                                           cite=registry.numbers(atom_refs), note=_claim_note(atom)))
        # 확인 건수는 공개 판정(인용 검사 후)으로 다시 센다. 엔진 집계를 그대로 믿지 않는다.
        total, confirmed = len(atoms), sum(atom.verdict == "supported" for atom in atoms)
        label = f"{total}개 중 {confirmed}개 확인" if total > 1 else None
        if atoms and verdict == "supported" and confirmed < total:
            verdict, detail, refs = "insufficient", UNCONFIRMED_REASONS["insufficient"], []
        note = _claim_note(finding)
        if note == SINGLE_OCCURRENCE and verdict == "insufficient":
            # 문서에 그대로 적힌 주장인데 다른 곳에서 함께 확인되지 않았다: "근거 부족" 대신 원래 쪽을 보인다.
            detail, refs = SINGLE_OCCURRENCE_DETAIL, _origin_refs(finding, evidence)
        items.append(ClaimVerdictItem(statement=statement, verdict=verdict, detail=detail, cite=registry.numbers(refs),
                                      atoms=atoms, confirmed_label=label, note=note))
    verdicts = {item.verdict for item in items}
    claim_result = result["claim_result"]
    if not items:
        status = "clarification" if claim_result.get("reason") == "needs_claim_scope" else "insufficient"
    elif verdicts == {"error"}:
        status = "error"
    elif verdicts == {"insufficient"}:
        status = "insufficient"
    elif verdicts <= {"supported", "contradicted"}:
        status = "complete"
    else:
        status = "partial"
    notice = None
    if unprocessed := claim_result.get("unprocessed"):
        status = "partial" if status == "complete" else status
        notice = f"주장 {len(unprocessed)}건은 한 번에 검증할 수 있는 수(8건)를 넘거나 시간 안에 처리하지 못해 제외했습니다."
    citations = registry.citations()
    sources = cited_evidence(evidence_index(engine_sources, docs), {citation.chunk_id for citation in citations})
    if not items and status == "clarification":
        summary = f"주장을 뽑을 문서와 쪽을 알려 주세요. 예: '{_claim_scope_example(docs)}'"
        answer = compose_text(summary)
    else:
        summary = f"주장 {len(items)}건을 원문과 대조했습니다." if items else "검증할 주장을 찾지 못했습니다."
        answer = AnswerView(blocks=[ClaimVerdictBlock(items=items)] if items else compose_text(summary).blocks,
                            citations=citations, notices=[])
    return {"status": status, "summary": summary, "notice": notice,
            "sources": review_sources(sources, docs), "error_message": "주장 검증을 완료하지 못했습니다." if status == "error" else None,
            "answer": answer}


def _summary_sections(document: dict, evidence: dict, registry: CitationRegistry, key: str,
                      limit: int | None = None) -> list[SummarySection]:
    """절별 원문 발췌. limit이 있으면 문서 전체에서 그 수만큼만 보인다("3줄로"인데 요약 문장이 없는 경우)."""
    sections = []
    shown = 0
    for section in document["sections"] + document["themes"]:
        refs = [f"{key}:{ref}" for ref in section["passage_refs"] if f"{key}:{ref}" in evidence]
        if limit is None:
            passages = [AnswerSegment(text=evidence[ref]["chunk_text"], cite=registry.numbers([ref])) for ref in refs]
        else:
            # 줄 수를 지정하면 표 제목·단위·행, 줄바꿈으로 나뉜 문장을 한 줄(의미 단위)로 묶어 센다.
            units = _excerpt_units(refs, evidence)[:max(0, limit - shown)]
            shown += len(units)
            passages = [AnswerSegment(text=" ".join(" ".join(evidence[ref]["chunk_text"].split()) for ref in unit),
                                      cite=registry.numbers(unit)) for unit in units]
        if passages:
            sections.append(SummarySection(heading=section["title"], passages=passages))
    return sections


def _excerpt_units(refs: list[str], evidence: dict) -> list[list[str]]:
    """이어지는 발췌를 의미 단위로 묶는다: 문장이 끝나거나 표 행(값이 있는 줄)이 나오면 한 단위를 닫는다."""
    units, current = [], []
    for ref in refs:
        current.append(ref)
        text = evidence[ref]["chunk_text"].strip()
        if _SENTENCE_FINAL.search(text) or "|" in text or re.search(r"\d", text) or len(current) >= 4:
            units.append(current)
            current = []
    if current:
        units.append(current)
    return units


def _round_robin(total: int, available: list[int]) -> list[int]:
    """전체 total 줄을 앞 문서부터 한 줄씩 돌아가며 나눈다. 각 몫은 그 문서가 가진 줄 수를 넘지 않는다."""
    shares = [0] * len(available)
    while sum(shares) < total and any(share < limit for share, limit in zip(shares, available)):
        for index, limit in enumerate(available):
            if sum(shares) < total and shares[index] < limit:
                shares[index] += 1
    return shares


def _document_incomplete(document: dict) -> bool:
    return bool(document.get("unavailable_pages") or document.get("pending_pages")
                or document.get("page_count") is None
                or len(document.get("examined_pages") or []) < (document.get("page_count") or 0))


def _summary_plan(document: dict, evidence: dict, result: dict) -> dict:
    """문서 하나에서 공개할 요약 문장(문장, 인용)과 줄 수 제한. 각주 번호는 아직 매기지 않는다."""
    key = document["document_key"]
    written = document.get("written") or {}
    fmt = written.get("output_format") or result["summary_result"].get("output_format") or {}
    sentences = []
    for sentence in written.get("sentences") or []:
        origin = sentence.get("origin")
        if origin not in ("c1", "c2", "excerpt"):
            continue  # 알 수 없는 출처의 문장은 공개하지 않는다
        if origin in ("c1", "c2") and sentence.get("verdict") != "supported":
            continue  # 검증을 통과하지 못한 생성 문장은 공개하지 않는다
        refs = [ref for ref in (f"{key}:{ref}" for ref in sentence.get("evidence_refs") or [])
                if ref in evidence and (evidence[ref].get("chunk_text") or "").strip()]
        if origin == "excerpt":
            # 발췌 대체 문장은 인용한 원문 그대로여야 한다.
            # 줄바꿈으로 나뉜 블록을 이은 문장이면 인용한 블록을 순서대로 이은 원문에 들어 있어야 한다.
            text = " ".join(sentence["text"].split())
            joined = " ".join(" ".join(evidence[ref]["chunk_text"].split()) for ref in refs)
            if not text or not (text in joined or any(text in " ".join(evidence[ref]["chunk_text"].split())
                                                      for ref in refs)):
                continue
        if not refs:
            continue  # 인용이 없는 문장은 어떤 출처든 내보내지 않는다
        sentences.append((sentence["text"], refs, origin))
    excerpts = sum(len(_excerpt_units([f"{key}:{ref}" for ref in section["passage_refs"] if f"{key}:{ref}" in evidence],
                                      evidence)) for section in document["sections"] + document["themes"])
    limit = fmt.get("max_sentences") if isinstance(fmt.get("max_sentences"), int) else None
    return {"format": fmt, "sentences": sentences, "excerpts": excerpts, "limit": limit}


_SENTENCE_FINAL = re.compile(r"[.!?。]\s*$|(?:다|요|함|음|됨|임)\s*$")


def project_t05(result: dict, docs: dict) -> dict:
    evidence = {}
    for source in result["sources"]:
        entry = _evidence_entry(source, docs, summary=True)
        if entry and entry["source_refs"]:
            ref = f'{entry["document_id"]}:{entry["chunk_id"]}'
            evidence[ref] = {**entry, "chunk_id": ref, "block_only": True}
    registry = CitationRegistry(evidence, docs)
    view = result["summary_result"].get("view") or "overview"
    documents = result["summary_result"]["documents"]
    plans = {document["document_key"]: _summary_plan(document, evidence, result) for document in documents}
    # 여러 문서에 줄 수를 지정하면 전체 줄 수를 문서마다 돌아가며 나눈다.
    limits = {plan["limit"] for plan in plans.values()}
    budgets = None
    if len(plans) > 1 and len(limits) == 1 and (total := next(iter(limits))) is not None and view != "by_page":
        keys = list(plans)
        shares = _round_robin(total, [len(plans[key]["sentences"]) or plans[key]["excerpts"] for key in keys])
        budgets = dict(zip(keys, shares))
    blocks = []
    generated = False
    hidden_incomplete = False
    for document in documents:
        key = document["document_key"]
        written = document.get("written") or {}
        fmt = plans[key]["format"]
        # 검증된 요약 문장을 먼저 등록해 각주 번호가 화면 순서를 따르게 한다.
        publishable = plans[key]["sentences"]
        limit = plans[key]["limit"] if budgets is None else budgets[key]
        if limit == 0 and (publishable or plans[key]["excerpts"]):
            # 전체 줄 수 몫이 없는 문서는 보이지 않는다. 읽지 못한 쪽은 완료 상태 계산에 남긴다.
            hidden_incomplete = hidden_incomplete or _document_incomplete(document)
            continue
        if view == "overview" and limit is None and fmt.get("length") == "short":
            limit = 2  # 요약 문장 없이 원문 발췌만 있어도 문서마다 두 줄까지만 보인다.
        if limit is not None:
            publishable = publishable[:limit]
        sentences = [AnswerSegment(text=text, cite=registry.numbers(refs)) for text, refs, _ in publishable]
        shown_origins = {origin for _, _, origin in publishable}
        generated = generated or bool(shown_origins & {"c1", "c2"})  # 화면에 남은 문장 기준
        rows = []
        if view == "by_page":
            for page in document["pages"]:
                segments = []
                # 쪽의 첫 문장을 보인다. 줄바꿈으로 블록이 나뉘었으면 문장이 끝날 때까지(최대 4블록) 이어 붙인다.
                refs = [(ref, passage.get("kind", "text")) for passage in page.get("passages") or []
                        if (ref := f'{key}:{passage["ref"]}') in evidence]
                chosen = []
                for ref, kind in refs[:4]:
                    if chosen and kind != "text":
                        break
                    chosen.append(ref)
                    if kind != "text" or _SENTENCE_FINAL.search(evidence[ref]["chunk_text"]):
                        break
                if chosen:
                    text = " ".join(" ".join(evidence[ref]["chunk_text"].split()) for ref in chosen)
                    segments.append(AnswerSegment(text=text, cite=registry.numbers(chosen)))
                status = ("pending_review" if page.get("pending_spans") and not segments else page["status"])
                rows.append(SummaryPageRow(page=page["pdf_page"], status=status, segments=segments))
        # "핵심 3줄로" 같은 줄 수 지정 요청은 그 문장과 실제 각주만 보인다(원문 발췌 전체를 다시 붙이지 않음).
        compact = bool(sentences) and limit is not None
        sections = (_summary_sections(document, evidence, registry, key, None if sentences else limit)
                    if view != "by_page" and not compact else [])
        pending = document.get("pending_pages") or [page["pdf_page"] for page in document["pages"] if page["pending_spans"]]
        notice = None
        if written.get("omitted_pages"):
            notice = SUMMARY_OMITTED_NOTICE
        elif "excerpt" in shown_origins and sentences:
            notice = SUMMARY_SUBSTITUTED_NOTICE
        mode = written.get("mode") if written.get("mode") in ("generated", "extractive", "mixed") else "extractive"
        if sentences:  # 줄 수로 잘라낸 뒤 실제로 보이는 문장의 출처로 표시 방식을 정한다
            mode = ("extractive" if shown_origins == {"excerpt"} else "mixed" if "excerpt" in shown_origins
                    else "generated")
        blocks.append(DocumentSummaryBlock(title=docs[key]["title"], page_count=document["page_count"],
            examined_count=len(document["examined_pages"]), unavailable_pages=document["unavailable_pages"],
            pending_pages=pending, sections=sections, mode=mode if sentences else "extractive",
            form=fmt.get("form") if fmt.get("form") in ("sentences", "bullets", "table", "outline") else "sentences",
            view=view, sentences=sentences, excerpts=sections if sentences else [], pages=rows, notice=notice))
    citations = registry.citations()
    unprocessed = any(document.get("unprocessed_pages") for document in result["summary_result"]["documents"])
    incomplete = unprocessed or hidden_incomplete or any(
        (not block.sections and not block.sentences and not block.pages) or block.page_count is None
        or block.unavailable_pages or block.pending_pages
        or (block.page_count is not None and block.examined_count < block.page_count) for block in blocks)
    status = "insufficient" if not citations else "partial" if incomplete else "complete"
    if not citations:
        summary = NO_VERIFIED_ANSWER
    elif view == "by_page":
        summary = "문서의 각 쪽에서 확인한 원문입니다."
    elif any(block.sentences for block in blocks) and generated:
        summary = "문서 전체 쪽을 확인하고 원문과 대조해 통과한 요약 문장입니다."
    else:
        summary = "문서 전체 범위에서 확인한 주요 원문입니다."
    answer = AnswerView(blocks=blocks, citations=citations, notices=[])
    return {"status": status, "summary": summary, "notice": None, "error_message": None, "answer": answer,
            "sources": review_sources(cited_evidence(evidence, {citation.chunk_id for citation in citations}), docs)}


def project_search(result: dict, docs: dict) -> dict:
    evidence = evidence_index(result.get("sources") or [], docs, include_search_only=True)
    used = list(evidence.values())
    answer = compose_search(used, docs)
    if any(is_search_only(entry) for entry in used):
        answer.notices.append(AnswerNotice(code="search_only", text="검색 전용 항목은 미검증 그림 설명이며 인용 근거로 쓰이지 않습니다."))
    return {"status": "complete" if used else "insufficient",
            "summary": answer.blocks[0].segments[0].text,
            "notice": None if used else "검색어를 바꾸거나 다른 문서를 선택해 보세요.",
            "sources": review_sources(used, docs), "answer": answer}


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def project_t01(result: dict, docs: dict, rejected_texts: frozenset[str] = frozenset(), *,
                table_check_texts: dict[str, str] | None = None, table_refs: set[str] | None = None,
                related_figures: list[dict] | None = None) -> dict:
    """T-01 → paragraph. 확정 주장과 표 확인이 필요한 주장을 각각 표시한다.

    `rejected_texts`: H-02 원본에서 반박(contradicted)된 초안 문장(정규화). 같은 문장의 확정 사본도
    공개하지 않는다(판정이 충돌한 문장은 보류). 이슈 #58-4: 단순 근거 부족·검증 실패 사본은 반대 근거가
    아니므로 확인된 사본을 숨기지 않는다.
    """
    workflow = result["workflow_result"]
    sources = result.get("sources") or []
    evidence = evidence_index(sources, docs)
    table_check_texts = table_check_texts or {}
    table_refs = (table_refs or set()) | {source.get("chunk_id") for source in sources if is_table_figure_layer(source)}
    notices: list[AnswerNotice] = []
    verified, unconfirmed = [], []
    table_checks: list[tuple[str, list[str]]] = []
    blocked = set(rejected_texts) | {_norm(item["claim_text"]) for item in workflow["unconfirmed_items"]
                                     if isinstance(item.get("claim_text"), str)
                                     and item.get("reason_code") in _CONTRADICTED_CODES}
    blocked.update(_norm(claim_text) for claim_text in table_check_texts.values())
    cite_refs: dict[str, list[str]] = {}
    for claim in workflow["verified_claims"]:
        refs = [ref for ref in claim["evidence_refs"] if ref in evidence]
        if _norm(claim["claim_text"]) in blocked:
            unconfirmed.append(unconfirmed_item(claim["claim_id"], refs, "contradicted"))
            continue
        if not refs:
            unconfirmed.append(unconfirmed_item(claim["claim_id"], [], "no_evidence_ref"))
            continue
        verified.append({"claim_id": claim["claim_id"], "claim_text": claim["claim_text"], "verdict": "supported",
                         "reason": None, "evidence_refs": refs})
        cite_refs[claim["claim_id"]] = located_refs(claim.get("sources"), refs, evidence, claim["claim_text"])
    unanswered = 0
    for number, item in enumerate(workflow["unconfirmed_items"], 1):
        if item["reason_code"] == "scope_limited":
            notices.append(AnswerNotice(code="scope_limited", text=SCOPE_LIMITED_NOTICE))
            continue
        if item["reason_code"] == "differing_values":
            notices.append(AnswerNotice(code="differing_values", text=DIFFERING_VALUES_NOTICE))
            continue
        claim_id = item.get("claim_id") or f"item_{number:03d}"
        refs = list(item.get("evidence_refs") or [])
        if not item.get("claim_id") and not refs and item["reason_code"] != "table_check_needed":
            # 주장 ID도 인용도 없는 미답변 항목은 빈 항목(claim_text: null)으로 내보내지 않고 건수만 반영한다.
            unanswered += 1
            continue
        unconfirmed.append(unconfirmed_item(claim_id, refs, public_code(item["reason_code"])))
        if item["reason_code"] == "table_check_needed":
            claim_text = item.get("claim_text") or table_check_texts.get(claim_id)
            if isinstance(claim_text, str) and claim_text.strip():
                display_text = re.sub(r"(?<=\d)([ \t]*)~([ \t]*)(?=\d)", r"\1-\2", claim_text)
                if "~" in display_text:
                    display_text = "표 값을 확인하지 못한 문장이 있습니다."
                table_checks.append((f"[표 확인 필요] {display_text}",
                                     [ref for ref in refs if ref in table_refs and ref in evidence]))
    cited = [ref for entry in (*verified, *unconfirmed) for ref in entry["evidence_refs"]]
    used = [evidence[ref] for ref in (list(dict.fromkeys(cited)) or list(evidence))
            if ref in evidence and evidence[ref]["chunk_id"] == ref]
    contradicted = sum(entry["verdict"] == "contradicted" for entry in unconfirmed)
    if workflow["status"] == "error":
        status, summary = "error", "답변을 생성하지 못했습니다."
        notice = "AI 응답 없이 검색된 원문만 제공합니다." if used else None
    elif verified:
        status = "partial" if unconfirmed or unanswered else "complete"
        summary = " ".join(claim["claim_text"] for claim in verified)
        notice = "일부 주장은 근거로 확인되지 않아 답변에서 제외했습니다." if unconfirmed or unanswered else None
    elif not used:
        status, summary, notice = "insufficient", NO_EVIDENCE, "질문 표현을 바꾸거나 다른 문서를 선택해 보세요."
    else:
        status, summary, notice = "insufficient", NO_VERIFIED_ANSWER, "검색된 원문을 직접 확인해 주세요."
    if contradicted:
        extra = f"근거와 충돌한 주장 {contradicted}건은 내용을 표시하지 않습니다."
        notice = f"{notice} {extra}" if notice else extra
    figures = {}
    if status == "error":
        answer = compose_text(ENGINE_ERROR_MESSAGE)
    else:
        figure_sources = [source for source in related_figures or [] if is_search_only(source)
                          and source.get("chunk_id") not in evidence]
        figures = evidence_index(figure_sources, docs, include_search_only=True)
        answer = compose_t01(verified, evidence, docs, len(unconfirmed) + unanswered, cite_refs,
                             fallback_text=NO_VERIFIED_ANSWER if unconfirmed or unanswered else summary,
                             table_checks=table_checks, figures=figures)
    answer.notices.extend(notices)
    return {"status": status, "summary": summary, "notice": notice, "verified": verified,
            "unconfirmed": unconfirmed, "sources": review_sources([*used, *figures.values()], docs), "answer": answer,
            "error_message": ENGINE_ERROR_MESSAGE if status == "error" else None}


ENGINE_ERROR_MESSAGE = "AI 응답을 받지 못해 답변을 만들지 못했습니다. 모델 연결 상태를 확인해 주세요."


def project_t02(result: dict, docs: dict, labels: dict[str, str] | None = None) -> dict:
    """T-02 → checklist. 조건 라벨은 사용자 기준 문장(N-05 source_quote가 그 일부일 때만), 근거는 확정 판정만 인용한다."""
    labels = labels or {}
    criteria = result["criteria_result"]
    evidence = evidence_index(result.get("sources") or [], docs, by_claim=True)
    registry = CitationRegistry(evidence, docs)
    items: list[ChecklistItem] = []
    counts = dict.fromkeys(_VERDICTS, 0)
    for finding in criteria["findings"]:
        original = finding["original_text"]
        for condition in finding["conditions"]:
            verdict = _value(condition["verdict"])
            verdict = verdict if verdict in _VERDICTS else "undetermined"
            label = labels.get(condition["condition_id"])
            label = label if isinstance(label, str) and label.strip() and label in original else original
            detail, refs = UNDETERMINED_DETAIL, []
            if verdict != "undetermined":
                text = condition.get("verified_claim_text")
                detail = text if isinstance(text, str) and text.strip() else None
                refs = located_refs(condition.get("sources"),
                                    [ref for ref in condition["evidence_refs"] if ref in evidence], evidence, detail or label,
                                    claim_id=condition.get("claim_id"))
            counts[verdict] += 1
            items.append(ChecklistItem(label=label.strip(), verdict=verdict, detail=detail,
                                       cite=registry.numbers(refs)))
    notices: list[AnswerNotice] = []
    if criteria["unprocessed_criteria"]:
        notices.append(AnswerNotice(code="criteria_unprocessed", text=UNPROCESSED_NOTICE))
    if items and (_value(criteria["status"]) == "partial" or criteria["evidence_incomplete"]):
        notices.append(AnswerNotice(code="partial_criteria", text=PARTIAL_CRITERIA_NOTICE))
    decided = counts["met"] + counts["not_met"]
    if _value(criteria["status"]) == "error":
        status = "error"
    elif not items:
        status = "clarification" if criteria["unprocessed_criteria"] else "insufficient"
    elif decided:
        status = "complete" if not counts["undetermined"] and not criteria["unprocessed_criteria"] else "partial"
    else:
        status = "insufficient"
    if status == "error":
        answer = compose_text(ENGINE_ERROR_MESSAGE)
        summary = "답변을 생성하지 못했습니다."
    elif not items:
        summary = UNPROCESSED_NOTICE if status == "clarification" else NO_EVIDENCE
        answer = compose_text(summary)
    else:
        summary = (f"기준 조건 {len(items)}개: 충족 {counts['met']} · 미충족 {counts['not_met']} · "
                   f"미확정 {counts['undetermined']}")
        answer = AnswerView(blocks=[ChecklistBlock(summary=summary, items=items)],
                            citations=registry.citations(), notices=[])
    answer.notices.extend(notices)
    used = cited_evidence(evidence, {citation.chunk_id for citation in registry.citations()})
    text = " ".join([summary, *(f"{item.label}: {item.verdict}" for item in items)])
    return {"status": status, "summary": text, "notice": notices[0].text if notices else None,
            "sources": review_sources(used, docs), "answer": answer,
            "error_message": ENGINE_ERROR_MESSAGE if status == "error" else None}


def _topic(word: str) -> str:
    """한국어 주제 조사(은/는)를 끝 글자 받침으로 고른다."""
    last = word.strip()[-1:] if word.strip() else ""
    if "가" <= last <= "힣":
        return "은" if (ord(last) - 0xAC00) % 28 else "는"
    return "은(는)"


def project_t03(result: dict, docs: dict, *, distinct_targets: bool = False) -> dict:
    """T-03 → comparison. 검증된 원문 수치와 코드 계산값만 문장으로 쓰고, 계산식은 접힌 formula에 둔다."""
    comparison = result["comparison_result"]
    spec = comparison.get("spec") or {}
    evidence = evidence_index(result.get("sources") or [], docs)
    chunk_for: dict[str, str] = {}
    for source in result.get("sources") or []:  # 목표값마다 실제 값이 확인된 쪽·블록을 각주로 쓴다
        entry = _evidence_entry(source, docs) if isinstance(source.get("target_id"), str) else None
        if entry is not None:
            evidence.setdefault(entry["chunk_id"], entry)
            chunk_for[source["target_id"]] = key = f"{entry['chunk_id']}#{source['target_id']}"
            evidence[key] = entry
    targets = {target["target_id"]: target for target in spec.get("targets") or []}
    metric = spec.get("metric") or ""
    values = {value["target_id"]: value for value in comparison.get("verified_values") or []}
    parts: list[tuple[str, list[str]]] = []
    displayed_targets: list[str] = []
    for target_id, target in targets.items():
        value = values.get(target_id)
        if value and value.get("raw_value_text"):
            label, raw, unit = target["period"]["label"], value["raw_value_text"], value.get("raw_unit")
            if unit and raw.rstrip(")")[-1:].isdigit():  # 단위가 표 머리글에만 있는 값
                raw += unit
            displayed_targets.append(target_id)
            parts.append((f"{label} {metric}{_topic(metric)} {raw}입니다.",
                          [chunk_for[target_id]] if target_id in chunk_for else []))
    computed = [calc for calc in comparison.get("calculations") or [] if calc.get("status") == "computed"]
    baseline = targets.get(spec.get("baseline_target_id") or "")
    others = [t for key, t in targets.items() if baseline is not None and key != baseline["target_id"]]
    lead = f"{baseline['period']['label']} 대비 {others[0]['period']['label']} " if baseline and others else ""
    for calc in computed:
        name = "차이" if calc["operation"] == "difference" else "증감률"
        parts.append((f"{lead}{name}{_topic(name)} {calc['display_value']}{calc['unit']}입니다.", []))
    formula = None
    if computed and comparison.get("formula_display"):
        detail = "; ".join(_calculation_detail(calc, values) for calc in computed)
        note = None
        if spec.get("baseline_source") == "default_earlier_period" and baseline:
            note = f"기준연도를 지정하지 않아 앞선 시점({baseline['period']['label']})을 기준으로 계산했습니다."
        formula = ComparisonFormula(display=comparison["formula_display"], detail=detail, baseline_note=note)
    notices: list[AnswerNotice] = []
    outcome, engine_status = comparison.get("outcome"), _value(comparison["status"])
    if engine_status == "error":
        status = "error"
    elif outcome == "needs_clarification":
        status = "clarification"
    elif outcome == "unsupported_comparison":
        status = "unsupported"
    elif (engine_status == "success" and outcome in (None, "comparison_confirmed")
          and bool(targets) and set(displayed_targets) == targets.keys()
          and set(spec.get("operations") or []) <= {calc["operation"] for calc in computed}):
        status = "complete"
    elif parts:
        status = "partial"
        missing = [target["period"]["label"] for key, target in targets.items() if key not in displayed_targets]
        text = (f"{', '.join(missing)} 값은 원문에서 확인하지 못했습니다. 확인된 값만 표시합니다."
                if missing else COMPARISON_WITHHELD_NOTICE)
        notices.append(AnswerNotice(code="comparison_withheld", text=text))
    else:
        status = "insufficient"
    changes = comparison.get("reported_changes") or []
    if any(not change.get("matches", True) and not change.get("rounding_only") for change in changes):
        notices.append(AnswerNotice(code="reported_change_mismatch", text=REPORTED_CHANGE_NOTICE))
    elif rounding := reported_rounding_notice(changes):
        notices.append(AnswerNotice(code="reported_change_rounding", text=rounding))
    if computed and (basis := table_row_basis_notice(comparison.get("issues"))):
        notices.append(AnswerNotice(code="table_row_basis", text=basis))
    value_citations: dict[str, list[int]] = {}
    if status in ("complete", "partial"):
        answer = compose_comparison(parts, formula, evidence, docs, distinct_targets=distinct_targets)
        block = answer.blocks[0]
        if distinct_targets and isinstance(block, ComparisonBlock):
            value_citations = {target_id: segment.cite for target_id, segment in zip(displayed_targets, block.sentence)}
        summary = " ".join(text for text, _ in parts)
    else:
        summary = {"error": ENGINE_ERROR_MESSAGE, "clarification": COMPARISON_CLARIFY,
                   "unsupported": COMPARISON_UNSUPPORTED}.get(status, NO_COMPARISON_VALUE)
        answer = compose_text(summary)
    answer.notices.extend(notices)
    used = cited_evidence(evidence, {citation.chunk_id for citation in answer.citations})
    return {"status": status, "summary": summary if status != "error" else "답변을 생성하지 못했습니다.",
            "notice": notices[0].text if notices else None, "sources": review_sources(used, docs),
            "answer": answer, "error_message": ENGINE_ERROR_MESSAGE if status == "error" else None,
            "comparison_memory": result.get("comparison_memory"), "value_citations": value_citations}


def _number(value: dict | None) -> str:
    text = (value or {}).get("converted_decimal_str") or (value or {}).get("parsed_decimal_str") or "?"
    try:
        return format(Decimal(text), ",")
    except InvalidOperation:
        return text


def _calculation_detail(calc: dict, values: dict[str, dict]) -> str:
    """접힌 계산식의 수치 전개. 피연산자는 검증된 원문 값, 결과는 엔진이 반올림한 표시값이다."""
    operands = [*calc["operand_target_ids"][:2], None, None]  # 엔진 순서: [비교 대상, 기준]
    b, a = _number(values.get(operands[0] or "")), _number(values.get(operands[1] or ""))
    if calc["operation"] == "difference":
        return f"차이 = {b} − {a} = {calc['display_value']}{calc['unit']}"
    return f"증감률 = ({b} − {a}) ÷ {a} × 100 ≈ {calc['display_value']}{calc['unit']}"


def comparison_choices(context: dict | None) -> list[AnswerChoice]:
    """엔진 비교 명확화 후보 → 선택 칩. 기준연도 선택이면 연도 칩, 그 밖에는 비교 항목 칩."""
    if not isinstance(context, dict):
        return []
    baseline = context.get("reason") == "baseline_required"
    choices = []
    for candidate in context.get("candidates") or []:
        years = candidate.get("years") or []
        if baseline:
            label = f"{candidate.get('baseline_year')}년 기준"
        else:
            label = f"{candidate.get('metric')} · {'·'.join(str(y) for y in years)}년 · {candidate.get('title')}"
        choices.append(AnswerChoice(label=label, choice=candidate["ref"],
                                    baseline_year=candidate.get("baseline_year") if baseline else None))
    return choices


def _shift_cites(value, offset: int):
    """답변 블록 안의 각주 번호(cite)를 offset만큼 민다. 블록 구조는 그대로 둔다."""
    if isinstance(value, dict):
        return {key: ([n + offset for n in item] if key == "cite" else _shift_cites(item, offset))
                for key, item in value.items()}
    if isinstance(value, list):
        return [_shift_cites(item, offset) for item in value]
    return value


def merge_reviews(request_ref: str, mode: str, parts: list[tuple[str, dict]], *, route: str | None) -> dict:
    """이슈 #59: 차례로 실행한 작업 결과를 작업 이름 문단 아래 순서대로 잇는다.

    각주 번호는 앞 결과 뒤로 이어 매기고, 상태는 모두 완료면 완료, 하나라도 결과가 있으면 일부 확인,
    결과가 하나도 없으면 첫 결과의 상태를 쓴다. 후보 선택 칩은 작업 하나에만 해당하므로 합친 답에는 넣지 않는다.
    """
    blocks, citations, notices, verified, unconfirmed, sources = [], [], [], [], [], []
    candidates, summaries, errors, statuses, memory, search_status = [], [], [], [], None, None
    for label, review in parts:
        answer = review["answer"] if isinstance(review["answer"], AnswerView) else AnswerView.model_validate(review["answer"])
        offset = len(citations)
        blocks.append(ParagraphBlock(segments=[AnswerSegment(text=f"[{label}]", cite=[])]))
        if not answer.blocks:
            blocks.append(ParagraphBlock(segments=[AnswerSegment(text=review["summary_text"], cite=[])]))
        blocks.extend(_shift_cites(block.model_dump(), offset) for block in answer.blocks)
        citations.extend(citation.model_copy(update={"n": citation.n + offset}) for citation in answer.citations)
        notices.extend(notice for notice in answer.notices if notice not in notices)
        verified.extend(review["verified_claims"])
        unconfirmed.extend(review["unconfirmed_items"])
        sources.extend(source for source in review["sources"] if source not in sources)
        summaries.append(f"{label}: {review['summary_text']}")
        if review.get("error_message"):
            errors.append(f"{label}: {review['error_message']}")
        statuses.append(review["thread_status"])
        memory = memory or review.get("comparison_memory")
        audit = review.get("evidence_audit")
        if audit is not None:
            audit = audit if isinstance(audit, EvidenceAudit) else EvidenceAudit.model_validate(audit)
            candidates.extend(audit.candidates)
            if audit.search_status is not None:
                order = {"success": 0, "partial": 1, "error": 2}
                search_status = max(filter(None, (search_status, audit.search_status)), key=order.__getitem__)
    if all(status == "complete" for status in statuses):
        status = "complete"
    elif any(status in ("complete", "partial") for status in statuses):
        status = "partial"
    else:
        status = statuses[0]
    answer = AnswerView.model_validate({"blocks": blocks, "citations": [c.model_dump() for c in citations],
                                       "notices": [n.model_dump() for n in notices]})
    review = build_review(request_ref, mode, status, summary=" / ".join(summaries), answer=answer, verified=verified,
                          unconfirmed=unconfirmed, sources=sources, error_message="\n".join(errors) or None,
                          route=route, comparison_memory=memory)
    audit = (EvidenceAudit(search_status=search_status, candidates=candidates, citations=answer.citations)
             if any(review.get("evidence_audit") is not None for _, review in parts) else None)
    return {**review, "evidence_audit": audit}
