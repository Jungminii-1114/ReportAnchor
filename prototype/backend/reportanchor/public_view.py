"""공개 FinalReview와 AnswerView 스키마 및 조립 함수."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

EXCERPT_CHARS = 300
NO_VERIFIED_ANSWER = "근거로 확인된 답변이 없습니다."
CLAIMS_EXCLUDED_NOTICE = "일부 항목은 문서에서 충분한 근거를 확인하지 못해 제외했습니다."
UNCONFIRMED_REASONS = {
    "contradicted": "근거 원문과 일치하지 않습니다.",
    "insufficient": "근거만으로 주장을 확인할 수 없습니다.",
    "no_evidence_ref": "인용한 근거를 확인할 수 없습니다.",
    "verification_failed": "검증 결과가 없습니다.",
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


AnswerBlock = Annotated[ParagraphBlock | ChecklistBlock | ComparisonBlock, Field(discriminator="type")]


class Citation(BaseModel):
    n: int = Field(ge=1)
    document_id: str
    document_version: str
    title: str
    chunk_id: str
    page: int = Field(ge=1)
    quote: str = Field(max_length=EXCERPT_CHARS)
    highlight_block_ids: list[str]


class AnswerNotice(BaseModel):
    code: str
    text: str


class AnswerView(BaseModel):
    blocks: list[AnswerBlock]
    citations: list[Citation]
    notices: list[AnswerNotice]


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
    reason_code: Literal["contradicted", "insufficient", "no_evidence_ref", "verification_failed"]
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


def unconfirmed_item(claim_id: str, refs: list[str], reason_code: str) -> dict:
    return {
        "claim_id": claim_id, "claim_text": None, "evidence_refs": refs,
        "verdict": "contradicted" if reason_code == "contradicted" else "insufficient",
        "reason_code": reason_code, "reason": UNCONFIRMED_REASONS[reason_code],
    }


def sanitize_legacy_review(review: dict) -> None:
    """기존 잡을 조회할 때 FinalReview 1.0의 주장 공개 필드를 정리한다."""
    for claim in review["verified_claims"]:
        claim["reason"] = None
    items = []
    for claim in review["unconfirmed_items"]:
        refs = claim["evidence_refs"]
        if claim["verdict"] == "contradicted":
            reason_code = "contradicted"
        elif not refs:
            reason_code = "no_evidence_ref"
        elif claim["reason"] == UNCONFIRMED_REASONS["verification_failed"]:
            reason_code = "verification_failed"
        else:
            reason_code = "insufficient"
        items.append(unconfirmed_item(claim["claim_id"], refs, reason_code))
    review["unconfirmed_items"] = items


class CitationRegistry:
    def __init__(self, ev_by_id: dict[str, dict], docs: dict):
        self._evidence = ev_by_id
        self._docs = docs
        self._by_key: dict[tuple[str, int, str], Citation] = {}

    def numbers(self, refs: list[str]) -> list[int]:
        numbers: dict[int, None] = {}
        for ref in refs:
            ev = self._evidence.get(ref)
            if ev is None:
                continue
            document_id, page, chunk_id = ev["document_id"], ev["pages"][0], ev["chunk_id"]
            key = (document_id, page, chunk_id)
            citation = self._by_key.get(key)
            if citation is None:
                citation = Citation(
                    n=len(self._by_key) + 1, document_id=document_id, document_version=ev["document_version"],
                    title=self._docs[document_id]["title"], chunk_id=chunk_id, page=page,
                    quote=ev["chunk_text"][:EXCERPT_CHARS],
                    highlight_block_ids=list(dict.fromkeys(ref["block_id"] for ref in ev["source_refs"])),
                )
                self._by_key[key] = citation
            numbers[citation.n] = None
        return list(numbers)

    def citations(self) -> list[Citation]:
        return list(self._by_key.values())


def compose_paragraph(parts: list[tuple[str, list[str]]], ev_by_id: dict[str, dict], docs: dict) -> AnswerView:
    registry = CitationRegistry(ev_by_id, docs)
    segments = [AnswerSegment(text=text, cite=registry.numbers(refs)) for text, refs in parts]
    return AnswerView(blocks=[ParagraphBlock(segments=segments)], citations=registry.citations(), notices=[])


def compose_t01(verified: list[dict], ev_by_id: dict[str, dict], docs: dict, excluded_count: int) -> AnswerView:
    parts = [(claim["claim_text"], claim["evidence_refs"]) for claim in verified]
    answer = compose_paragraph(parts or [(NO_VERIFIED_ANSWER, [])], ev_by_id, docs)
    if excluded_count:
        answer.notices.append(AnswerNotice(code="claims_excluded", text=CLAIMS_EXCLUDED_NOTICE))
    return answer


def compose_text(text: str) -> AnswerView:
    return compose_paragraph([(text, [])], {}, {})


def compose_search(sources: list[dict], docs: dict) -> AnswerView:
    if not sources:
        return compose_text("선택한 문서에서 관련 원문을 찾지 못했습니다.")
    ev_by_id = {ev["chunk_id"]: ev for ev in sources}
    return compose_paragraph([(f"관련 원문 {len(sources)}건을 찾았습니다.", list(ev_by_id))], ev_by_id, docs)


def compose_checklist(summary: str, items: list[dict], ev_by_id: dict[str, dict], docs: dict) -> AnswerView:
    registry = CitationRegistry(ev_by_id, docs)
    entries = [ChecklistItem(label=item["label"], verdict=item["verdict"], detail=item["detail"],
                             cite=registry.numbers(item["evidence_refs"])) for item in items]
    return AnswerView(blocks=[ChecklistBlock(summary=summary, items=entries)],
                      citations=registry.citations(), notices=[])


def compose_comparison(sentence_parts: list[tuple[str, list[str]]], formula: ComparisonFormula | None,
                       ev_by_id: dict[str, dict], docs: dict) -> AnswerView:
    registry = CitationRegistry(ev_by_id, docs)
    sentence = [AnswerSegment(text=text, cite=registry.numbers(refs)) for text, refs in sentence_parts]
    return AnswerView(blocks=[ComparisonBlock(sentence=sentence, formula=formula)],
                      citations=registry.citations(), notices=[])
