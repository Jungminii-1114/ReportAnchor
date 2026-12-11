"""T-04: report evidence for an explicitly supplied statement, without drafting a replacement."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import re
from pathlib import Path
from uuid import uuid4

from rag.contracts import (
    ContextExpansionConfig, DocumentRef, DraftClaim, EvidenceItem, EvidenceSource,
    NodeResult, RetrievalCandidates, RetrievalRequest, ReviewDraft, Verdict, is_search_only,
)
from rag.llm.ollama_client import OllamaClient
from rag.nodes._claim_guards import is_request_not_statement
from rag.nodes.get_source_context import build_chunk_lookup, get_source_context, load_block_lookup
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.nodes.verify_grounding import VerifyGroundingNode
from rag.retrieval.bm25 import BM25Retriever, answer_chunks, load_chunks


@dataclass(frozen=True)
class ClaimReviewTask:
    request_ref: str
    statements: list[str]
    document_scope: list[DocumentRef]


@dataclass
class ClaimReviewFinding:
    claim_id: str
    statement: str
    verdict: Verdict | None
    reason: str
    sources: list[EvidenceSource] = field(default_factory=list)
    error_stage: str | None = None


@dataclass
class ClaimReviewResult:
    request_ref: str
    status: str
    findings: list[ClaimReviewFinding]
    searches: list[tuple[str, NodeResult[RetrievalCandidates]]] = field(default_factory=list)


_QUOTED_PASSAGE = re.compile(r'"([^"]{12,350})"|“([^”]{12,350})”')


def _verbatim_sources(reason: str, items: list[EvidenceItem], blocks: dict) -> list[EvidenceSource]:
    """Resolve quoted verdict evidence to in-scope PDF offsets, if every quote is unambiguous."""
    quotes = list(dict.fromkeys((match[1] or match[2]).replace(r"\n", "\n").strip()
                                for match in _QUOTED_PASSAGE.finditer(reason)))
    sources: dict[str, EvidenceSource] = {}
    for quote in quotes:
        words = quote.split()
        if not words or len("".join(words)) < 12:
            return []
        pattern = re.compile(r"\s+".join(map(re.escape, words)))
        locations = {}
        for item in items:
            for match in pattern.finditer(item.context_text):
                refs = []
                for span in item.context_spans:
                    start = max(match.start(), span.context_start)
                    end = min(match.end(), span.context_end)
                    if end <= start:
                        continue
                    source_start = span.source_start + start - span.context_start
                    source_end = source_start + end - start
                    block = blocks.get(span.block_id, {})
                    if block.get("text", "")[source_start:source_end] != item.context_text[start:end]:
                        refs = []
                        break
                    refs.append(dict(block_id=span.block_id, start_offset=source_start, end_offset=source_end,
                                     source_locator=span.source_locator, verified_anchor=True))
                pages = {ref["source_locator"].get("pdf_page") for ref in refs}
                if len(pages) != 1 or any(type(page) is not int or page < 1 for page in pages):
                    continue
                # All non-whitespace characters must belong to original spans, not generated separators.
                original = "".join(blocks[ref["block_id"]]["text"][ref["start_offset"]:ref["end_offset"]]
                                   for ref in refs)
                if "".join(original.split()) != "".join(words):
                    continue
                key = (item.document_id, item.document_version,
                       tuple((ref["block_id"], ref["start_offset"], ref["end_offset"]) for ref in refs))
                locations.setdefault(key, (item, refs))
        if len(locations) != 1:
            return []
        ((item, refs),) = locations.values()
        if item.chunk_id not in sources:
            sources[item.chunk_id] = EvidenceSource(item.chunk_id, item.document_id, item.document_version,
                                                   [], item.context_truncated)
        selected = sources[item.chunk_id].source_refs
        selected.extend(ref for ref in refs if ref not in selected)
    return list(sources.values())


_MONTH = r"(?:1[0-2]|[1-9])\s*월"
_SCHEDULE_CLAIM = re.compile(
    rf"(?P<event>[^\n.!?]{{2,100}}?)(?:\s+일정)?(?:은|는|이|가)\s+"
    rf"(?P<month>{_MONTH})(?:이다|입니다|에\s+계획(?:됐다|되었다))[.]?"
)


def _verify_schedule_month(statement: str, items: list[EvidenceItem], blocks: dict):
    """Verify an exact event name and numeric month from one native schedule row."""
    claim = _SCHEDULE_CLAIM.fullmatch(statement)
    if not claim:
        return None
    event = "".join(claim["event"].split())
    months = {}
    schedule_pages = {(block.get("doc_id"), block.get("version_sha256"), block.get("pdf_page"))
                      for block in blocks.values() if not is_search_only(block)
                      and "일정" in (header := block.get("text", "").split())
                      and {"과제명", "사업명", "항목", "내용"}.intersection(header)}
    for item in items:
        for span in item.context_spans:
            page = span.source_locator.get("pdf_page")
            identity = item.document_id, item.document_version, page
            if identity not in schedule_pages or span.source_start != 0:
                continue
            block = blocks.get(span.block_id)
            if (block is None or is_search_only(block) or
                    (block.get("doc_id"), block.get("version_sha256"), block.get("pdf_page")) != identity or
                    block.get("source_locator") != span.source_locator):
                continue
            text = block["text"]
            if span.block_length != len(text) or item.context_text[span.context_start:span.context_end] != text:
                continue
            lines = text.strip().splitlines()
            if len(lines) != 2 or "".join(lines[0].split()) != event:
                continue
            if re.fullmatch(_MONTH, lines[1].strip()):
                month = "".join(lines[1].split())
                ref = dict(block_id=span.block_id, start_offset=0, end_offset=len(text),
                           source_locator=span.source_locator, verified_anchor=True)
                source = EvidenceSource(item.chunk_id, item.document_id, item.document_version,
                                        [ref], item.context_truncated)
                months.setdefault(month, source)
    if not months:
        return None
    if len(months) != 1:
        return Verdict.INSUFFICIENT, "원문 일정표에서 같은 과제에 서로 다른 월이 확인됩니다.", []
    (month, source), = months.items()
    verdict = Verdict.SUPPORTED if month == "".join(claim["month"].split()) else Verdict.CONTRADICTED
    return verdict, f"원문 일정표에서 해당 과제는 {month}로 표시됩니다.", [source]


class ClaimVerificationWorkflow:
    def __init__(self, retriever, chunk_lookup, block_lookup, client, *,
                 top_k=5, context_config=None, human_approvals=None):
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("검증에 사용할 검색 결과 수는 1~10개로 지정하세요.")
        self.retriever = retriever
        self.chunks = chunk_lookup
        self.blocks = block_lookup
        self.verifier = VerifyGroundingNode(client, source_blocks=block_lookup)
        self.top_k = top_k
        self.context_config = context_config or ContextExpansionConfig()
        self.human_approvals = human_approvals or {}

    def run(self, task: ClaimReviewTask) -> ClaimReviewResult:
        if (not isinstance(task, ClaimReviewTask) or not isinstance(task.request_ref, str)
                or not task.request_ref.strip() or not isinstance(task.statements, list)
                or not 1 <= len(task.statements) <= 8
                or not isinstance(task.document_scope, list) or not task.document_scope
                or any(not isinstance(doc, DocumentRef) for doc in task.document_scope)
                or any(not isinstance(s, str) or not 0 < len(s.strip()) <= 1000 or "\n" in s.strip()
                       for s in task.statements)):
            raise ValueError("문서를 선택하고 검증할 문장을 줄마다 하나씩, 최대 8개 입력하세요.")
        searches: list[tuple[str, NodeResult[RetrievalCandidates]]] = []
        findings = [self._review(task, index, statement.strip(), searches)
                    for index, statement in enumerate(task.statements, 1)]
        errors = sum(finding.error_stage is not None for finding in findings)
        status = "error" if errors == len(findings) else "partial" if errors else "success"
        return ClaimReviewResult(task.request_ref, status, findings, searches)

    def _review(self, task, index, statement, searches):
        claim_id = f"claim_{index:04d}"
        if is_request_not_statement(statement):
            return ClaimReviewFinding(claim_id, statement, Verdict.INSUFFICIENT,
                                      "확인할 사실을 평서문으로 입력하세요.")
        request_ref = f"{task.request_ref}:{claim_id}"
        hits = retrieve_evidence(RetrievalRequest(request_ref, statement, task.document_scope,
                                 "bm25-baseline-v1"), self.retriever, top_k=self.top_k)
        searches.append((f"주장 {index}", hits))
        if hits.status == "error":
            return ClaimReviewFinding(claim_id, statement, None, "원문 근거 검색을 완료하지 못했습니다.",
                                      error_stage="N-01")
        context = get_source_context(hits.data, self.chunks, self.blocks, document_scope=task.document_scope,
                                     config=self.context_config, human_approvals=self.human_approvals)
        if context.status == "error":
            return ClaimReviewFinding(claim_id, statement, None, "원문 근거 조회를 완료하지 못했습니다.",
                                      error_stage="N-02")
        items = [item for item in context.data.evidence_items if not (item.review_required or item.search_only)]
        if not items:
            return ClaimReviewFinding(claim_id, statement, Verdict.INSUFFICIENT,
                                       "선택한 문서에서 주장과 대조할 근거를 확보하지 못했습니다.")
        if context.status == "success" and len(task.document_scope) == 1:
            if proof := _verify_schedule_month(statement, items, self.blocks):
                verdict, reason, sources = proof
                return ClaimReviewFinding(claim_id, statement, verdict, reason, sources)
        ids = [item.chunk_id for item in items]
        draft = ReviewDraft(request_ref, [DraftClaim(claim_id, statement, ids)], [])
        context.data.evidence_items = items
        result = self.verifier.run(request_ref, draft, context.data)
        if result.status == "error" or not result.data.checks:
            return ClaimReviewFinding(claim_id, statement, None, "주장과 근거를 대조하지 못했습니다.",
                                      error_stage="N-03")
        check = result.data.checks[0]
        sources = [
            EvidenceSource(item.chunk_id, item.document_id, item.document_version,
                           check.source_refs.get(item.chunk_id, item.source_refs), item.context_truncated)
            for item in items if not check.source_refs or item.chunk_id in check.source_refs
        ]
        if not check.source_refs and check.verdict in (Verdict.SUPPORTED, Verdict.CONTRADICTED):
            # Keep an existing deterministic proof authoritative. Narrow model citations only using
            # locations matched against the original PDF extraction and keep candidates in the audit.
            sources = _verbatim_sources(check.reason, items, self.blocks) or sources
        if context.status == "partial" and check.verdict != Verdict.INSUFFICIENT:
            return ClaimReviewFinding(claim_id, statement, Verdict.INSUFFICIENT,
                                      "일부 후보 원문을 확보하지 못해 판정을 보류했습니다.", sources)
        return ClaimReviewFinding(claim_id, statement, check.verdict, check.reason, sources)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument("--claim", action="append", required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    args = parser.parse_args(argv)
    chunks = load_chunks(args.chunks)
    scope = [DocumentRef(doc, version) for doc, version in dict.fromkeys(
        (row["doc_id"], row["version_sha256"]) for row in chunks)]
    workflow = ClaimVerificationWorkflow(BM25Retriever(answer_chunks(chunks)), build_chunk_lookup(chunks),
                                         load_block_lookup(args.blocks), OllamaClient(args.model, args.base_url))
    result = workflow.run(ClaimReviewTask(uuid4().hex, args.claim, scope))
    public = dict(request_ref=result.request_ref, status=result.status, findings=[asdict(item) for item in result.findings])
    print(json.dumps(public, ensure_ascii=False, indent=2))
    return int(result.status == "error")


if __name__ == "__main__":
    raise SystemExit(main())
