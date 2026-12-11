"""T-03 · 정의 → 대상별 N-01/N-02 → 비교 가능성 → 계산 → 원문 근거 공개 게이트."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
import re
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from rag.contracts import (
    ClaimVerification, ComparabilityReport, ComparisonDefinition, ComparisonFinding, ComparisonIssue,
    ComparisonResult, ComparisonTask, ContextExpansionConfig, DocumentRef, EvidenceBundle, EvidenceItem,
    NodeResult, RetrievalCandidates, RetrievalRequest, ReviewDraft, StepDiagnostic, TargetBundle, Verdict,
    VerificationReport, WorkflowError,
)
from rag.llm.ollama_client import OllamaClient
from rag.nodes.build_comparison import BuildComparisonNode, audit_reported_changes, claim_for_extraction
from rag.nodes.check_comparability import CheckComparabilityNode, _collect_candidates
from rag.nodes.define_comparison import DefineComparisonNode, validate_spec
from rag.nodes.get_source_context import build_chunk_lookup, get_source_context, load_block_lookup
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.nodes.verify_grounding import VerifyGroundingNode, evidence_withhold_reason
from rag.retrieval.bm25 import BM25Retriever, answer_chunks, load_chunks
from rag.workflows.document_qa import _checked, _error_from


class ComparisonState(TypedDict, total=False):
    task: ComparisonTask
    n07: NodeResult[ComparisonDefinition]
    index: int
    n01: NodeResult[RetrievalCandidates]
    searches: list[NodeResult[RetrievalCandidates]]
    n02: NodeResult[EvidenceBundle] | None
    target_bundles: list[TargetBundle]
    n08: NodeResult[ComparabilityReport]
    n09: NodeResult[ComparisonFinding]
    n03: NodeResult[VerificationReport]
    errors: list[WorkflowError]
    result: ComparisonResult


def search_text(year: int, metric: str) -> str:
    """Korean reports often write the year as ’24년, so search both forms of the same year."""
    return f"{year}년 ’{year % 100:02d}년 {metric}"


def _failed(state, node, code):
    return {"errors": [*state["errors"], WorkflowError(node, code, False)]}


class ComparativeAnalysisWorkflow:
    def __init__(self, retriever, chunk_lookup, block_lookup, client, *, top_k=5,
                 definition_node=None, comparability_node=None, builder=None, verifier=None,
                 context_config=None, prefer_source_evidence: bool = False, human_approvals=None):
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k는 1~20 정수여야 합니다.")
        self.retriever, self.chunk_lookup, self.block_lookup = retriever, chunk_lookup, block_lookup
        self.top_k = top_k
        self.human_approvals = human_approvals or {}
        self.context_config = context_config if context_config is not None else ContextExpansionConfig(1500, 400, 12000)
        self.definition_node = definition_node if definition_node is not None else DefineComparisonNode(client)
        self.comparability_node = (comparability_node if comparability_node is not None else
                                   CheckComparabilityNode(client, prefer_anchored_values=prefer_source_evidence))
        self.prefer_source_evidence = prefer_source_evidence and verifier is None
        self.builder = builder if builder is not None else BuildComparisonNode()
        self.verifier = verifier if verifier is not None else VerifyGroundingNode(client)
        graph = StateGraph(ComparisonState)
        for key, fn in (
            ("N-07", self._define), ("N-01", self._retrieve), ("N-02", self._context),
            ("collect_target", self._collect), ("N-08", self._check), ("N-09", self._build),
            ("N-03", self._verify), ("assemble", self._assemble),
        ):
            graph.add_node(key, fn)
        graph.add_edge(START, "N-07")
        graph.add_conditional_edges("N-07", lambda s: "N-01" if not s["errors"] and
                                    s["n07"].outcome is None else "assemble", ["N-01", "assemble"])
        graph.add_conditional_edges("N-01", lambda s: "N-02" if s["n01"].status != "error" and
                                    s["n01"].data.candidates else "collect_target", ["N-02", "collect_target"])
        graph.add_edge("N-02", "collect_target")
        graph.add_conditional_edges("collect_target", lambda s: "N-01" if s["index"] < 2 else "N-08",
                                    ["N-01", "N-08"])
        graph.add_conditional_edges("N-08", lambda s: "N-09" if s["n08"].status == "success" else "assemble",
                                    ["N-09", "assemble"])
        graph.add_conditional_edges("N-09", lambda s: "N-03" if s["n09"].status == "success" and
                                    s["n09"].data.claims_for_verification else "assemble", ["N-03", "assemble"])
        graph.add_edge("N-03", "assemble")
        graph.add_edge("assemble", END)
        self.graph = graph.compile(name="T-03 Comparative Analysis")

    def run(self, task: ComparisonTask) -> ComparisonResult:
        return self.graph.invoke({"task": deepcopy(task), "index": 0, "target_bundles": [], "errors": []})["result"]

    def _define(self, state):
        task = state["task"]
        if not isinstance(task, ComparisonTask):
            return _failed(state, "N-07", "INVALID_COMPARISON_TASK")
        result = _checked(self.definition_node.run(task), ComparisonDefinition, task.request_ref)
        if result.status == "error":
            return {"n07": result, "errors": [_error_from("N-07", result)]}
        if result.status != "success":
            return _failed(state, "N-07", "NODE_CONTRACT_VIOLATION")
        if result.outcome is None:
            try:
                validate_spec(result.data.spec, task.request_ref)
                allowed = {(doc.document_id, doc.document_version) for doc in task.document_scope}
                if any((t.document_id, t.document_version) not in allowed for t in result.data.spec.targets):
                    raise ValueError("문서 선택이 허용 범위를 벗어났습니다.")
            except (TypeError, ValueError, AttributeError):
                return _failed(state, "N-07", "NODE_CONTRACT_VIOLATION")
        elif (result.data.spec is not None or
              result.outcome not in ("needs_clarification", "unsupported_comparison") or
              (result.outcome == "needs_clarification" and not result.data.missing_fields) or
              (result.outcome == "unsupported_comparison" and not result.data.unsupported_reasons)):
            return _failed(state, "N-07", "NODE_CONTRACT_VIOLATION")
        return {"n07": result}

    @staticmethod
    def _target(state):
        spec = state["n07"].data.spec
        return spec.targets[state["index"]]

    def _retrieve(self, state):
        task, target = state["task"], self._target(state)
        scope = [DocumentRef(target.document_id, target.document_version)]
        query = search_text(target.period.value, state["n07"].data.spec.metric)
        # Questions asking for printed changes need both operands and the separate annotation.
        top_k = max(self.top_k, 3) if re.search(r"원문에.*(?:표시|기재|적혀)", task.question) else self.top_k
        result = _checked(retrieve_evidence(RetrievalRequest(task.request_ref, query, scope,
            task.retrieval_profile), self.retriever, top_k=top_k), RetrievalCandidates, task.request_ref)
        return {"n01": result, "n02": None, "searches": [*state.get("searches", []), result]}

    def _context(self, state):
        task, target = state["task"], self._target(state)
        result = _checked(get_source_context(state["n01"].data, self.chunk_lookup, self.block_lookup,
            document_scope=[DocumentRef(target.document_id, target.document_version)],
            config=self.context_config, context_profile_ref=task.context_profile,
            human_approvals=self.human_approvals),
            EvidenceBundle, task.request_ref)
        return {"n02": result}

    def _collect(self, state):
        target_id = self._target(state).target_id
        retrieval, context = state["n01"], state.get("n02")
        errors = list(state["errors"])
        if retrieval.status != "success":
            errors.append(_error_from("N-01", retrieval))
        if context is not None and context.status != "success":
            errors.append(_error_from("N-02", context))
        if context is not None and context.status != "error":
            bundle = TargetBundle(target_id, "retrieved", context.data)
        elif retrieval.status == "success" and not retrieval.data.candidates:
            bundle = TargetBundle(target_id, "no_candidates", None)
        else:
            bundle = TargetBundle(target_id, "not_retrieved", None)
        return {"target_bundles": [*state["target_bundles"], bundle],
                "index": state["index"] + 1, "errors": errors}

    def _check(self, state):
        ref = state["task"].request_ref
        result = _checked(self.comparability_node.run(ref, state["n07"].data.spec, state["target_bundles"]),
                          ComparabilityReport, ref)
        update = {"n08": result}
        if result.status != "success":
            update["errors"] = [*state["errors"], _error_from("N-08", result)]
        return update

    def _build(self, state):
        ref = state["task"].request_ref
        result = _checked(self.builder.run(ref, state["n07"].data.spec, state["n08"]), ComparisonFinding, ref)
        update = {"n09": result}
        if result.status != "success":
            update["errors"] = [*state["errors"], _error_from("N-09", result)]
        return update

    def _verify(self, state):
        task = state["task"]
        claims = state["n09"].data.claims_for_verification
        target_items: dict[str, dict[str, EvidenceItem]] = {
            b.target_id: {item.chunk_id: item for item in b.evidence_bundle.evidence_items}
            for b in state["target_bundles"] if b.evidence_bundle is not None
        }
        items = {}
        for claim in claims:
            source_items = target_items.get(claim.target_id, {})
            for ref in claim.evidence_refs:
                source = source_items.get(ref)
                if source is None or (ref in items and replace(source, retrieval_rank=items[ref].retrieval_rank) != items[ref]):
                    return _failed(state, "N-03", "VERIFICATION_SOURCE_CONFLICT")
                items[ref] = source
        if self.prefer_source_evidence:
            result = self._verify_source_values(state, target_items)
        else:
            result = _checked(self.verifier.run(task.request_ref, ReviewDraft(task.request_ref, claims, []),
                EvidenceBundle(task.request_ref, list(items.values()), task.context_profile)),
                VerificationReport, task.request_ref)
        update = {"n03": result}
        if result.status != "success":
            update["errors"] = [*state["errors"], _error_from("N-03", result)]
        return update

    def _anchor_matches_raw_source(self, anchor, item):
        if anchor.chunk_id != item.chunk_id or not 0 <= anchor.context_start < anchor.context_end <= len(item.context_text):
            return False
        if item.context_text[anchor.context_start:anchor.context_end] != anchor.text:
            return False
        block = self.block_lookup.get(anchor.block_id)
        if (block is None or block.get("doc_id") != item.document_id
                or block.get("version_sha256") != item.document_version or anchor.source_locator is None
                or block.get("pdf_page") != anchor.source_locator.get("pdf_page")
                or type(anchor.source_start) is not int or type(anchor.source_end) is not int):
            return False
        raw = block.get("text", "")
        return (0 <= anchor.source_start < anchor.source_end <= len(raw)
                and raw[anchor.source_start:anchor.source_end] == anchor.text)

    def _verify_source_values(self, state, target_items):
        spec, finding = state["n07"].data.spec, state["n09"].data
        targets = {t.target_id: t for t in spec.targets}
        values = {v.target_id: v for v in finding.target_values}
        checks = []
        for claim in finding.claims_for_verification:
            target = targets[claim.target_id]
            value = values[claim.target_id]
            items = target_items[claim.target_id]
            evidence = [items[ref] for ref in claim.evidence_refs]
            if reason := evidence_withhold_reason(evidence):
                checks.append(ClaimVerification(claim.claim_id, Verdict.INSUFFICIENT,
                    reason, list(claim.evidence_refs)))
                continue
            supported = False
            for candidate in _collect_candidates(target, spec, evidence):
                raw = candidate.extraction
                if (claim_for_extraction(raw) == claim and raw.anchors == value.anchors
                        and (raw.parsed_decimal_str, raw.raw_unit) == (value.parsed_decimal_str, value.raw_unit)
                        and all(self._anchor_matches_raw_source(a, items[a.chunk_id])
                                for a in [*raw.anchors.values(), *raw.footnotes_applied] if a.chunk_id in items)
                        and all(a.chunk_id in items for a in [*raw.anchors.values(), *raw.footnotes_applied])):
                    supported = True
                    break
            checks.append(ClaimVerification(claim.claim_id, Verdict.SUPPORTED if supported else Verdict.INSUFFICIENT,
                "대상·연도·값과 인용 위치를 원본 블록에서 다시 확인했습니다." if supported
                else "대상·연도·값과 인용 위치를 원본 블록에서 다시 확인하지 못했습니다.", list(claim.evidence_refs)))
        return NodeResult("success", VerificationReport(spec.request_ref, checks),
                          {"verify_source_values": StepDiagnostic("success", count=len(checks))}, None)

    def _assemble(self, state):
        ref = getattr(state["task"], "request_ref", "")
        errors = state["errors"]
        defined = state.get("n07")
        if defined is None or defined.status != "success":
            return {"result": ComparisonResult(ref, "error", None, errors=errors)}
        if defined.outcome is not None:
            return {"result": ComparisonResult(ref, "success", defined.outcome,
                missing_fields=defined.data.missing_fields, unsupported_reasons=defined.data.unsupported_reasons)}
        spec = defined.data.spec
        built = state.get("n09")
        if built is None or built.status != "success":
            return {"result": ComparisonResult(ref, "error", None, spec=spec, errors=errors)}

        report, finding = state["n08"].data, built.data
        issues = [*report.incomparability_reasons, *report.insufficiency_reasons, *report.basis_notes]
        verification = state.get("n03")
        claims = {claim.claim_id: claim for claim in finding.claims_for_verification}
        checks = {}
        if verification is not None and verification.status != "error":
            findings = verification.data.checks
            if not isinstance(findings, list) or any(not isinstance(check, ClaimVerification)
                    or check.claim_id not in claims or not isinstance(check.verdict, Verdict)
                    or check.evidence_refs != claims[check.claim_id].evidence_refs for check in findings
            ) or len({check.claim_id for check in findings}) != len(findings):
                errors = [*errors, WorkflowError("N-03", "VERIFICATION_CONTRACT_VIOLATION", False)]
            else:
                checks = {check.claim_id: check for check in findings}
                if verification.status == "success" and checks.keys() != claims.keys():
                    checks = {}
                    errors = [*errors, WorkflowError("N-03", "VERIFICATION_CHECKS_MISSING", False)]

        values = []
        for value in finding.target_values:
            check = checks.get(value.claim_id)
            if check and check.verdict == Verdict.SUPPORTED:
                values.append(value)
            elif value.claim_id in claims:
                code = "VALUE_CONTRADICTED" if check and check.verdict == Verdict.CONTRADICTED else "VALUE_NOT_VERIFIED"
                issues.append(ComparisonIssue("value", code, [value.target_id]))
        publish = (report.comparability == "comparable" and
                   {v.target_id for v in values} == {target.target_id for target in spec.targets})
        outcome = report.comparability
        if report.comparability == "comparable":
            outcome = (built.outcome or "comparison_confirmed") if publish else "comparison_withheld"
        reported_changes = audit_reported_changes(spec, finding, self.block_lookup) if publish else []
        # 마지막 자리 1 차이(반올림)는 원문 금액 기준 계산을 그대로 보여 주고 안내만 붙인다.
        if any(not change.matches and not change.rounding_only for change in reported_changes):
            publish, outcome = False, "comparison_withheld"
            issues.append(ComparisonIssue("reported_change", "REPORTED_CHANGE_MISMATCH",
                                          [target.target_id for target in spec.targets]))
        if not publish:
            values = [replace(v, converted_decimal_str=None, converted_unit=None) for v in values]
        return {"result": ComparisonResult(ref, "partial" if errors else "success", outcome, spec=spec,
            verified_values=values, calculations=finding.calculations if publish else [],
            formula_display=finding.formula_display if publish else None, issues=issues, errors=errors,
            reported_changes=reported_changes)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="T-03 문서 내 정량 비교")
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument("--request-ref", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--scope", nargs=2, action="append", required=True, metavar=("DOCUMENT_ID", "VERSION"))
    parser.add_argument("--reference-period", type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        chunks, blocks = load_chunks(args.chunks), load_block_lookup(args.blocks)
        client = OllamaClient(args.model, args.base_url, num_ctx=args.num_ctx, timeout=args.timeout, think=False)
        workflow = ComparativeAnalysisWorkflow(BM25Retriever(answer_chunks(chunks)), build_chunk_lookup(chunks), blocks,
                                                client, top_k=args.top_k, prefer_source_evidence=True)
        result = workflow.run(ComparisonTask(args.request_ref, args.query, [DocumentRef(*d) for d in args.scope],
                                             reference_period=args.reference_period))
    except (OSError, TypeError, KeyError, ValueError):
        result = ComparisonResult(args.request_ref, "error", None,
            errors=[WorkflowError("T-03", "INVALID_COMPARISON_FILES_OR_CONFIG", False)])
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if result.status == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
