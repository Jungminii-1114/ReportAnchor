"""
검색 알고리즘이 아니라, 노드들이 주고받을 데이터 형식을 정의한다.

현재 BM25는 이런 결과를 반환한다.
'청크 ID' + '순위' + '점수' + '원본 청크'

N-02는 `chunk_id`를 받고자 하는데, N-01이 `id`라는 이름으로 보내면 연결되지 않는다.
때문에 필드명/자료형/필수 여부를 공통으로 정의한다.

*여기서는 검색 요청,후보,결과 형식을 정의하도록 한다.
"""

from dataclasses import dataclass, asdict, field
from typing import Generic, Literal, TypeVar, get_args

import json
from enum import Enum

NodeStatus = Literal["success", "partial", "error"]
StepStatus = Literal["success", "failed", "skipped"]

# table-figure-v1 추출기가 기존 PyMuPDF 본문 옆에 덧붙이는 블록·청크 표시.
# 본문을 대체하지 않으므로 본문 직접 읽기(T-05 등)와 쪽 확장에서는 제외한다.
TABLE_FIGURE_LAYER = "table_figure"


def is_table_figure_layer(row) -> bool:
    """table-figure-v1이 만든 파생 블록·청크인지 확인한다."""
    return isinstance(row, dict) and row.get("layer") == TABLE_FIGURE_LAYER


def is_search_only(row) -> bool:
    """검색 전용(그림 설명 등) 블록·청크인지 확인한다. 수치 근거로 쓰지 않는다."""
    return isinstance(row, dict) and row.get("search_only") is True

@dataclass
class DocumentRef:
    document_id: str
    document_version: str

    def __post_init__(self):
        """ 잘못된 값을 막는 단계 """

        if not isinstance(self.document_id, str):
            raise TypeError("document_id는 문자열이어야 합니다.")

        if not self.document_id.strip():
            raise ValueError("document_id는 비어 있거나, 공백뿐일 수 없습니다.")

        if not isinstance(self.document_version, str):
            raise TypeError("document_version은 문자열이어야 합니다.")

        if not self.document_version.strip():
            raise ValueError("document_version이 비어 있거나, 공백뿐입니다.")

@dataclass
class RetrievalRequest:
    """
    검색 문구 / 프로필 참조 등이 올바른 형식인가?
    """
    request_ref: str
    search_text: str
    document_scope: list[DocumentRef]
    retrieval_profile: str

@dataclass
class RetrievalCandidate:
    """
    RetrievalCandidate는 후보 한 개이다.
    """
    chunk_id: str                           # 검색된 청크 ID
    document_id: str                        # 해당 문서 ID
    document_version: str                   # 해당 문서 버전
    rank: int                               # 최종 순위, 1부터 시작
    score_metadata: dict[str, float | int]  # 검색 방식별 점수 및 순위

    def __post_init__(self) -> None:
        """ 빈 ID와 `rank=-1`을 막아야 함."""
        if not isinstance(self.chunk_id, str):
            raise TypeError("chunk_id는 문자열이어야 합니다.")
        if not self.chunk_id.strip():
            raise ValueError("chunk_id는 비어 있거나 공백뿐일 수 없습니다.")

        if not isinstance(self.document_id, str):
            raise TypeError("document_id는 문자열이어야 합니다.")
        if not self.document_id.strip():
            raise ValueError("document_id는 비어 있거나 공백뿐일 수 없습니다.")

        if not isinstance(self.document_version, str):
            raise TypeError("document_version은 문자열이어야 합니다.")

        if not self.document_version.strip():
            raise ValueError("document_version은 비어 있거나 공백뿐일 수 없습니다.")

        if type(self.rank) is not int:
            raise TypeError("rank는 정수여야 합니다.")

        if self.rank < 1:
            raise ValueError("rank는 1 이상이어야 합니다.")
            

@dataclass
class RetrievalCandidates:
    """
    본 데이터클래스는 후보 목록 전체이다.
    """
    request_ref: str                        # 원 요청 참조
    candidates: list[RetrievalCandidate]    # 후보 객체 목록
    index_refs: dict[str, str]              # 사용한 검색 색인의 버전 참조
    strategy_version: str                   # 검색 전략 버전


@dataclass(frozen=True)
class ContextExpansionConfig:
    """N-02 개발 기본값. 길이 단위는 토큰이 아닌 원문 Unicode 문자이다."""
    before_chars: int = 200
    after_chars: int = 200
    max_total_chars: int = 12000

    def __post_init__(self) -> None:
        for name in ("before_chars", "after_chars", "max_total_chars"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name}은 정수여야 합니다.")
            if value < (1 if name == "max_total_chars" else 0):
                raise ValueError(f"{name}의 길이 설정이 올바르지 않습니다.")


@dataclass
class SourceSpan:
    """검색 가공문이 아닌 원본 블록의 문자 구간. end_char는 미포함이다."""
    block_id: str
    pdf_page: int
    start_char: int
    end_char: int
    text: str
    source_locator: dict
    extraction_method: str = "unknown"
    verification_status: str = "unverified"

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id.strip():
            raise ValueError("원문 블록 ID가 필요합니다.")
        if type(self.pdf_page) is not int or self.pdf_page < 1:
            raise ValueError("PDF 페이지는 양의 정수여야 합니다.")
        if (type(self.start_char) is not int or type(self.end_char) is not int
                or not 0 <= self.start_char < self.end_char):
            raise ValueError("원문 문자 구간이 올바르지 않습니다.")
        if not isinstance(self.text, str) or len(self.text) != self.end_char - self.start_char:
            raise ValueError("원문 구간 길이와 텍스트 길이가 다릅니다.")
        if not isinstance(self.source_locator, dict):
            raise TypeError("원문 위치는 딕셔너리여야 합니다.")
        for value in (self.extraction_method, self.verification_status):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("추출 방법과 검증 상태는 비어 있지 않은 문자열이어야 합니다.")





@dataclass(frozen=True)
class ContextSpan:
    """context_text와 원본 블록 사이의 문자 위치 대응. 끝 위치는 미포함."""
    block_id: str
    context_start: int
    context_end: int
    source_start: int
    source_locator: dict
    block_length: int | None = None


@dataclass
class EvidenceItem:
    chunk_id: str
    document_id: str
    document_version: str
    retrieval_rank: int
    context_text: str
    source_refs: list[dict]
    context_truncated: bool
    context_spans: list[ContextSpan] = field(default_factory=list)
    expanded_source_refs: list[dict] = field(default_factory=list)
    table_context: dict | None = None
    # OCR·VLM으로 읽은 미검증 추출이 섞인 근거. 값은 인용할 수 있지만 원문 확인이 필요하다.
    review_required: bool = False
    human_review: dict | None = None
    # 검색 전용 청크(그림 설명 등). 승인과 관계없이 수치 근거로 확정하지 않는다.
    search_only: bool = False


@dataclass
class EvidenceBundle:
    request_ref: str
    evidence_items: list[EvidenceItem]
    context_profile_ref: str



@dataclass
class DraftClaim:
    claim_id: str
    claim_text: str
    evidence_refs: list[str]

@dataclass
class ReviewDraft:
    request_ref: str
    claims: list[DraftClaim]
    unanswered_items: list[str]


@dataclass
class RevisionTarget:
    claim_id: str
    claim_text: str
    reason: str
    evidence_refs: list[str]


@dataclass
class FailedItem:
    ref: str
    error_code: str
    retryable: bool

@dataclass
class StepDiagnostic:
    status: StepStatus
    error_code: str | None = None
    reason: str | None = None
    retryable: bool | None = None
    count: int | None = None
    failed_items: list[FailedItem] = field(default_factory=list)
    excluded_refs: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Literal은 타입 힌트이므로 허용값을 실행 시에도 확인한다.
        if not isinstance(self.status, str):
            raise TypeError("단계 status는 문자열이어야 합니다.")
        if self.status not in get_args(StepStatus):
            raise ValueError("단계 status는 success, failed, skipped 중 하나여야 합니다.")

        if self.count is not None:
            if type(self.count) is not int:
                raise TypeError("count는 정수 또는 None이어야 합니다.")
            if self.count < 0:
                raise ValueError("count는 0 이상이어야 합니다.")

        for name in ("error_code", "reason"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name}은 문자열 또는 None이어야 합니다.")
        if self.retryable is not None and type(self.retryable) is not bool:
            raise TypeError("retryable은 bool 또는 None이어야 합니다.")

class Verdict(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient"

class Issues(str, Enum):
    YEAR_MISMATCH = "year_mismatch"
    UNIT_MISMATCH = "unit_mismatch"
    UNSUPPORTED_CAUSALITY = "unsupported_causality"

@dataclass
class ClaimVerification:
    claim_id: str
    verdict: Verdict
    reason: str
    evidence_refs: list[str]
    source_refs: dict[str, list[dict]] = field(default_factory=dict)
    # 코드 게이트·예산 보류의 기계 판독용 사유(scope_mismatch, page_mismatch, page_ambiguous, budget_exhausted 등).
    reason_code: str | None = None

@dataclass
class VerificationReport:
    request_ref: str
    checks: list[ClaimVerification]

T = TypeVar("T")                            # 업무 데이터 타입이 들어갈 자리

@dataclass
class NodeResult(Generic[T]):
    status: NodeStatus
    data: T | None
    diagnostics: dict[str, StepDiagnostic]
    outcome: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.status, str):
            raise TypeError("노드 status는 문자열이어야 합니다.")
        if self.status not in get_args(NodeStatus):
            raise ValueError("노드 status는 success, partial, error 중 하나여야 합니다.")

        if not isinstance(self.diagnostics, dict):
            raise TypeError("diagnostics는 딕셔너리여야 합니다.")
        for name, diagnostic in self.diagnostics.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("diagnostics의 단계명은 비어 있지 않은 문자열이어야 합니다.")
            if not isinstance(diagnostic, StepDiagnostic):
                raise TypeError("diagnostics의 값은 StepDiagnostic 객체여야 합니다.")

        if self.outcome is not None and not isinstance(self.outcome, str):
            raise TypeError("outcome은 문자열 또는 None이어야 합니다.")
        # data의 업무별 타입과 상태 간 정합성은 해당 노드에서 추가 검사한다.



@dataclass
class RoutedTask:
    """N-10에서 범위·권한을 정한 T-01 입력. 질문은 원문 그대로 전달한다."""
    request_ref: str
    question: str
    document_scope: list[DocumentRef]
    retrieval_profile: str
    context_profile: str
    # 구어체·축약 질문에서 라우터가 준 원문 용어 검색어. 검색(N-01)에만 보태고 답변·검증 기준은 question이다.
    search_hint: str | None = None


@dataclass
class EvidenceSource:
    chunk_id: str
    document_id: str
    document_version: str
    source_refs: list[dict]
    context_truncated: bool
    review_required: bool = False


@dataclass
class VerifiedClaim:
    claim_id: str
    claim_text: str
    verdict: Verdict
    reason: str
    evidence_refs: list[str]
    sources: list[EvidenceSource]


@dataclass
class UnconfirmedItem:
    origin: str
    reason_code: str
    reason: str
    claim_id: str | None = None
    claim_text: str | None = None
    evidence_refs: list[str] = field(default_factory=list)


@dataclass
class WorkflowError:
    node: str
    error_code: str
    retryable: bool


@dataclass
class WorkflowResult:
    """T-01에서 메인 에이전트로 반환한다. 사용자용 답변 작성은 N-11 책임이다."""
    request_ref: str
    status: NodeStatus
    outcome: str | None
    verified_claims: list[VerifiedClaim]
    unconfirmed_items: list[UnconfirmedItem]
    evidence_incomplete: bool
    error: WorkflowError | None


# T-02: 사용자 기준의 원문/조건과 판정 실행·근거 검증을 분리한다.
class CriterionVerdict(str, Enum):
    MET = "met"
    NOT_MET = "not_met"
    UNDETERMINED = "undetermined"


@dataclass
class CriterionCondition:
    condition_id: str
    text: str
    source_quote: str


@dataclass
class Criterion:
    criterion_id: str
    input_index: int
    original_text: str
    operator: Literal["all", "any"]
    conditions: list[CriterionCondition]


@dataclass
class UnprocessedCriterion:
    input_index: int
    original_text: str
    reason_code: str
    reason: str


@dataclass
class CriteriaSet:
    request_ref: str
    criteria: list[Criterion]
    unprocessed_criteria: list[UnprocessedCriterion]


@dataclass
class EvidenceQuote:
    chunk_id: str
    text: str
    quote_id: str
    context_start: int
    context_end: int


@dataclass
class ConditionFinding:
    condition_id: str
    claim_id: str
    verdict: CriterionVerdict
    claim_text: str
    reason: str
    evidence_refs: list[str]
    quotes: list[EvidenceQuote]


@dataclass
class CriterionFinding:
    """N-06의 제안 판정이다. 최종 판정에는 N-03의 근거 검증이 필요하다."""
    request_ref: str
    criterion_id: str
    verdict: CriterionVerdict
    conditions: list[ConditionFinding]


@dataclass
class CriteriaReviewTask:
    request_ref: str
    question: str
    criteria_texts: list[str]
    document_scope: list[DocumentRef]
    retrieval_profile: str = "bm25-baseline-v1"
    context_profile: str = "fixed-context-v1"


@dataclass
class ReviewedCondition:
    condition_id: str
    claim_id: str
    verdict: CriterionVerdict
    proposed_verdict: CriterionVerdict
    reason: str
    verified_claim_text: str | None
    evidence_refs: list[str]
    quotes: list[EvidenceQuote]
    sources: list[EvidenceSource]
    verification: ClaimVerification | None


@dataclass
class ReviewedCriterion:
    criterion_id: str
    input_index: int
    original_text: str
    operator: Literal["all", "any"]
    verdict: CriterionVerdict
    conditions: list[ReviewedCondition]


@dataclass
class CriterionExecutionError:
    criterion_id: str | None
    node: str
    error_code: str
    retryable: bool


@dataclass
class CriteriaReviewResult:
    """T-02의 tool 결과. 전체 합격/불합격은 임의로 집계하지 않는다."""
    request_ref: str
    status: NodeStatus
    outcome: str | None
    findings: list[ReviewedCriterion]
    unprocessed_criteria: list[UnprocessedCriterion]
    evidence_incomplete: bool
    errors: list[CriterionExecutionError]


# T-03: 비교 정의, 원문 추출, 계산·공개 결과.
ComparisonOperation = Literal["difference", "percent_change"]
Comparability = Literal["comparable", "not_comparable", "insufficient_evidence"]
BaselineSource = Literal["explicit", "default_earlier_period"]


@dataclass(frozen=True)
class ComparisonTask:
    request_ref: str
    question: str
    document_scope: list[DocumentRef]
    reference_period: int | None = None
    retrieval_profile: str = "bm25-baseline-v1"
    context_profile: str = "comparison-context-v1"
    resolved_spec: "ComparisonSpec | None" = None
    # 이슈 #59: PDF 두 개를 비교할 때 연도마다 찾을 문서. 앱이 문서 제목의 연도로 정한다. 비어 있으면 문서 하나만 쓴다.
    period_documents: tuple[tuple[int, DocumentRef], ...] = ()


@dataclass(frozen=True)
class ComparisonPeriod:
    label: str
    value: int
    granularity: Literal["year"] = "year"


@dataclass(frozen=True)
class ComparisonTarget:
    target_id: str
    period: ComparisonPeriod
    document_id: str
    document_version: str


@dataclass(frozen=True)
class ComparisonConstraint:
    type: Literal["value_nature", "aggregation_scope", "unit"]
    value: str


@dataclass(frozen=True)
class ComparisonSpec:
    request_ref: str
    original_question: str
    metric: str
    targets: list[ComparisonTarget]
    operations: list[ComparisonOperation]
    baseline_target_id: str | None
    baseline_source: BaselineSource | None
    constraints: list[ComparisonConstraint] = field(default_factory=list)


@dataclass(frozen=True)
class ComparisonDefinition:
    request_ref: str
    spec: ComparisonSpec | None
    missing_fields: list[str] = field(default_factory=list)
    unsupported_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TargetBundle:
    target_id: str
    bundle_state: Literal["retrieved", "no_candidates", "not_retrieved"]
    evidence_bundle: EvidenceBundle | None


@dataclass(frozen=True)
class ComparisonIssue:
    dimension: str
    code: str
    target_ids: list[str]


@dataclass(frozen=True)
class ComparisonAnchor:
    chunk_id: str
    text: str
    context_start: int
    context_end: int
    block_id: str | None = None
    source_start: int | None = None
    source_end: int | None = None
    source_locator: dict | None = None


@dataclass(frozen=True)
class TargetExtraction:
    target_id: str
    extraction_status: Literal["extracted", "unresolved"]
    raw_value_text: str | None = None
    parsed_decimal_str: str | None = None
    raw_unit: str | None = None
    period_label: str | None = None
    resolved_period: int | None = None
    metric_label: str | None = None
    value_nature: str = "unconfirmed"
    aggregation_scope: str = "unconfirmed"
    period_basis: str | None = None
    footnotes_applied: list[ComparisonAnchor] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    anchors: dict[str, ComparisonAnchor] = field(default_factory=dict)
    issue_reasons: list[ComparisonIssue] = field(default_factory=list)
    # 표의 한 행(마크다운 행 또는 정확한 표 칸)에서 읽은 값인지. 같은 행 두 값의 기준 판단에 쓴다(이슈 #59).
    table_row: bool = False


@dataclass(frozen=True)
class UnitConversion:
    target_id: str
    from_unit: str
    factor_decimal_str: str
    rule_ref: str


@dataclass(frozen=True)
class ConversionPlan:
    target_unit: str
    conversions: list[UnitConversion]


@dataclass(frozen=True)
class ComparabilityReport:
    request_ref: str
    comparability: Comparability
    target_extractions: list[TargetExtraction]
    conversion_plan: ConversionPlan | None = None
    incomparability_reasons: list[ComparisonIssue] = field(default_factory=list)
    insufficiency_reasons: list[ComparisonIssue] = field(default_factory=list)
    # 비교를 막지 않는 기준 메모. 예: 같은 표 같은 행이라 표 기준으로 비교함(SAME_TABLE_ROW_BASIS).
    basis_notes: list[ComparisonIssue] = field(default_factory=list)


@dataclass(frozen=True)
class ComparisonValue:
    target_id: str
    raw_value_text: str | None
    parsed_decimal_str: str | None
    raw_unit: str | None
    converted_decimal_str: str | None
    converted_unit: str | None
    claim_id: str | None
    evidence_refs: list[str]
    anchors: dict[str, ComparisonAnchor]


@dataclass
class ComparisonClaim(DraftClaim):
    target_id: str


@dataclass(frozen=True)
class ComparisonCalculation:
    operation: ComparisonOperation
    status: Literal["computed", "not_applicable"]
    formula_ref: str
    operand_target_ids: list[str]
    unit: str
    exact_decimal_str: str | None = None
    exact_ratio: str | None = None
    approx_decimal_str: str | None = None
    display_value: str | None = None
    display_scale: int | None = None
    rounding_mode: str | None = None
    reason: str | None = None
    sign_transition: str | None = None


@dataclass(frozen=True)
class ComparisonFinding:
    request_ref: str
    comparison_mode: Literal["calculated", "side_by_side", "values_only_hold"]
    metric: str
    baseline_target_id: str | None
    baseline_source: BaselineSource | None
    formula_display: str | None
    target_values: list[ComparisonValue]
    unit_conversions: list[UnitConversion]
    converted_unit: str | None
    calculations: list[ComparisonCalculation]
    claims_for_verification: list[ComparisonClaim]


@dataclass(frozen=True)
class ReportedComparisonChange:
    operation: ComparisonOperation
    reported_text: str
    calculation_at_reported_precision: str
    matches: bool
    source_ref: dict
    # 원문 수치와 계산값이 인쇄된 마지막 자리에서 딱 1만큼만 다르면 반올림·절사 차이로 본다(이슈 #59).
    rounding_only: bool = False


@dataclass(frozen=True)
class ComparisonResult:
    request_ref: str
    status: NodeStatus
    outcome: str | None
    spec: ComparisonSpec | None = None
    missing_fields: list[str] = field(default_factory=list)
    unsupported_reasons: list[str] = field(default_factory=list)
    verified_values: list[ComparisonValue] = field(default_factory=list)
    calculations: list[ComparisonCalculation] = field(default_factory=list)
    formula_display: str | None = None
    issues: list[ComparisonIssue] = field(default_factory=list)
    errors: list[WorkflowError] = field(default_factory=list)
    reported_changes: list[ReportedComparisonChange] = field(default_factory=list)


if __name__ == "__main__":
    document = DocumentRef(
        document_id="example_doc",
        document_version="example_version",
    )
    
    candidate = RetrievalCandidate(
        chunk_id="example_chunk",
        document_id=document.document_id,
        document_version=document.document_version,
        rank=1,
        score_metadata={
            "bm25_rank": 1,
            "bm25_score": 8.35,
        },
    )

    retrieval_data = RetrievalCandidates(
        request_ref="example_request",
        candidates=[candidate],
        index_refs={"bm25": "example_index"},
        strategy_version="example_strategy",
    )

    result = NodeResult[RetrievalCandidates](
        status="success",
        data=retrieval_data,
        diagnostics={
            "bm25_search": StepDiagnostic(
                status="success",
                count=1,
            ),
        },
        outcome=None,
    )
    print(
        json.dumps(
            asdict(result),
            ensure_ascii=False,
            indent=2,
        )
    )
    RetrievalCandidate(
        chunk_id="example_chunk",
        document_id="example_doc",
        document_version="example_version",
        rank=1,
        score_metadata={},
    )

    claim_result = ClaimVerification(
        claim_id = "claim_0001",
        verdict=Verdict.CONTRADICTED,
        reason="주장은 2025년 금액이라고 설명하지만, 인용한 금액은 2024년에 해당한다.",
        evidence_refs=["example_chunk"],
    )

    report = VerificationReport(
        request_ref = "example_request",
        checks=[claim_result],
    )
    print(
        json.dumps(
            asdict(report),
            ensure_ascii=False,
            indent=2
        )
    )