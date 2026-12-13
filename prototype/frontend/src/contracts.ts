export type Provider = 'local' | 'cloud';
export type QueryMode = 'qa' | 'search';
export type EvidenceLimit = 3 | 5 | 10;
export const maxDocumentScope = 20;  // 서버(QueryRequest.document_ids)와 같은 한도

export interface ModelConfig {
  provider: Provider;
  model: string | null;
  base_url?: string | null;
  enabled?: boolean;
  api_key_configured?: boolean;
}

export interface ModelRequest { provider: Provider; model: string; base_url?: string }
export interface ModelConnections {
  cloud_allowed: boolean;
  credential_source: 'system' | 'environment' | null;
  saved_key?: boolean; // 설정창에 저장한 키가 있는지. 환경 변수 키가 있으면 쓰이지 않는다
  profiles: Partial<Record<Provider, ModelConfig>>;
}

export interface ModelChoices { models: string[]; recommended: string | null }

export interface DocumentItem {
  document_id: string;
  title: string;
  active: boolean;
  page_count: number;
  document_version?: string;
  chunk_count?: number;
  created_at?: string;
  extractor?: string;
  ocr_pages?: number[];
  ocr_unavailable_pages?: number[];
  extraction_notice?: string | null;
  /** 업로드 때의 파일 이름. 제목을 바꿔도 유지되어 "H5 문서" 같은 지칭에 쓰인다. */
  original_filename?: string | null;
  aliases?: string[];
}

export interface DocumentDetail extends DocumentItem {
  filename?: string;
  block_count?: number;
  pdf_available?: boolean;
  text?: string;
  pages?: Array<{ page: number; text: string }>;
}

export interface PageLayout { width: number; height: number }

export interface PageTextLine {
  text: string;
  /** 지면의 너비와 높이에 대한 비율 */
  x: number;
  y: number;
  w: number;
  h: number;
  angle: number;
}

export interface PageTextLayer extends PageLayout {
  document_id: string;
  page: number;
  lines: PageTextLine[];
}

export interface DocumentsResponse {
  documents: DocumentItem[];
  model: ModelConfig;
}

export interface SourceSpan {
  block_id: string;
  page?: number;
  pdf_page?: number;
  start_offset?: number;
  end_offset?: number;
  text?: string;
  bbox?: number[];
}

export interface TableContext {
  table_title?: string;
  row_headers?: string[];
  column_headers?: string[];
  unit?: string;
}

export interface SourceReference {
  document_id: string;
  document_version?: string;
  chunk_id: string;
  block_only?: boolean;
  document_title?: string;
  highlight_block_ids?: string[];
  pages?: number[];
  expanded_pages?: number[];
  page?: number;
  pdf_page?: number;
  quote?: string;
  excerpt?: string;
  source_refs?: SourceSpan[];
  expanded_source_refs?: SourceSpan[];
  table_context?: TableContext | null;
}

export interface ChunkDetail {
  chunk_id: string;
  document_id?: string;
  document_version?: string;
  pages?: number[];
  text?: string;
  raw_content?: string;
  context_text?: string;
  quote?: string;
  source_refs?: SourceSpan[];
  expanded_source_refs?: SourceSpan[];
  table_context?: TableContext | null;
}

export interface VerifiedClaim {
  claim_id: string;
  claim_text: string;
  verdict?: 'supported';
  reason?: null;
  evidence_refs?: string[];
}

export interface UnconfirmedItem {
  claim_id?: string;
  claim_text: null;
  status?: 'contradicted' | 'insufficient';
  verdict?: UnconfirmedItem['status'];
  reason_code?: string;
  reason?: string | null;
  evidence_refs?: string[];
}

export interface AnswerSegment { text: string; cite: number[] }
export interface ParagraphBlock { type: 'paragraph'; segments: AnswerSegment[] }
export type ChecklistVerdict = 'met' | 'not_met' | 'undetermined';
export interface ChecklistItem { label: string; verdict: ChecklistVerdict; detail: string | null; cite: number[] }
export interface ChecklistBlock { type: 'checklist'; summary: string; items: ChecklistItem[] }
export interface ComparisonFormula { display: string; detail: string | null; baseline_note: string | null }
export interface ComparisonBlock { type: 'comparison'; sentence: AnswerSegment[]; formula: ComparisonFormula | null }
export type ClaimVerdict = 'supported' | 'contradicted' | 'insufficient' | 'error';
export type ClaimAtomNote = 'same_document_consistency' | 'single_occurrence_uncorroborated';
export interface ClaimAtomItem { text: string; verdict: ClaimVerdict; detail: string; cite: number[]; note?: ClaimAtomNote | null }
export interface ClaimVerdictItem {
  statement: string;
  verdict: ClaimVerdict;
  detail: string;
  cite: number[];
  /** 원자 주장별 판정. 둘 이상일 때만 채운다. */
  atoms?: ClaimAtomItem[];
  /** 예: "4개 중 3개 확인" */
  confirmed_label?: string | null;
  note?: ClaimAtomNote | null;
}
export interface ClaimVerdictBlock {
  type: 'claim_verdicts';
  items: ClaimVerdictItem[];
}
export type SummaryForm = 'sentences' | 'bullets' | 'table' | 'outline';
export interface SummaryPageRow { page: number; status: string; segments: AnswerSegment[] }
export interface DocumentSummaryBlock {
  type: 'document_summary';
  title: string;
  page_count: number | null;
  examined_count: number;
  unavailable_pages: number[];
  pending_pages: number[];
  sections: Array<{ heading: string; passages: AnswerSegment[] }>;
  /** generated: 검증된 생성 문장, extractive: 원문 발췌만, mixed: 둘 다 */
  mode?: 'generated' | 'extractive' | 'mixed';
  form?: SummaryForm;
  view?: 'overview' | 'by_page';
  /** 검증(N-03)을 통과한 요약 문장. 비어 있으면 sections(원문 발췌)를 본문으로 쓴다. */
  sentences?: AnswerSegment[];
  /** 생성 문장이 있을 때 접어 두는 원문 발췌 */
  excerpts?: Array<{ heading: string; passages: AnswerSegment[] }>;
  /** by_page 보기의 쪽당 1행 */
  pages?: SummaryPageRow[];
  notice?: string | null;
}
export type AnswerBlock = ParagraphBlock | ChecklistBlock | ComparisonBlock | ClaimVerdictBlock | DocumentSummaryBlock;

export interface Citation {
  n: number;
  document_id: string;
  document_version: string;
  title: string;
  chunk_id: string;
  block_only?: boolean;
  page: number;
  quote: string;
  highlight_block_ids: string[];
  /** 표·그림·스캔 근거: 답변 아래에 원본 영역 이미지를 함께 보여 준다(이슈 #57). */
  region_image?: boolean;
  /** OCR·VLM으로 읽은 근거: 작은 '이미지 판독' 배지로 구분한다(이슈 #56). */
  image_reading?: boolean;
}

export interface EvidenceCandidate {
  document_id: string;
  document_version: string;
  title: string;
  chunk_id: string;
  pages: number[];
  rank: number;
  score: number | null;
  group?: string | null;
}

export interface EvidenceAudit {
  search_status: 'success' | 'partial' | 'error' | null;
  candidates: EvidenceCandidate[];
  citations: Citation[];
}

export interface AnswerNotice { code: string; text: string }
export interface AnswerChoice { label: string; choice: string; baseline_year: number | null }
export interface AnswerView { blocks: AnswerBlock[]; citations: Citation[]; notices: AnswerNotice[]; choices?: AnswerChoice[] }

/** T-03 비교 이력 레코드. 서버가 만든 값을 그대로 보관했다가 다음 질문의 `comparison_context`로 돌려보낸다. */
export type ComparisonMemory = Record<string, unknown> & {
  turn: number; request_ref: string; document_key: string; version: string;
};

export const threadLabels = {
  complete: '답변 완료',
  partial: '일부 확인',
  insufficient: '근거 부족',
  clarification: '확인 필요',
  unsupported: '미지원',
  error: '오류',
} as const;

export type ThreadStatus = keyof typeof threadLabels;

export interface FinalReview {
  schema_version: string;
  request_ref: string;
  mode: QueryMode;
  route?: 'T-01' | 'T-02' | 'T-03' | 'T-04' | 'T-05' | 'decision_support' | 'evidence_audit' | 'general_chat' | 'needs_clarification' | 'unsupported_request' | null;
  thread_status: ThreadStatus;
  status_label: string;
  summary_text: string | null;
  answer_text?: string | null;
  evidence_incomplete: boolean;
  evidence_notice?: string | null;
  /** 질문에 적힌 문서로 범위를 좁혔을 때의 한 줄 안내 */
  scope_notice?: string | null;
  elapsed_ms: number;
  verified_claims: VerifiedClaim[];
  unconfirmed_items: UnconfirmedItem[];
  sources: SourceReference[];
  error_message?: string | null;
  answer?: AnswerView | null;
  comparison_memory?: ComparisonMemory | null;
  evidence_audit?: EvidenceAudit | null;
  audit_of?: string | null;
  model?: { provider: Provider; model: string } | null;
}

export interface QueryRequest {
  question: string;
  document_ids: string[];
  mode: QueryMode;
  top_k: EvidenceLimit;
  request_ref: string;
  session_id?: string;
  previous_job_id?: string;
  previous_turn_job_id?: string;
  conversation_history?: Array<{ question: string; answer: string; route?: string }>;
  comparison_context?: { turn: number; records: ComparisonMemory[]; choice?: string; baseline_year?: number | null };
}

export interface JobAccepted { job_id: string }

export interface QueryAccepted extends JobAccepted {
  session_id?: string;
  turn_id?: string;
}

export interface Session {
  session_id: string;
  title: string | null;
  active_document_ids: string[];
  context_limit_tokens: number;
  buffer_ratio: number;
  status: 'active' | 'archived';
  metadata: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface CreateSessionRequest { title?: string; document_ids?: string[] }
export interface UpdateSessionRequest { title?: string; status?: Session['status'] }

export interface SessionTurn {
  turn_id: string;
  session_id: string;
  seq: number;
  request_ref: string | null;
  job_id: string | null;
  question: string;
  answer_text: string | null;
  route: string | null;
  mode: QueryMode;
  document_scope: Array<{
    document_id: string; document_version?: string | null; version?: string | null; title?: string | null;
  }> | null;
  final_review: FinalReview | null;
  comparison_memory: ComparisonMemory | null;
  evidence_report: EvidenceAudit | null;
  token_estimate: number;
  status: string;
  error_message: string | null;
  notice: string | null;
  created_at: string;
  finished_at: string | null;
}

export interface SessionBudget {
  active_tokens: number;
  threshold_tokens: number;
  context_limit_tokens: number;
  buffer_ratio: number;
  needs_compaction: boolean;
}

export type HandoffKey = 'active_documents' | 'resolved_entities' | 'completed_topics' |
  'open_questions' | 'user_constraints' | 'comparison_anchors';

export interface SessionCompaction {
  compaction_id: string;
  session_id: string;
  through_seq: number;
  trigger_reason: 'auto_threshold' | 'auto_window' | 'manual';
  context_limit_tokens: number;
  buffer_ratio: number;
  threshold_tokens: number;
  tokens_before: number;
  tokens_after: number;
  summary_text: string;
  handoff_items: Record<HandoffKey, unknown[]>;
  model_used: string | null;
  created_at: string;
}

export interface WorkflowCheckpoint {
  checkpoint_id: string;
  job_id: string;
  session_id: string | null;
  request_ref: string | null;
  workflow_name: string;
  step_name: string;
  step_index: number;
  status: string;
  state: Record<string, unknown>;
  created_at: string;
}

export interface SessionDetails {
  session: Session;
  turns: SessionTurn[];
  compaction: SessionCompaction | null;
  compaction_count: number;
  budget: SessionBudget;
  checkpoint_count: number;
  checkpoints?: WorkflowCheckpoint[];
}

export interface CompactSessionResult { compaction: SessionCompaction; budget: SessionBudget }

export interface Job<T> {
  job_id: string;
  kind: 'upload' | 'query';
  status: 'queued' | 'running' | 'completed' | 'error' | 'failed' | 'cancelled' | 'interrupted';
  stage?: string;
  progress?: number | null;
  answer_text?: string | null;
  result?: T | null;
  error?: string | null;
}
