import { useEffect, useId, useRef, useState } from 'react';
import { Archive, ArrowUp, Download, FileText, Plus, Settings, Trash2 } from 'lucide-react';
import { AnswerBubble } from './AnswerBubble';
import { BrandMark, Dialog, IconButton, Popup } from './Controls';
import { maxDocumentScope } from './contracts';
import type {
  AnswerChoice, ComparisonMemory, DocumentItem, EvidenceLimit, FinalReview, QueryMode, QueryRequest, SourceReference,
} from './contracts';

export interface Turn {
  id: string;
  question: string;
  mode: QueryMode;
  pending?: boolean;
  stage?: string;
  review?: FinalReview;
  comparisonMemory?: ComparisonMemory;
  answerText?: string;
  error?: string;
  notice?: string;
  scopeKey?: string;
  choiceLabel?: string;
  jobId?: string;
  submittedAt: string;
  finishedAt?: string;
  request: Pick<QueryRequest, 'question' | 'document_ids' | 'mode' | 'session_id' | 'previous_job_id'> &
    Partial<Pick<QueryRequest, 'top_k' | 'request_ref'>>;
  documentScope: Array<Pick<DocumentItem, 'document_id' | 'document_version' | 'title'>>;
}

export interface UploadProgress { current: number; total: number; progress?: number }

// [ ]가 있는 예시는 보내지 않고 입력창에 채워, 사용자가 빈칸을 바꾸게 한다.
const exampleQuestions = [
  '이 문서의 핵심 내용을 알려줘',
  '2024년과 2025년 [지표] 차액을 알려줘',
  '검증: [확인할 문장]',
];

function pendingAnswerText({ stage, mode }: Turn) {
  switch (stage) {
    case 'queued':
    case 'starting':
      return '대기 중…';
    case 'routing':
      return '질문 분류 중…';
    case 'retrieving':
      return '근거 검색 중…';
    case 'drafting':
      return '초안 작성 중…';
    case 'verifying':
      return '근거 검증 중…';
    case 'assembling':
      return '답변 정리 중…';
    default:
      return mode === 'search' ? '검색 중…' : '검토 중…';
  }
}

interface ReviewPanelProps {
  turns: Turn[];
  documents: DocumentItem[];
  mode: QueryMode;
  limit: EvidenceLimit;
  connectionReady: boolean;
  selectedCount: number;
  pending: boolean;
  sessionBusy: boolean;
  canPersistSession: boolean;
  upload: UploadProgress | null;
  showEvidenceAudit: boolean;
  onShowEvidenceAudit: (on: boolean) => void;
  onExport: () => void;
  onCancel?: () => void;
  onNew: () => Promise<boolean>;
  onDelete?: () => Promise<boolean>;
  onCompact?: () => void;
  onViewCompaction?: () => void;
  onMode: (mode: QueryMode) => void;
  onLimit: (limit: EvidenceLimit) => void;
  onSubmit: (question: string) => boolean;
  onChoose: (turn: Turn, choice: AnswerChoice) => boolean;
  onJump: (source: SourceReference, page: number, hasHighlight?: boolean) => void;
}

export function ReviewPanel(props: ReviewPanelProps) {
  const [question, setQuestion] = useState('');
  const [confirmDelete, setConfirmDelete] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const thread = useRef<HTMLDivElement>(null);
  const end = useRef<HTMLDivElement>(null);
  const shouldFollow = useRef(true);
  const hintId = useId();
  const constraint = !props.connectionReady ? '서버에 연결한 뒤 질문할 수 있습니다.' :
    props.mode === 'search' && props.selectedCount === 0 ? '검색할 자료를 선택하세요.' :
    props.selectedCount > maxDocumentScope ? `검색할 자료는 ${maxDocumentScope}개까지 선택할 수 있습니다.` : '';
  const acceptsQuestions = !props.pending && !props.sessionBusy && !constraint;
  const canSend = acceptsQuestions && Boolean(question.trim());
  const canDelete = props.connectionReady && !props.pending && !props.sessionBusy && props.onDelete && props.turns.length > 0;

  useEffect(() => { if (shouldFollow.current) end.current?.scrollIntoView({ block: 'end' }); }, [props.turns]);

  function submit(value: string) {
    const text = value.trim();
    if (!acceptsQuestions || !text) return false;
    shouldFollow.current = true;
    return props.onSubmit(text);
  }

  function sendQuestion() {
    if (submit(question)) setQuestion('');
  }

  function resetComposer() {
    shouldFollow.current = true;
    setQuestion('');
    input.current?.focus();
  }

  function fillExample(example: string) {
    const start = example.indexOf('[');
    if (start < 0) {
      if (submit(example)) input.current?.focus();
      return;
    }
    setQuestion(example);
    requestAnimationFrame(() => {
      input.current?.focus();
      input.current?.setSelectionRange(start, example.indexOf(']') + 1);
    });
  }

  return <aside className="review-panel" id="review-panel" aria-label="검토 대화">
    <header className="pane-header review-header">
      <h1>대화</h1>
      <div className="review-actions">
      <Popup label="대화 표시 설정" icon={<Settings size={17} aria-hidden="true" />}>{() =>
        <fieldset>
          <legend>답변 표시</legend>
          <label className="evidence-switch">검색 후보 · 최종 인용
            <input type="checkbox" role="switch" checked={props.showEvidenceAudit}
              onChange={(event) => props.onShowEvidenceAudit(event.target.checked)} />
          </label>
        </fieldset>
      }</Popup>
      <Popup label="대화 메뉴">{(close) => <>
        <button disabled={!props.connectionReady || props.sessionBusy || (!props.canPersistSession && !props.turns.length && !question)}
          onClick={async () => {
            close();
            if (await props.onNew()) resetComposer();
          }}><Plus size={17} />새 질문</button>
        <button disabled={!props.turns.length || props.pending} onClick={() => { close(); props.onExport(); }}>
          <Download size={17} />대화 JSON 내보내기
        </button>
        {props.onCompact && <button disabled={props.pending || props.sessionBusy} onClick={() => { close(); props.onCompact?.(); }}>
          <Archive size={17} />대화 컨텍스트 압축
        </button>}
        {props.onViewCompaction && <button disabled={props.sessionBusy} onClick={() => { close(); props.onViewCompaction?.(); }}>
          <FileText size={17} />최근 압축 메모 보기
        </button>}
        <button disabled={!canDelete} onClick={() => { close(); setConfirmDelete(true); }}>
          <Trash2 size={17} />대화 삭제
        </button>
        <fieldset><legend>대화 모드</legend>
          <label><input type="radio" name="query-mode" checked={props.mode === 'qa'} onChange={() => props.onMode('qa')} />질의·검증</label>
          <label><input type="radio" name="query-mode" checked={props.mode === 'search'} onChange={() => props.onMode('search')} />검색만</label>
        </fieldset>
        <fieldset className="evidence-limit"><legend>근거 수</legend>
          {([3, 5, 10] as const).map((limit) => <label key={limit}>
            <input type="radio" name="evidence-limit" checked={props.limit === limit} onChange={() => props.onLimit(limit)} />{limit}
          </label>)}
        </fieldset>
      </>}</Popup>
      </div>
    </header>
    {confirmDelete && <Dialog title="대화를 삭제할까요?" onClose={() => setConfirmDelete(false)}>
      <div className="dialog-body form-stack">
        <p>이 대화의 모든 질문과 답변이 삭제됩니다. 삭제한 대화는 복구할 수 없습니다.</p>
        <div className="dialog-actions">
          <button className="text-button" onClick={() => setConfirmDelete(false)}>취소</button>
          <button className="primary-button" disabled={!canDelete} onClick={async () => {
            setConfirmDelete(false);
            if (await props.onDelete?.()) resetComposer();
          }}>대화 삭제</button>
        </div>
      </div>
    </Dialog>}
    <div className="thread" ref={thread} onScroll={() => {
      const node = thread.current;
      if (node) shouldFollow.current = node.scrollHeight - node.scrollTop - node.clientHeight < 64;
    }}>
      {props.turns.length === 0 && <ul className="question-examples" aria-label="예시 질문">
        {exampleQuestions.map((example) => <li key={example}>
          <button type="button" disabled={!acceptsQuestions || props.selectedCount === 0} onClick={() => fillExample(example)}>{example}</button>
        </li>)}
      </ul>}
      {props.turns.map((turn) => <article className="turn" key={turn.id}>
        <p className="question-bubble">{turn.choiceLabel ? `${turn.question} → ${turn.choiceLabel}` : turn.question}</p>
        {turn.notice ? <p className="thread-notice" role="status">{turn.notice}</p> :
          turn.review ? <AnswerBubble review={turn.review} documents={props.documents} onJump={props.onJump}
            showEvidenceAudit={props.showEvidenceAudit}
            onChoose={props.pending || props.sessionBusy || !props.connectionReady ? undefined : (choice) => {
              shouldFollow.current = true;
              props.onChoose(turn, choice);
            }} /> :
          <div className="answer">
            <div className="answer-header"><BrandMark /><span className="speaker">앵커</span>
              {turn.error && <span className="thread-status status-error">오류</span>}
            </div>
            <div className="answer-bubble">
              {turn.error ? <p className="answer-text" role="alert">{turn.error}</p> : turn.answerText ?
                <p className="answer-text">{turn.answerText}</p> : <p className="pending-answer" role="status">{pendingAnswerText(turn)}</p>}
            </div>
          </div>}
      </article>)}
      <div ref={end} />
    </div>
    {props.upload && <div className="upload-progress" role="status">
      <span>자료 추가 중{props.upload.total > 1 ? ` · ${props.upload.current}/${props.upload.total}` : ''}</span>
      <progress max={100} value={props.upload.progress} aria-label="자료 추가 진행률" />
      {props.upload.progress !== undefined && <span className="meta">{Math.round(props.upload.progress)}%</span>}
    </div>}
    <form className="composer-wrap" onSubmit={(event) => { event.preventDefault(); sendQuestion(); }}>
      {constraint && <p className="composer-hint" id={hintId}>{constraint}</p>}
      <div className="composer">
        <textarea ref={input} aria-label="문서에 질문하기" placeholder="문서에 질문하기" rows={1} maxLength={4000}
          aria-describedby={constraint ? hintId : undefined} value={question} onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
              event.preventDefault(); sendQuestion();
            }
          }} />
        <IconButton label={props.pending ? (props.onCancel ? '답변 대기 중단' : '답변 대기 중') : '전송'} className="send-button"
          type={props.pending ? 'button' : 'submit'} onClick={props.pending ? props.onCancel : undefined}
          disabled={props.pending ? !props.onCancel : !canSend}>
          {props.pending ? <span aria-hidden="true">■</span> : <ArrowUp size={20} />}
        </IconButton>
      </div>
    </form>
  </aside>;
}
