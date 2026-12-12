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
  request: Pick<QueryRequest, 'question' | 'document_ids' | 'mode' | 'session_id' | 'previous_job_id' | 'previous_turn_job_id'> &
    Partial<Pick<QueryRequest, 'top_k' | 'request_ref'>>;
  documentScope: Array<Pick<DocumentItem, 'document_id' | 'document_version' | 'title'>>;
}

export interface UploadProgress { current: number; total: number; progress?: number }

const exampleQuestions = [
  { text: '이 문서의 핵심 내용을 3줄로 정리해 줘' },
  { text: '주요 수치와 출처 쪽수를 알려줘' },
  { text: '지원 대상이나 조건 같은 기준을 확인해 줘', edit: '지원 대상이나 조건' },
  { text: '다음 문장을 검증해 줘: (확인할 문장)', edit: '(확인할 문장)' },
];

function pendingAnswerText({ stage, mode }: Turn) {
  stage = stage?.trim();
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
      if (stage) return stage.endsWith('…') ? stage : `${stage}…`;
      return mode === 'search' ? '검색 중…' : '검토 중…';
  }
}

function ElapsedTime({ submittedAt }: { submittedAt: string }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const startedAt = Date.parse(submittedAt);
  if (!Number.isFinite(startedAt)) return null;
  return <small>{Math.max(0, Math.floor((now - startedAt) / 1000))}초</small>;
}

interface ReviewPanelProps {
  turns: Turn[];
  documents: DocumentItem[];
  mode: QueryMode;
  limit: EvidenceLimit;
  connectionReady: boolean;
  selectedCount: number;
  selectedTitle?: string;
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
  const constraint = props.selectedCount === 0 ? '질문할 문서를 왼쪽에서 선택해 주세요.' :
    !props.connectionReady ? '서버에 연결한 뒤 질문할 수 있습니다.' :
    props.selectedCount > maxDocumentScope ? `검색할 자료는 ${maxDocumentScope}개까지 선택할 수 있습니다.` : '';
  const acceptsQuestions = !props.pending && !props.sessionBusy && !constraint;
  const canSend = acceptsQuestions && Boolean(question.trim());
  const hasTurns = props.turns.length > 0;
  const canDelete = props.connectionReady && !props.pending && !props.sessionBusy && props.onDelete && hasTurns;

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

  function fillExample({ text, edit }: typeof exampleQuestions[number]) {
    if (!edit) {
      if (submit(text)) input.current?.focus();
      return;
    }
    const start = text.indexOf(edit);
    setQuestion(text);
    requestAnimationFrame(() => {
      input.current?.focus();
      input.current?.setSelectionRange(start, start + edit.length);
    });
  }

  return <aside className="review-panel" id="review-panel" aria-label="검토 대화">
    <header className="pane-header review-header">
      <h1>대화</h1>
      <div className="review-actions">
      {hasTurns && <button type="button" className="text-button" disabled={!props.connectionReady || props.sessionBusy}
        onClick={async () => {
          if (await props.onNew()) resetComposer();
        }}><Plus size={17} aria-hidden="true" />새 대화</button>}
      <Popup label="답변 표시 설정" icon={<Settings size={17} aria-hidden="true" />}>{() =>
        <fieldset>
          <legend>답변 표시</legend>
          <label className="evidence-switch">검색 근거 상세 보기
            <input type="checkbox" role="switch" checked={props.showEvidenceAudit}
              aria-describedby="evidence-description"
              onChange={(event) => props.onShowEvidenceAudit(event.target.checked)} />
          </label>
          <p id="evidence-description">검색한 자료와 답변에 인용한 부분을 보여 줘요.</p>
        </fieldset>
      }</Popup>
      <Popup label="대화 메뉴">{(close) => <>
        <button disabled={!hasTurns || props.pending} onClick={() => { close(); props.onExport(); }}>
          <Download size={17} />대화 기록 저장 (JSON)
        </button>
        {props.onCompact && <button disabled={!hasTurns || props.pending || props.sessionBusy} onClick={() => { close(); props.onCompact?.(); }}>
          <Archive size={17} /><span>이전 대화 압축<small>
            {hasTurns ? '오래된 대화를 요약해 다음 답변에 활용해요.' : '대화가 생기면 사용할 수 있어요.'}
          </small></span>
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
      {!hasTurns && <ul className="question-examples" aria-label="예시 질문">
        {exampleQuestions.map((example) => <li key={example.text}>
          <button type="button" disabled={!acceptsQuestions} onClick={() => fillExample(example)}>{example.text}</button>
        </li>)}
      </ul>}
      {props.turns.map((turn) => <article className="turn" key={turn.id}>
        <p className="question-bubble">{turn.choiceLabel ? `${turn.question} → ${turn.choiceLabel}` : turn.question}</p>
        {turn.notice ? <p className="thread-notice" role="status">{turn.notice}</p> :
          turn.review ? <AnswerBubble review={turn.review} documents={props.documents} onJump={props.onJump}
            showEvidenceAudit={props.showEvidenceAudit}
            onChoose={!acceptsQuestions ? undefined : (choice) => {
              shouldFollow.current = true;
              props.onChoose(turn, choice);
            }} /> :
          <div className="answer">
            <div className="answer-header"><BrandMark /><span className="speaker">앵커</span>
              {turn.error && <span className="thread-status status-error">오류</span>}
            </div>
            <div className="answer-bubble">
              {turn.error ? <p className="answer-text" role="alert">{turn.error}</p> : turn.answerText ?
                <p className="answer-text">{turn.answerText}</p> :
                <p className="pending-answer">
                  <span aria-live="polite">{pendingAnswerText(turn)}</span>
                  <ElapsedTime submittedAt={turn.submittedAt} />
                </p>}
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
      <div className="composer-hint" id={hintId}>
        <span>선택 문서 {props.selectedCount}개</span>
        {props.selectedTitle && <span className="truncate" title={props.selectedTitle}>{props.selectedTitle}</span>}
        {constraint && <p>{constraint}</p>}
      </div>
      <div className="composer">
        <textarea ref={input} aria-label="문서에 질문하기" placeholder="문서에 질문하기" rows={1} maxLength={4000}
          aria-describedby={hintId} value={question} onChange={(event) => setQuestion(event.target.value)}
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
