import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { FileText, FolderOpen, MessageSquare, X } from 'lucide-react';
import { api, apiErrorText, isAbort, pollJob } from './api';
import type { UploadResult } from './api';
import { maxDocumentScope, threadLabels } from './contracts';
import type { AnswerChoice, DocumentItem, EvidenceLimit, FinalReview, ModelConfig, QueryMode, QueryRequest, SourceReference } from './contracts';
import { IconButton } from './Controls';
import { Explorer } from './Explorer';
import { Reader } from './Reader';
import type { ReaderLocation } from './Reader';
import { ReviewPanel } from './ReviewPanel';
import type { Turn, UploadProgress } from './ReviewPanel';
import { ModelDialog, RenameDialog, RestoreDialog } from './WorkspaceDialogs';

type Pane = 'explorer' | 'reader' | 'review';
type WorkspaceDialog = { kind: 'settings' | 'restore' } | { kind: 'rename'; item: DocumentItem };

const pdfWideStorageKey = 'reportanchor.pdfWide';
const evidenceAuditStorageKey = 'reportanchor.showEvidenceAudit';
const stoppedNotice = '답변 대기를 중단했습니다. 질문을 다시 보내 이어갈 수 있습니다.';
const scopeChangedNotice = '문서 선택이 바뀌어 이전 질문의 답변을 표시하지 않았습니다. 다시 질문해 주세요.';

function reviewText(review: FinalReview) {
  return review.answer?.blocks.map((block) => {
    if (block.type === 'checklist') return [block.summary, ...block.items.map((item) => item.label)].join('\n');
    if (block.type === 'claim_verdicts') return block.items.map((item) => `${item.statement} (${item.verdict})`).join('\n');
    if (block.type === 'document_summary') return [block.title, ...block.sections.flatMap((section) =>
      [section.heading, ...section.passages.map((passage) => passage.text)])].join('\n');
    const segments = block.type === 'paragraph' ? block.segments : block.sentence;
    return segments.map((segment) => segment.text.trim()).filter(Boolean).join(' ');
  }).filter((text) => text.trim()).join('\n\n') || review.summary_text || '';
}

function conversationHistory(turns: Turn[], scopeKey: string): NonNullable<QueryRequest['conversation_history']> {
  // 현재 문서 범위와 같은 범위에서 완료된 턴만 문맥으로 보낸다(다른 문서의 답변이 섞이지 않게).
  const completed = turns.flatMap(({ question, review, notice, error, scopeKey: turnScope }) =>
    review && review.thread_status !== 'error' && !notice && !error && turnScope === scopeKey ? [{ question, review }] : []);

  return completed.slice(-8).map(({ question, review }) => ({
      question: Array.from(question).slice(0, 2000).join(''),
      answer: Array.from(reviewText(review)).slice(0, 4000).join(''),
      route: review.mode === 'search' ? 'search' : review.route ?? undefined,
  }));
}

function comparisonRecords(turns: Turn[]) {
  // The engine checks the document ID and version of each record against the active scope.
  return turns.flatMap(({ review }) => review?.comparison_memory ? [review.comparison_memory] : []).slice(-24);
}

function exportConversation(turns: Turn[]) {
  const exportedAt = new Date().toISOString();
  const data = {
    schema_version: 'reportanchor.conversation.v1',
    exported_at: exportedAt,
    turns: turns.map((turn) => {
      const { question, ...request } = turn.request;
      return {
        submitted_at: turn.submittedAt,
        finished_at: turn.finishedAt ?? null,
        request: { ...request, query: question },
        documents: turn.documentScope.map((doc) => ({ id: doc.document_id, title: doc.title, version: doc.document_version ?? null })),
        model: turn.review?.model ?? null,
        route: turn.review?.route ?? (turn.review?.mode === 'search' ? 'search' : null),
        job_id: turn.jobId ?? null,
        last_stage: turn.stage ?? null,
        status: turn.error || turn.review?.thread_status === 'error' ? 'error' : turn.notice ? 'interrupted' : 'received',
        answer_text: turn.review ? reviewText(turn.review) : null,
        result: turn.review ?? null,
        error: turn.error ?? turn.review?.error_message ?? null,
        notice: turn.notice ?? null,
      };
    }),
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const anchor = window.document.createElement('a');
  anchor.href = url;
  anchor.download = `reportanchor-conversation-${exportedAt.replace(/[:.]/g, '-')}.json`;
  window.document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function reviewMatches(review: FinalReview | null | undefined, requestRef: string, mode: QueryMode): review is FinalReview {
  return Boolean(review && review.request_ref === requestRef && review.mode === mode &&
    Object.hasOwn(threadLabels, review.thread_status) &&
    Array.isArray(review.verified_claims) && Array.isArray(review.unconfirmed_items) && Array.isArray(review.sources));
}

export default function App() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [model, setModel] = useState<ModelConfig>({ provider: 'local', model: null });
  const [connection, setConnection] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [connectionAttempt, setConnectionAttempt] = useState(0);
  const [location, setLocation] = useState<ReaderLocation | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [collapsed, setCollapsed] = useState(false);
  const [pdfWide, setPdfWide] = useState(() => {
    try { return localStorage.getItem(pdfWideStorageKey) === 'true'; } catch { return false; }
  });
  const [showEvidenceAudit, setShowEvidenceAudit] = useState(() => {
    try { return localStorage.getItem(evidenceAuditStorageKey) === 'true'; } catch { return false; }
  });
  const [pane, setPane] = useState<Pane>('reader');
  const [highlight, setHighlight] = useState(true);
  const [mode, setMode] = useState<QueryMode>('qa');
  const [limit, setLimit] = useState<EvidenceLimit>(3);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pendingId, setPendingId] = useState<string | null>(null);
  const [upload, setUpload] = useState<UploadProgress | null>(null);
  const [notice, setNotice] = useState('');
  const [dialog, setDialog] = useState<WorkspaceDialog | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const uploadRequest = useRef<AbortController | null>(null);
  const queryRequest = useRef<AbortController | null>(null);
  const lastPages = useRef(new Map<string, number>());
  const rememberPage = useCallback((id: string, page: number) => { lastPages.current.set(id, page); }, []);
  const document = documents.find((item) => item.document_id === location?.documentId);
  const scope = documents.filter((item) => item.active && selected.has(item.document_id));
  const scopeKey = JSON.stringify(scope.map((item) =>
    [item.document_id, item.document_version ?? null] as const).sort(([left], [right]) => left.localeCompare(right)));
  const currentScopeKey = useRef(scopeKey);

  useLayoutEffect(() => { currentScopeKey.current = scopeKey; }, [scopeKey]);

  useEffect(() => {
    try { localStorage.setItem(pdfWideStorageKey, String(pdfWide)); } catch { /* 저장소를 사용할 수 없는 경우 */ }
  }, [pdfWide]);
  useEffect(() => {
    try { localStorage.setItem(evidenceAuditStorageKey, String(showEvidenceAudit)); } catch { /* 저장소를 사용할 수 없는 경우 */ }
  }, [showEvidenceAudit]);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    Promise.all([api.health(signal), api.documents(signal)]).then(([, response]) => {
      if (signal.aborted) return;
      const active = response.documents.filter((item) => item.active);
      setDocuments(response.documents);
      setModel(response.model);
      const initialScope = active.length > maxDocumentScope ? active.slice(0, 1) : active;
      setSelected(new Set(initialScope.map((item) => item.document_id)));
      setLocation(active[0] ? { documentId: active[0].document_id, page: 1 } : null);
      setConnection('ready');
    }).catch(() => { if (!signal.aborted) setConnection('failed'); });
    return () => controller.abort();
  }, [connectionAttempt]);

  useEffect(() => () => {
    uploadRequest.current?.abort();
    queryRequest.current?.abort();
  }, []);

  function navigate(next: ReaderLocation) {
    lastPages.current.set(next.documentId, next.page);
    setLocation(next);
    setPane('reader');
  }

  function open(item: DocumentItem) {
    if (location?.documentId === item.document_id) {
      setPane('reader');
      return;
    }
    navigate({ documentId: item.document_id, page: Math.min(lastPages.current.get(item.document_id) ?? 1, Math.max(1, item.page_count)) });
  }

  function jump(source: SourceReference, page: number, hasHighlight = true) {
    const item = documents.find((entry) => entry.document_id === source.document_id);
    if (!item || page > item.page_count ||
      (item.document_version && source.document_version && item.document_version !== source.document_version)) {
      setNotice('인용된 문서 버전의 지면을 열 수 없습니다.');
      return;
    }
    setHighlight(true);
    navigate({ documentId: source.document_id, page, chunkId: source.block_only ? undefined : source.chunk_id,
      highlightBlockIds: source.highlight_block_ids, highlightAvailable: hasHighlight });
  }

  function select(id: string, checked: boolean) {
    setSelected((current) => {
      const next = new Set(current);
      if (checked) next.add(id);
      else next.delete(id);
      return next;
    });
  }

  async function updateDocument(id: string, patch: { title?: string; active?: boolean }) {
    const updated = await api.updateDocument(id, patch);
    setDocuments((current) => current.map((item) => item.document_id === id ? updated : item));
    if (patch.active === false) {
      select(id, false);
      setLocation((current) => {
        if (current?.documentId !== id) return current;
        const next = documents.find((item) => item.active && item.document_id !== id);
        return next ? { documentId: next.document_id, page: lastPages.current.get(next.document_id) ?? 1 } : null;
      });
    }
  }

  function chooseFiles() {
    if (connection === 'ready') fileInput.current?.click();
    else setNotice('서버에 연결한 뒤 자료를 추가하세요.');
  }

  async function addFiles(files: File[]) {
    if (!files.length || uploadRequest.current) return;
    if (connection !== 'ready') { setNotice('서버에 연결한 뒤 자료를 추가하세요.'); return; }
    const pdfs = files.filter((file) => file.type === 'application/pdf' || /\.pdf$/i.test(file.name));
    if (!pdfs.length) { setNotice('PDF 파일을 추가하세요.'); return; }
    setNotice('');
    const controller = new AbortController();
    const { signal } = controller;
    uploadRequest.current = controller;
    const known = new Set(documents.map((item) => item.document_id));
    const added = new Set<string>();
    const errors: string[] = [];
    if (pdfs.length < files.length) errors.push('PDF 형식의 파일만 추가할 수 있습니다.');

    try {
      for (const [index, file] of pdfs.entries()) {
        signal.throwIfAborted();
        const position = { current: index + 1, total: pdfs.length };
        setUpload(position);
        try {
          const { job_id } = await api.upload(file, signal);
          const result = await pollJob<UploadResult>(job_id, signal, (job) => {
            if (typeof job.progress === 'number' && Number.isFinite(job.progress)) {
              setUpload({ ...position, progress: Math.min(100, Math.max(0, job.progress)) });
            }
          });
          if (result?.document_id) added.add(result.document_id);
        } catch (error) {
          if (signal.aborted || isAbort(error)) throw error;
          errors.push(apiErrorText(error, `${file.name}을(를) 추가하지 못했습니다.`));
        }
      }
      const response = await api.documents(signal);
      if (signal.aborted) return;
      const newlyAvailable = response.documents.filter((item) => item.active && (added.has(item.document_id) || !known.has(item.document_id)));
      setDocuments(response.documents);
      setSelected((current) => {
        const next = new Set(response.documents.filter((item) => item.active && current.has(item.document_id)).map((item) => item.document_id));
        for (const item of newlyAvailable) next.add(item.document_id);
        return next;
      });
      for (const item of newlyAvailable) {
        if (item.extraction_notice) errors.push(item.extraction_notice);
      }
      if (newlyAvailable[0]) open(newlyAvailable[0]);
    } catch (error) {
      if (!signal.aborted) errors.push(apiErrorText(error, '자료 목록을 새로 불러오지 못했습니다.'));
    } finally {
      if (!signal.aborted) {
        setUpload(null);
        if (errors.length) setNotice([...new Set(errors)].join(' '));
      }
      if (uploadRequest.current === controller) uploadRequest.current = null;
    }
  }

  function updateTurn(id: string, result: Partial<Turn>) {
    setTurns((current) => current.map((turn) => turn.id === id ? { ...turn, ...result } : turn));
  }

  function submit(question: string, choice?: AnswerChoice) {
    const queryMode: QueryMode = choice ? 'qa' : mode;  // 후보 칩은 항상 질의·검증으로 다시 묻는다
    if ((queryMode === 'search' && !scope.length) || scope.length > maxDocumentScope || connection !== 'ready' || queryRequest.current) return false;
    const controller = new AbortController();
    const { signal } = controller;
    queryRequest.current = controller;
    const id = crypto.randomUUID();
    const requestScopeKey = scopeKey;
    const previous = [...turns].reverse().find((turn) => turn.scopeKey === requestScopeKey
      && turn.review?.evidence_audit && !turn.review.audit_of);
    const requestSnapshot = {
      question, document_ids: scope.map((item) => item.document_id), mode: queryMode, top_k: limit,
      request_ref: id, previous_job_id: previous?.jobId,
    };
    setTurns((current) => [...current, {
      id, question, mode: queryMode, scopeKey: requestScopeKey, choiceLabel: choice?.label,
      submittedAt: new Date().toISOString(), request: requestSnapshot,
      documentScope: scope.map(({ document_id, document_version, title }) => ({ document_id, document_version, title })),
    }]);
    setPendingId(id);
    const request: QueryRequest = {
      ...requestSnapshot,
      conversation_history: conversationHistory(turns, requestScopeKey),
      comparison_context: queryMode === 'qa' ? {
        turn: turns.length + 1, records: comparisonRecords(turns),
        ...(choice ? { choice: choice.choice, baseline_year: choice.baseline_year } : {}),
      } : undefined,
    };

    let stage: string | undefined;
    api.query(request, signal).then(({ job_id }) => {
      if (!signal.aborted) updateTurn(id, { jobId: job_id });
      return pollJob<FinalReview>(job_id, signal, (job) => {
        if (!signal.aborted && job.stage && job.stage !== stage) {
          stage = job.stage;
          updateTurn(id, { stage });
        }
      });
    }).then((review) => {
      if (signal.aborted) return;
      if (currentScopeKey.current !== requestScopeKey) {
        updateTurn(id, { notice: scopeChangedNotice });
        return;
      }
      if (!reviewMatches(review, id, queryMode)) throw new Error('Invalid review');
      updateTurn(id, { review });
    }).catch((error: unknown) => {
      if (queryRequest.current !== controller) return;
      if (signal.aborted || isAbort(error)) updateTurn(id, { notice: stoppedNotice });
      else if (currentScopeKey.current !== requestScopeKey) updateTurn(id, { notice: scopeChangedNotice });
      else updateTurn(id, { error: apiErrorText(error, '질문을 처리하지 못했습니다. 다시 시도하세요.') });
    }).finally(() => {
      if (queryRequest.current === controller) {
        updateTurn(id, { finishedAt: new Date().toISOString() });
        queryRequest.current = null;
        setPendingId(null);
      }
    });
    return true;
  }

  function stopQuery() {
    if (!pendingId || !queryRequest.current) return;
    queryRequest.current.abort();
    queryRequest.current = null;
    updateTurn(pendingId, { notice: stoppedNotice });
    setPendingId(null);
  }

  function newQuestion() {
    queryRequest.current?.abort();
    queryRequest.current = null;
    setPendingId(null);
    setTurns([]);
  }

  return <div className={`workspace${collapsed ? ' explorer-collapsed' : ''}${pdfWide ? ' pdf-wide' : ''}`} data-pane={pane}>
    <input type="file" ref={fileInput} hidden accept="application/pdf,.pdf" multiple onChange={(event) => {
      void addFiles(Array.from(event.target.files ?? []));
      event.target.value = '';
    }} />
    <Explorer collapsed={collapsed} documents={documents} openId={location?.documentId ?? null} selected={selected}
      uploading={upload !== null} onCollapse={setCollapsed} onPick={chooseFiles} onUpload={(files) => void addFiles(files)}
      onOpen={open} onSelect={select} onRename={(item) => setDialog({ kind: 'rename', item })}
      onArchive={(item) => { void updateDocument(item.document_id, { active: false }).catch(() => setNotice('자료를 제외하지 못했습니다.')); }}
      onRestore={() => setDialog({ kind: 'restore' })} onSettings={() => setDialog({ kind: 'settings' })} />
    <Reader document={document} location={location} highlight={highlight} uploading={upload !== null} onPick={chooseFiles}
      pdfWide={pdfWide} onTogglePdfWide={() => setPdfWide((wide) => !wide)}
      onHighlight={() => setHighlight(!highlight)} onVisiblePage={rememberPage} onPage={(page) => {
        if (location) navigate({ documentId: location.documentId, page });
      }} />
    <ReviewPanel documents={documents} turns={turns} mode={mode} limit={limit} upload={upload}
      pending={pendingId !== null} connectionReady={connection === 'ready'} selectedCount={scope.length} onMode={setMode} onLimit={setLimit}
      showEvidenceAudit={showEvidenceAudit} onShowEvidenceAudit={setShowEvidenceAudit}
      onExport={() => exportConversation(turns)} onCancel={stopQuery} onNew={newQuestion}
      onSubmit={(question) => submit(question)} onJump={jump}
      onChoose={(turn, choice) => {
        const candidate = comparisonRecords(turns).find((record) => record.request_ref === choice.choice);
        if (!candidate || !scope.some((doc) => doc.document_id === candidate.document_key && doc.document_version === candidate.version)) {
          setNotice('문서 선택이 바뀌어 이 선택지를 쓸 수 없습니다. 질문을 다시 보내 주세요.');
          return false;
        }
        return submit(turn.question, choice);
      }} />
    <nav className="compact-nav" aria-label="워크스페이스">
      <button aria-pressed={pane === 'explorer'} onClick={() => { setCollapsed(false); setPane('explorer'); }}><FolderOpen size={18} />자료</button>
      <button aria-pressed={pane === 'reader'} onClick={() => setPane('reader')}><FileText size={18} />지면</button>
      <button aria-pressed={pane === 'review'} onClick={() => setPane('review')}><MessageSquare size={18} />대화</button>
    </nav>
    {(notice || connection === 'failed' || (upload && pane !== 'review')) && <div className="workspace-notice"
      data-upload-only={!notice && connection !== 'failed' ? 'true' : undefined}>
      {notice ? <><p role="alert">{notice}</p><IconButton label="알림 닫기" onClick={() => setNotice('')}><X size={18} /></IconButton></> :
        connection === 'failed' ? <><p role="status">서버에 연결하지 못했습니다.</p>
          <button className="text-button" onClick={() => { setConnection('loading'); setConnectionAttempt(connectionAttempt + 1); }}>다시 연결</button></> :
          <><p role="status">자료 추가 중{upload?.progress !== undefined ? ` · ${Math.round(upload.progress)}%` : '…'}</p>
            <button className="text-button" onClick={() => setPane('review')}>진행 보기</button></>}
    </div>}
    {dialog?.kind === 'settings' && <ModelDialog config={model} onConnectionChange={() => {
      void api.documents().then((response) => setModel(response.model)).catch(() => undefined);
    }} onClose={() => setDialog(null)} onSave={async (config) => {
      setModel(await api.model(config));
    }} />}
    {dialog?.kind === 'rename' && <RenameDialog item={dialog.item} onClose={() => setDialog(null)}
      onSave={(title) => updateDocument(dialog.item.document_id, { title })} />}
    {dialog?.kind === 'restore' && <RestoreDialog items={documents.filter((item) => !item.active)} onClose={() => setDialog(null)}
      onRestore={(item) => updateDocument(item.document_id, { active: true })} />}
  </div>;
}
