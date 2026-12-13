import { api, apiErrorText, isApiStatus, JobError, pollJob } from './api';
import { maxDocumentScope, threadLabels } from './contracts';
import type { DocumentItem, FinalReview, Job, QueryAccepted, QueryMode, SessionDetails, SessionTurn } from './contracts';
import type { Turn } from './ReviewPanel';

const sessionStorageKey = 'reportanchor.session_id';
const interruptedNotice = '질문 처리가 중단되었습니다. 질문을 다시 보내 주세요.';
const queryFailureMessage = '질문을 처리하지 못했습니다. 다시 시도하세요.';

export function rememberSession(sessionId: string | null) {
  try {
    if (sessionId) localStorage.setItem(sessionStorageKey, sessionId);
    else localStorage.removeItem(sessionStorageKey);
  } catch { /* 저장소를 사용할 수 없는 경우 */ }
}

export async function deleteSavedSession(sessionId: string, signal: AbortSignal) {
  try {
    await api.deleteSession(sessionId, signal);
  } catch (error) {
    if (!isApiStatus(error, 404)) throw error;
  }
  signal.throwIfAborted();
  rememberSession(null);
}

export async function createSession(documentIds: string[], signal: AbortSignal) {
  try {
    return await api.createSession(documentIds.length <= maxDocumentScope ? { document_ids: documentIds } : {}, signal);
  } catch (error) {
    if (isApiStatus(error, 404)) return null;
    throw error;
  }
}

export async function openSession(documentIds: string[], signal: AbortSignal): Promise<Pick<SessionDetails, 'session' | 'turns'> | null> {
  let storedId: string | null = null;
  try { storedId = localStorage.getItem(sessionStorageKey); } catch { /* 저장소를 사용할 수 없는 경우 */ }
  if (storedId) {
    try {
      return await api.session(storedId, signal);
    } catch (error) {
      if (!isApiStatus(error, 404)) throw error;
    }
  }
  signal.throwIfAborted();
  const session = await createSession(documentIds, signal);
  signal.throwIfAborted();
  rememberSession(session?.session_id ?? null);
  return session && { session, turns: [] };
}

export function documentScopeKey(docs: Array<Pick<DocumentItem, 'document_id' | 'document_version'>>) {
  return JSON.stringify(docs.map((item) => [item.document_id, item.document_version ?? null] as const)
    .sort(([left], [right]) => left.localeCompare(right)));
}

function isInterrupted(status: string) {
  return status === 'interrupted' || status === 'cancelled';
}

function pendingJobId(turn: SessionTurn) {
  return turn.status === 'queued' || turn.status === 'running' ? turn.job_id : null;
}

export function restoreTurn(turn: SessionTurn): Turn {
  const interrupted = isInterrupted(turn.status);
  const pending = Boolean(pendingJobId(turn));
  const hasAnswer = !interrupted && !pending;
  const review = hasAnswer ? turn.final_review ?? undefined : undefined;
  const documentScope = (turn.document_scope ?? []).map((doc) => ({
    document_id: doc.document_id, document_version: doc.document_version ?? doc.version ?? undefined, title: doc.title ?? doc.document_id,
  }));
  const error = hasAnswer ? turn.error_message || (['error', 'failed'].includes(turn.status) && !review
    ? queryFailureMessage : undefined) : undefined;
  const answerText = turn.answer_text ?? undefined;
  return {
    id: turn.turn_id, question: turn.question, mode: turn.mode, pending, review, error, answerText,
    stage: pending ? turn.status : undefined,
    comparisonMemory: hasAnswer ? turn.comparison_memory ?? undefined : undefined,
    notice: interrupted ? interruptedNotice : pending || review ? undefined : turn.notice ||
      (!error && !answerText ? '저장된 답변이 없습니다.' : undefined),
    jobId: turn.job_id ?? undefined, submittedAt: turn.created_at, finishedAt: turn.finished_at ?? undefined,
    request: { question: turn.question, mode: turn.mode, session_id: turn.session_id,
      document_ids: documentScope.map((doc) => doc.document_id), request_ref: turn.request_ref ?? review?.request_ref },
    documentScope, scopeKey: turn.document_scope ? documentScopeKey(documentScope) : undefined,
  };
}

export function reviewMatches(review: FinalReview | null | undefined, requestRef: string | null, mode: QueryMode): review is FinalReview {
  return Boolean(review && typeof review.request_ref === 'string' && review.request_ref &&
    (requestRef === null || review.request_ref === requestRef) && review.mode === mode &&
    Object.hasOwn(threadLabels, review.thread_status) &&
    Array.isArray(review.verified_claims) && Array.isArray(review.unconfirmed_items) && Array.isArray(review.sources));
}

export async function pollQuery({ job_id, session_id, turn_id }: QueryAccepted, signal: AbortSignal,
  onUpdate: (job: Job<FinalReview>) => void, { retryOnRequestError = false } = {}) {
  const job = await pollJob(job_id, signal, onUpdate, { retryOnRequestError });
  signal.throwIfAborted();
  const review = job.result;
  if (!session_id || !review) return { review };

  const answerText = review.answer_text ?? job.answer_text;
  if (typeof answerText === 'string') return { review, answerText };

  // A session lookup failure should still let the user see the completed review.
  const session = await api.session(session_id, signal).catch(() => undefined);
  signal.throwIfAborted();
  const savedTurn = session?.turns.find((turn) => turn_id ? turn.turn_id === turn_id : turn.job_id === job_id);
  return { review, answerText: savedTurn?.answer_text ?? undefined };
}

export async function resumeSessionTurn(turn: SessionTurn, signal: AbortSignal, update: (result: Partial<Turn>) => void) {
  const jobId = pendingJobId(turn);
  if (!jobId) return;
  let stage = turn.status;
  try {
    const { review, answerText } = await pollQuery({ job_id: jobId, session_id: turn.session_id, turn_id: turn.turn_id }, signal, (job) => {
      if (!signal.aborted && job.stage && stage !== job.stage) {
        stage = job.stage;
        update({ stage });
      }
    }, { retryOnRequestError: true });
    if (signal.aborted) return;
    if (!reviewMatches(review, turn.request_ref, turn.mode)) throw new Error('Invalid review');
    update({ review, answerText, pending: false, finishedAt: new Date().toISOString() });
  } catch (error) {
    if (signal.aborted) return;
    const interrupted = isApiStatus(error, 404) || (error instanceof JobError && isInterrupted(error.status));
    update({
      ...(interrupted ? { notice: interruptedNotice } : { error: apiErrorText(error, queryFailureMessage) }),
      pending: false,
      finishedAt: new Date().toISOString(),
    });
  }
}
