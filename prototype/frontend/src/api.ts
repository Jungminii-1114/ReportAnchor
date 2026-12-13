import type {
  ChunkDetail, CompactSessionResult, CreateSessionRequest, DocumentDetail, DocumentItem, DocumentsResponse,
  Job, JobAccepted, ModelChoices, ModelConfig, ModelConnections, ModelRequest, PageLayout, PageTextLayer, PageTextLine, Provider,
  QueryAccepted, QueryRequest, Session, SessionDetails, UpdateSessionRequest,
} from './contracts';

class ApiError extends Error {
  constructor(readonly status: number, readonly detail?: string, readonly userMessage?: string) {
    super(userMessage ?? '서버 요청에 실패했습니다.');
  }
}

async function errorDetail(response: Response, maxLength = 200) {
  try {
    const body: unknown = await response.json();
    const detail = (body as { detail?: unknown } | null)?.detail;
    if (typeof detail === 'string' && detail.trim() && detail.length <= maxLength) return detail.trim();
  } catch {
    // 본문이 JSON이 아니면 상태 코드만 사용한다.
  }
  return undefined;
}

export class JobError extends Error {
  constructor(readonly status: Job<unknown>['status'], message: string) {
    super(message);
  }
}

export function isAbort(error: unknown) {
  return error instanceof DOMException && error.name === 'AbortError';
}

export function isApiStatus(error: unknown, status: number) {
  return error instanceof ApiError && error.status === status;
}

export function apiErrorText(error: unknown, fallback: string) {
  if (error instanceof JobError && error.message) return error.message;
  if (!(error instanceof ApiError)) return fallback;
  if (error.userMessage) return error.userMessage;
  if (error.status === 413) return '파일이 업로드 허용 크기를 초과했습니다.';
  if (error.status === 429) return '작업이 많습니다. 잠시 후 다시 시도하세요.';
  if (error.status === 400 && error.detail) return error.detail;
  return error.userMessage ?? fallback;
}

async function checkedFetch(path: string, options?: RequestInit) {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    const modelConflict = path === '/model' && options?.method === 'POST' && response.status === 409;
    const compactionConflict = path.endsWith('/compact') && options?.method === 'POST' && response.status === 409;
    // 키 확인은 서버가 이유(모델 없음·요청 한도·서버 오류 등)를 고정 문장으로 돌려주므로 상태 코드와 관계없이 보여 준다.
    const keyCheck = path === '/model/cloud-key' && options?.method === 'POST';
    const detail = await errorDetail(response, modelConflict || compactionConflict ? Infinity : undefined);
    const userMessage = modelConflict
      ? detail ?? '실행 중인 질문이 끝난 뒤 모델 설정을 변경해 주세요.'
      : keyCheck || compactionConflict ? detail : undefined;
    throw new ApiError(response.status, detail, userMessage);
  }
  return response;
}

async function json<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await checkedFetch(path, options);
  return response.json() as Promise<T>;
}

function jsonBody(method: 'POST' | 'PATCH', value: unknown, signal?: AbortSignal): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value), signal };
}

function documentPath(documentId: string) {
  return `/documents/${encodeURIComponent(documentId)}`;
}

function sessionPath(sessionId: string) {
  return `/sessions/${encodeURIComponent(sessionId)}`;
}

const TEXT_LAYER_CACHE_LIMIT = 64;
const textLayerCache = new Map<string, PageTextLayer>();
const pendingTextLayers = new Map<string, {
  controller: AbortController;
  promise: Promise<PageTextLayer>;
  readers: number;
}>();

function validTextLine(line: PageTextLine) {
  return line && typeof line.text === 'string' && line.text.trim().length > 0
    && [line.x, line.y, line.w, line.h].every(value => Number.isFinite(value) && value >= 0 && value <= 1)
    && line.x < 1 && line.y < 1 && line.w > 0 && line.h > 0
    && Number.isInteger(line.angle) && Math.abs(line.angle) <= 360;
}

async function fetchTextLayer(id: string, page: number, signal: AbortSignal): Promise<PageTextLayer> {
  const layer = await json<PageTextLayer>(`${documentPath(id)}/pages/${page}/text-layer`, { signal });
  if (layer?.document_id !== id || layer.page !== page || !Array.isArray(layer.lines)
    || !Number.isFinite(layer.width) || layer.width <= 0 || !Number.isFinite(layer.height) || layer.height <= 0) {
    throw new Error('Invalid page text layer');
  }
  return { ...layer, lines: layer.lines.filter(validTextLine) };
}

async function pageTextLayer(id: string, page: number, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const key = `${id}:${page}`;
  const cached = textLayerCache.get(key);
  if (cached) {
    textLayerCache.delete(key);
    textLayerCache.set(key, cached);
    return cached;
  }

  let request = pendingTextLayers.get(key);
  if (!request) {
    const controller = new AbortController();
    const promise = fetchTextLayer(id, page, controller.signal).then(layer => {
      controller.signal.throwIfAborted();
      textLayerCache.set(key, layer);
      if (textLayerCache.size > TEXT_LAYER_CACHE_LIMIT) {
        const oldest = textLayerCache.keys().next().value;
        if (oldest !== undefined) textLayerCache.delete(oldest);
      }
      return layer;
    }).finally(() => {
      if (!controller.signal.aborted) pendingTextLayers.delete(key);
    });
    request = { controller, promise, readers: 0 };
    pendingTextLayers.set(key, request);
  }

  // 같은 지면을 기다리는 마지막 뷰어가 떠날 때만 공유 요청을 취소한다.
  request.readers++;
  if (!signal) return request.promise;
  return new Promise<PageTextLayer>((resolve, reject) => {
    const abort = () => {
      reject(signal.reason);
      request.readers--;
      if (!request.readers && pendingTextLayers.get(key) === request) {
        pendingTextLayers.delete(key);
        request.controller.abort();
      }
    };
    signal.addEventListener('abort', abort, { once: true });
    request.promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
  });
}

export const api = {
  health: (signal?: AbortSignal) => checkedFetch('/health', { signal }),
  documents: (signal?: AbortSignal) => json<DocumentsResponse>('/documents', { signal }),
  document: (id: string, signal?: AbortSignal) => json<DocumentDetail>(documentPath(id), { signal }),
  updateDocument: (id: string, patch: { title?: string; active?: boolean }) =>
    json<DocumentItem>(documentPath(id), jsonBody('PATCH', patch)),
  upload(file: File, signal?: AbortSignal) {
    const body = new FormData();
    body.append('file', file);
    return json<JobAccepted>('/documents/upload', { method: 'POST', body, signal });
  },
  async page(id: string, page: number, chunkId: string | undefined, highlight: boolean, signal: AbortSignal,
    highlightBlockIds?: string[], scale = 1.5) {
    const params = new URLSearchParams({ highlight: highlight ? '1' : '0', scale: String(scale) });
    if (chunkId) params.set('chunk_id', chunkId);
    if (highlight && highlightBlockIds !== undefined) {
      params.set('citation_focus', '1');
      highlightBlockIds.forEach((id) => params.append('highlight_block_id', id));
    }
    const response = await checkedFetch(`${documentPath(id)}/pages/${page}?${params}`, { signal });
    const image = await response.blob();
    if (image.type !== 'image/png' || image.size === 0) throw new Error('Invalid page image');
    const fraction = response.headers.get('X-ReportAnchor-Page-Focus');
    const focus = fraction === null ? null : Number(fraction);
    return { image, focus };
  },
  /** 인용한 블록 또는 청크의 원본 영역 이미지 주소. */
  regionImageUrl(id: string, page: number, chunkId: string, blockIds?: string[]) {
    const params = new URLSearchParams({ chunk_id: chunkId });
    blockIds?.forEach((id) => params.append('block_id', id));
    return `/api${documentPath(id)}/pages/${page}/region?${params}`;
  },
  pageText: (id: string, page: number, signal?: AbortSignal) =>
    json<{ document_id: string; page: number; text: string }>(`${documentPath(id)}/pages/${page}/text`, { signal }),
  pageTextLayer,
  pageLayouts: (id: string, signal: AbortSignal) => json<PageLayout[]>(`${documentPath(id)}/page-layouts`, { signal }),
  chunk: (id: string, chunkId: string, signal?: AbortSignal) =>
    json<ChunkDetail>(`${documentPath(id)}/chunks/${encodeURIComponent(chunkId)}`, { signal }),
  models(provider: Provider, baseUrl: string, signal: AbortSignal) {
    const params = new URLSearchParams({ provider });
    if (baseUrl) params.set('base_url', baseUrl);
    return json<ModelChoices>(`/models?${params}`, { signal });
  },
  modelConnections: (signal: AbortSignal) => json<ModelConnections>('/model/connections', { signal }),
  cloudKey: (key: string | null) => json<ModelConnections>('/model/cloud-key', jsonBody('POST', { api_key: key })),
  model: (settings: ModelRequest) => json<ModelConfig>('/model', jsonBody('POST', settings)),
  sessions: (signal?: AbortSignal) => json<{ sessions: Session[] }>('/sessions', { signal }),
  createSession: (request: CreateSessionRequest = {}, signal?: AbortSignal) =>
    json<Session>('/sessions', jsonBody('POST', request, signal)),
  session: (id: string, signal?: AbortSignal) => json<SessionDetails>(sessionPath(id), { signal, cache: 'no-store' }),
  updateSession: (id: string, patch: UpdateSessionRequest, signal?: AbortSignal) =>
    json<Session>(sessionPath(id), jsonBody('PATCH', patch, signal)),
  deleteSession: (id: string, signal?: AbortSignal) =>
    json<{ deleted: true; session_id: string }>(sessionPath(id), { method: 'DELETE', signal }),
  compactSession: (id: string, signal?: AbortSignal) =>
    json<CompactSessionResult>(`${sessionPath(id)}/compact`, { method: 'POST', signal }),
  query: (request: QueryRequest, signal?: AbortSignal) =>
    json<QueryAccepted>('/queries', jsonBody('POST', request, signal)),
  job: <T>(id: string, signal: AbortSignal) => json<Job<T>>(`/jobs/${encodeURIComponent(id)}`, { signal }),
};

function waitForPoll(signal: AbortSignal, delay: number) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted();
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', abort);
      resolve();
    }, delay);
    function abort() {
      window.clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener('abort', abort, { once: true });
  });
}

export async function pollJob<T>(id: string, signal: AbortSignal, onUpdate?: (job: Job<T>) => void,
  { retryOnRequestError = false } = {}) {
  if (!id) throw new Error('Missing job id');
  for (let pollNumber = 1; ; pollNumber += 1) {
    await waitForPoll(signal, pollNumber <= 5 ? 600 : 1200);
    let job: Job<T>;
    try {
      job = await api.job<T>(id, signal);
    } catch (error) {
      const transient = error instanceof ApiError ? error.status >= 500 : error instanceof TypeError;
      if (retryOnRequestError && transient && !signal.aborted) continue;
      throw error;
    }
    onUpdate?.(job);
    if (job.status === 'completed') return job;
    if (job.status !== 'queued' && job.status !== 'running') throw new JobError(job.status, job.error ?? '');
  }
}

export type UploadResult = Partial<Pick<DocumentItem, 'document_id'>>;
