import type { Graph } from './types';

const path = '/api/plugins/chunk-graph';

export async function fetchChunkGraphStatus(): Promise<{ enabled: boolean }> {
  try {
    const response = await fetch(path + '/status', { cache: 'no-store' });
    if (!response.ok) return { enabled: false };
    const status = await response.json();
    return { enabled: status.enabled === true };
  } catch {
    return { enabled: false };
  }
}

export async function fetchChunkGraph(documentIds: string[], sessionId: string | null | undefined,
  signal: AbortSignal): Promise<Graph> {
  if (!documentIds.length) return { nodes: [], clusters: [], edges: [] };
  const params = new URLSearchParams({ doc_ids: documentIds.join(',') });
  if (sessionId) params.set('session_id', sessionId);
  const response = await fetch(path + '?' + params, { signal, cache: 'no-store' });
  if (!response.ok) throw new Error('관계 지도를 불러오지 못했습니다.');
  return response.json();
}
