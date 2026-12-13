export interface ChunkGraphProps {
  open: boolean;
  onClose: () => void;
  documentIds: string[];
  sessionId?: string | null;
  onJumpToSource: (docId: string, page: number, chunkId?: string) => void;
}

export interface Point {
  x: number;
  y: number;
}

export interface Topic extends Point {
  id: string;
  label: string;
  count: number;
}

export interface Chunk extends Point {
  id: string;
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  section: string;
  page: number;
  kind: string;
  label: string;
  snippet: string;
  cluster_id: string;
  region_image_url?: string;
  bbox?: number[];
}

export const relations = { related: '관련', contrast: '대조', influence: '영향' };
export type Relation = keyof typeof relations;

export interface Edge {
  source: string;
  target: string;
  type: Relation;
  weight: number;
  directed: boolean;
  reason: string;
  contrast_details?: { subject: string; left: string[]; right: string[]; metric?: string; unit?: string };
}

export interface Graph {
  nodes: Chunk[];
  clusters: Topic[];
  edges: Edge[];
}
