import type { AnswerSegment, ClaimAtomNote, ClaimVerdict, ClaimVerdictItem, DocumentSummaryBlock, SummaryPageRow } from './contracts';

const claimLabels: Record<ClaimVerdict, string> = {
  supported: '지지', contradicted: '반박', insufficient: '근거 부족', error: '검증 오류',
};

/** T-04 원자 주장 표시 문구. */
export const atomNoteLabels: Record<ClaimAtomNote, string> = {
  same_document_consistency: '같은 문서 안의 다른 구간과 대조했습니다.',
  single_occurrence_uncorroborated: '원문 존재 확인, 교차 근거 없음',
};

export function atomNoteLabel(note?: ClaimAtomNote | null): string | null {
  return note ? atomNoteLabels[note] ?? null : null;
}

type ClaimJudgment = Pick<ClaimVerdictItem, 'verdict' | 'note'>;

export function isSingleOccurrence(claim: ClaimJudgment) {
  return claim.verdict === 'insufficient' && claim.note === 'single_occurrence_uncorroborated';
}

export function claimDisplay(claim: ClaimJudgment) {
  if (isSingleOccurrence(claim)) {
    return {
      label: '원문 기재 확인',
      note: '교차 근거 없음 · 원문에 적힌 문장이지만 다른 곳에서 함께 확인되지는 않았습니다.',
      singleOccurrence: true,
    };
  }
  return { label: claimLabels[claim.verdict], note: atomNoteLabel(claim.note), singleOccurrence: false };
}

/** 원자 주장이 둘 이상일 때만 펼쳐 보인다. 하나뿐이면 부모 문장과 같은 내용이다. */
export function visibleAtoms(item: ClaimVerdictItem) {
  return (item.atoms?.length ?? 0) > 1 ? item.atoms ?? [] : [];
}

export type SummaryBody =
  | { kind: 'pages'; rows: SummaryPageRow[] }
  | { kind: 'sentences' | 'bullets' | 'table' | 'outline'; segments: AnswerSegment[] }
  | { kind: 'excerpts' };

/**
 * T-05 본문 형태. 검증된 생성 문장이 있으면 그 문장을 형식대로 보여 주고 원문 발췌는 접는다.
 * 생성 문장이 없으면(발췌형) 기존처럼 절별 원문 발췌가 본문이다. 쪽별 보기는 쪽당 1행이다.
 */
export function summaryBody(block: DocumentSummaryBlock): SummaryBody {
  if (block.view === 'by_page' && (block.pages?.length ?? 0) > 0) return { kind: 'pages', rows: block.pages ?? [] };
  const sentences = block.sentences ?? [];
  if (sentences.length === 0) return { kind: 'excerpts' };
  return { kind: block.form ?? 'sentences', segments: sentences };
}

/** 본문 아래에 접어 둘 원문 발췌. 발췌형이면 이미 본문이므로 접지 않는다. */
export function foldedExcerpts(block: DocumentSummaryBlock) {
  return summaryBody(block).kind === 'excerpts' ? [] : (block.excerpts ?? block.sections);
}

export function excerptCount(sections: Array<{ passages: AnswerSegment[] }>): number {
  return sections.reduce((total, section) => total + section.passages.length, 0);
}

const pageStatusLabels: Record<string, string> = {
  no_extracted_text: '텍스트를 읽지 못한 쪽',
  pending_review: '검토 대기',
  unprocessed: '처리하지 못한 쪽',
};

export function pageStatusLabel(status: string): string | null {
  return pageStatusLabels[status] ?? null;
}
