import { claimDisplay } from './answerSummary';
import type { FinalReview } from './contracts';
import type { Turn } from './ReviewPanel';

export function reviewText(review: FinalReview) {
  return review.answer?.blocks.map((block) => {
    if (block.type === 'checklist') return [block.summary, ...block.items.map((item) => item.label)].join('\n');
    if (block.type === 'claim_verdicts') return block.items.map((item) => `${item.statement} (${claimDisplay(item).label})`).join('\n');
    if (block.type === 'document_summary') return [
      block.title,
      ...(block.notice ? [block.notice] : []),
      ...(block.sentences ?? []).map((segment) => segment.text),
      ...(block.pages ?? []).map((row) => `${row.page}쪽: ${row.segments.map((segment) => segment.text).join(' ')
        || '확인한 원문 없음'}`),
      ...(block.sentences?.length ? [] : block.sections.flatMap((section) =>
        [section.heading, ...section.passages.map((passage) => passage.text)])),
    ].join('\n');
    const segments = block.type === 'paragraph' ? block.segments : block.sentence;
    return segments.map((segment) => segment.text.trim()).filter(Boolean).join(' ');
  }).filter((text) => text.trim()).join('\n\n') || review.summary_text || '';
}

export function buildConversationExport(turns: Turn[], exportedAt: string) {
  return {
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
        answer_text: turn.answerText ?? (turn.review ? reviewText(turn.review) : null),
        result: turn.review ?? null,
        error: turn.error ?? turn.review?.error_message ?? null,
        notice: turn.notice ?? null,
      };
    }),
  };
}
