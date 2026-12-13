import { Fragment, useEffect, useId, useState, type ToggleEvent } from 'react';
import { ChevronDown, ChevronUp, FileText } from 'lucide-react';
import { api, isAbort } from './api';
import { BrandMark, Dialog } from './Controls';
import { threadLabels } from './contracts';
import { claimDisplay, excerptCount, foldedExcerpts, isSingleOccurrence, pageStatusLabel, summaryBody, visibleAtoms } from './answerSummary';
import type { AnswerChoice, AnswerSegment, ChecklistVerdict, ChunkDetail, Citation, DocumentItem, EvidenceAudit, FinalReview, SourceReference, TableContext } from './contracts';

type JumpToSource = (source: SourceReference, page: number, hasHighlight?: boolean) => void;

const checklistLabels: Record<ChecklistVerdict, string> = {
  met: '✓ 충족',
  not_met: '✗ 미충족',
  undetermined: '? 미확정',
};

const fallbackAnswers = {
  complete: '답변이 완료되었습니다.',
  partial: '일부 항목을 확인했습니다.',
  insufficient: '확인할 근거를 찾지 못했습니다.',
  clarification: '질문을 조금 더 구체적으로 입력하세요.',
  unsupported: '이 요청은 지원하지 않습니다.',
  error: '질문을 처리하지 못했습니다.',
};

export function scrollOpenDisclosure({ currentTarget }: ToggleEvent<HTMLDetailsElement>) {
  if (!currentTarget.open) return;
  window.requestAnimationFrame(() => {
    if (!currentTarget.open) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    currentTarget.scrollIntoView({ block: 'nearest', behavior: reducedMotion ? 'auto' : 'smooth' });
  });
}

function ImageReadingBadge() {
  return <span className="image-reading-badge" title="이미지에서 글자를 읽은 근거예요. 원본 영역과 함께 확인해 주세요.">이미지 판독</span>;
}

export function RegionImageDialog({ citation, url, onClose, onJump }: {
  citation: Citation;
  url: string;
  onClose: () => void;
  onJump: () => void;
}) {
  const [usePreview, setUsePreview] = useState(false);
  const [failed, setFailed] = useState(false);
  return <Dialog title={`${citation.title} · p.${citation.page}`} wide onClose={onClose}>
    <div className="region-zoom">
      {failed ? <p role="status">원본 영역을 불러오지 못했습니다.</p> :
        <img src={usePreview ? url : `${url}&scale=4`} alt={`근거 ${citation.n}의 원본 영역`}
          onError={() => {
            if (usePreview) setFailed(true);
            else setUsePreview(true);
          }} />}
    </div>
    <div className="dialog-actions region-zoom-actions">
      <button type="button" className="primary-button" onClick={onJump}>원문 p.{citation.page} 이동</button>
    </div>
  </Dialog>;
}

/** 이슈 #57: 표·그림·스캔 근거는 판독 확실성과 관계없이 원본 영역 이미지를 답변 아래에 함께 보여 준다. */
function RegionImages({ citations, onJump }: {
  citations: Citation[];
  onJump: (citation: Citation, hasHighlight?: boolean) => void;
}) {
  const [failed, setFailed] = useState<Set<string>>(() => new Set());
  const [expanded, setExpanded] = useState(false);
  const [zoom, setZoom] = useState<{ citation: Citation; url: string; trigger: HTMLButtonElement }>();
  const id = useId();
  const previews = citations.filter((citation) => citation.region_image);
  if (!previews.length) return null;
  const initialCount = 4;
  const remaining = previews.length - initialCount;
  const shown = expanded ? previews : previews.slice(0, initialCount);
  return <>
    <div className="region-images" id={id} role="group" aria-label="원본 영역">
      {shown.map((citation) => {
        const url = api.regionImageUrl(citation.document_id, citation.page, citation.chunk_id, citation.highlight_block_ids);
        const failedToLoad = failed.has(url);
        return <figure key={citation.n} className="region-image">
          {!failedToLoad && <button type="button" className="region-image-preview" aria-haspopup="dialog"
            onClick={(event) => setZoom({ citation, url, trigger: event.currentTarget })}
            aria-label={`근거 ${citation.n}, ${citation.title} p.${citation.page} 원본 영역 확대`}>
            <img src={url} loading="lazy" alt={`근거 ${citation.n}의 원본 영역 (p.${citation.page})`}
              onError={() => setFailed((prev) => new Set(prev).add(url))} />
          </button>}
          <figcaption>
            [{citation.n}]{' '}{failedToLoad
              ? <button type="button" className="page-link" onClick={() => onJump(citation, false)}
                aria-label={`근거 ${citation.n}, ${citation.title} p.${citation.page} 원본 보기`}>p.{citation.page} 원본 보기</button>
              : `p.${citation.page}`}
            {citation.image_reading && <ImageReadingBadge />}
          </figcaption>
        </figure>;
      })}
    </div>
    {remaining > 0 && <button type="button" className="text-button region-images-toggle" aria-controls={id}
      aria-expanded={expanded} onClick={() => setExpanded((prev) => !prev)}>
      {expanded ? '접기' : `더 보기 (${remaining})`}
    </button>}
    {zoom && <RegionImageDialog citation={zoom.citation} url={zoom.url}
      onClose={() => {
        setZoom(undefined);
        requestAnimationFrame(() => zoom.trigger.focus());
      }}
      onJump={() => {
        setZoom(undefined);
        onJump(zoom.citation);
      }} />}
  </>;
}

function citationSource(citation: Citation): SourceReference {
  return {
    document_id: citation.document_id,
    document_version: citation.document_version,
    document_title: citation.title,
    chunk_id: citation.chunk_id,
    block_only: citation.block_only,
    page: citation.page,
    quote: citation.quote,
    highlight_block_ids: citation.highlight_block_ids,
  };
}

function sourcePages(source: SourceReference, includeExpanded = false) {
  const spans = includeExpanded ? [...(source.source_refs ?? []), ...(source.expanded_source_refs ?? [])] : source.source_refs ?? [];
  const pages = [source.page ?? source.pdf_page, ...(source.pages ?? []), ...spans.map((span) => span.page ?? span.pdf_page)];
  if (includeExpanded) pages.push(...(source.expanded_pages ?? []));
  return [...new Set(pages.filter((page): page is number => typeof page === 'number' && Number.isInteger(page) && page > 0))];
}

function sourceKey(source: SourceReference) {
  return `${source.document_id}:${source.document_version ?? ''}:${source.chunk_id}`;
}

function EvidenceDetails({ audit, onJump, expanded }: { audit: EvidenceAudit; onJump: JumpToSource; expanded: boolean }) {
  return <details className="answer-disclosure evidence-audit" open={expanded || undefined} onToggle={scrollOpenDisclosure}>
    <summary>검색 근거 상세 보기</summary>
    <div className="evidence-audit-lists">
      <section>
        <h2>검색 후보 {audit.candidates.length}건</h2>
        {audit.search_status === null && <p>이 답변에서 검색을 실행하지 않았어요.</p>}
        {audit.search_status === 'error' && <p>검색을 완료하지 못했어요.</p>}
        {audit.search_status === 'partial' && <p>일부 검색만 완료했어요.</p>}
        {audit.search_status === 'success' && !audit.candidates.length && <p>검색된 후보가 없어요.</p>}
        <ul>
          {audit.candidates.map((candidate) => <li key={`${candidate.group ?? ''}:${candidate.rank}:${candidate.chunk_id}`}>
            <span>{candidate.group && `${candidate.group} · `}{candidate.rank}위 · {candidate.title}</span>
            <div className="evidence-pages">{candidate.pages.map((page) => <button key={page} type="button"
              className="page-link meta" aria-label={`검색 후보 ${candidate.title} p.${page} 이동`}
              onClick={() => onJump({ ...candidate, document_title: candidate.title }, page)}>p.{page}</button>)}</div>
          </li>)}
        </ul>
      </section>
      <section>
        <h2>최종 인용 {audit.citations.length}건</h2>
        {!audit.citations.length && <p>답변에 사용된 인용이 없어요.</p>}
        <ul>
          {audit.citations.map((citation) => <li key={citation.n}>
            <span>[{citation.n}] {citation.title}</span>
            <button type="button" className="page-link meta" aria-label={`최종 인용 ${citation.title} p.${citation.page} 이동`}
              onClick={() => onJump(citationSource(citation), citation.page)}>p.{citation.page}</button>
          </li>)}
        </ul>
      </section>
    </div>
  </details>;
}

export function TableDetails({ table }: { table?: TableContext | null }) {
  if (!table?.table_title && !table?.row_headers?.length && !table?.column_headers?.length && !table?.unit) return null;
  return <dl className="table-context">
    {table.table_title && <><dt>표</dt><dd>{table.table_title}</dd></>}
    {table.row_headers?.length ? <><dt>행</dt><dd>{table.row_headers.join(' · ')}</dd></> : null}
    {table.column_headers?.length ? <><dt>열</dt><dd>{table.column_headers.join(' · ')}</dd></> : null}
    {table.unit && <><dt>단위</dt><dd>{table.unit}</dd></>}
  </dl>;
}

function SourceText({ source, tableOnly = false }: { source: SourceReference; tableOnly?: boolean }) {
  const [chunk, setChunk] = useState<ChunkDetail>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (source.block_only) return;
    const controller = new AbortController();
    api.chunk(source.document_id, source.chunk_id, controller.signal).then((result) => {
      if (controller.signal.aborted) return;
      if (result.document_version && source.document_version && result.document_version !== source.document_version) setFailed(true);
      else setChunk(result);
    }).catch((error: unknown) => { if (!isAbort(error) && !controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [source.document_id, source.chunk_id, source.document_version, source.block_only]);

  const table = <TableDetails table={source.table_context ?? chunk?.table_context} />;
  if (tableOnly) return table;
  const spans = [
    ...(chunk?.source_refs ?? source.source_refs ?? []), ...(chunk?.expanded_source_refs ?? source.expanded_source_refs ?? []),
  ];
  const quote = chunk?.context_text || chunk?.raw_content || chunk?.text || chunk?.quote || source.quote?.trim() ||
    spans.map((span) => span.text).filter(Boolean).join('\n') || source.excerpt?.trim();
  return <div className="source-text">
    {table}
    {quote ? <blockquote className="original-text">{quote}</blockquote> :
      <p role="status">{failed ? '원문을 불러오지 못했습니다.' : chunk ? '표시할 원문 텍스트가 없습니다.' : '불러오는 중…'}</p>}
  </div>;
}

function SourceRow({ source, title, onJump }: {
  source: SourceReference;
  title: string | undefined;
  onJump: (source: SourceReference, page: number, hasHighlight?: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const pages = sourcePages(source, true);
  const primaryPages = sourcePages(source);
  const titleText = title ?? '원문 구간';
  return <li className="source-detail">
    <div className="source-detail-row">
      <button type="button" className="source-disclosure" aria-expanded={open} aria-controls={id}
        onClick={() => setOpen(!open)}>
        <FileText size={15} aria-hidden="true" /><span className="truncate">{titleText}</span>
        {open ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
      </button>
      <div className="source-detail-pages">
        {pages.map((page) => <button type="button" key={page} className="page-link meta"
          aria-label={`${titleText} ${page}쪽으로 이동`} onClick={() => onJump(source, page, primaryPages.includes(page))}>p.{page}</button>)}
      </div>
    </div>
    <div id={id} hidden={!open}>{open && <SourceText source={source} />}</div>
  </li>;
}

function LegacyAnswer({ review, documents, onJump }: {
  review: FinalReview;
  documents: DocumentItem[];
  onJump: JumpToSource;
}) {
  const generalChat = review.route === 'general_chat';
  const summary = (review.thread_status === 'error' ? review.error_message?.trim() : undefined) || review.summary_text?.trim();
  const showClaims = !generalChat && (review.thread_status === 'complete' || review.thread_status === 'partial')
    && review.verified_claims.length > 0;
  const sources = generalChat ? [] : [...new Map(review.sources.map((source) => [sourceKey(source), source])).values()];

  return <>
    <div className="answer-bubble">
      {!summary && showClaims ? <ul className="answer-claims">
        {review.verified_claims.map((claim) => <li key={claim.claim_id}>{claim.claim_text}</li>)}
      </ul> : <p className="answer-text">{summary || fallbackAnswers[review.thread_status]}</p>}
    </div>
    {!generalChat && review.evidence_incomplete && <p className="evidence-notice">
      {review.evidence_notice?.trim() || '일부 자료에서 근거를 확인하지 못했습니다.'}
    </p>}
    {!generalChat && review.unconfirmed_items.length > 0 && <p className="evidence-notice">
      일부 항목은 문서에서 충분한 근거를 확인하지 못해 제외했습니다.
    </p>}
    {sources.length > 0 && <details className="answer-disclosure" onToggle={scrollOpenDisclosure}>
      <summary>참고 근거 {sources.length}건</summary>
      <ul className="source-list">
        {sources.map((source) => <SourceRow key={sourceKey(source)} source={source}
          title={documents.find((item) => item.document_id === source.document_id)?.title ?? source.document_title}
          onJump={onJump} />)}
      </ul>
    </details>}
  </>;
}

export function AnswerBubble({ review, documents, onJump, onChoose, showEvidenceAudit }: {
  review: FinalReview;
  documents: DocumentItem[];
  onJump: JumpToSource;
  onChoose?: (choice: AnswerChoice) => void;
  showEvidenceAudit: boolean;
}) {
  const generalChat = review.route === 'general_chat';
  const answer = review.answer;
  const onlySingleOccurrences = review.thread_status === 'insufficient' && answer && answer.blocks.length > 0 &&
    answer.blocks.every((block) => block.type === 'claim_verdicts' && block.items.length > 0 && block.items.every(isSingleOccurrence));
  const [citationsViewed, setCitationsViewed] = useState(false);
  const citations = generalChat ? [] : answer?.citations ?? [];
  const fallbackNotice = !generalChat ? answer?.notices.find((notice) => notice.code === 'dense_fallback') : undefined;
  const visibleNotices = !generalChat && answer ? answer.notices.filter((notice) => notice.code !== 'dense_fallback') : [];
  const citationsByNumber = new Map(citations.map((citation) => [citation.n, citation]));
  const jump = (citation: Citation, hasHighlight?: boolean) => onJump(citationSource(citation), citation.page, hasHighlight);

  function renderCitations(numbers: number[]) {
    return numbers.map((number) => {
      const citation = citationsByNumber.get(number);
      if (!citation) return null;
      return <sup className="inline-citation" key={number}>
        <button type="button" className="cite-pill" aria-label={`근거 ${number}, p.${citation.page}`}
          onClick={() => jump(citation)}>[{number}]</button>
      </sup>;
    });
  }

  function renderSegments(segments: AnswerSegment[]) {
    return segments.map((segment, index) => <Fragment key={index}>
      {index > 0 && ' '}{segment.text}{renderCitations(segment.cite)}
    </Fragment>);
  }

  function renderSummarySections(sections: Array<{ heading: string; passages: AnswerSegment[] }>) {
    return sections.map((section, sectionIndex) => <div key={sectionIndex}>
      <h4>{section.heading}</h4>
      <ul className="answer-checklist">{section.passages.map((passage, passageIndex) =>
        <li className="answer-text" key={passageIndex}>{renderSegments([passage])}</li>)}</ul>
    </div>);
  }

  return <div className="answer">
    {!generalChat && <div className="answer-header">
      <BrandMark /><span className="speaker">앵커</span>
      {review.thread_status !== 'complete' && !onlySingleOccurrences && <span className={`thread-status status-${review.thread_status}`} role="status">
        {threadLabels[review.thread_status]}
      </span>}
    </div>}
    {!generalChat && review.scope_notice && <p className="scope-notice" role="note">{review.scope_notice}</p>}
    {answer ? <>
      <div className="answer-bubble">
        {answer.blocks.map((block, index) => {
          switch (block.type) {
            case 'paragraph':
              return <p className="answer-text" key={index}>{renderSegments(block.segments)}</p>;
            case 'checklist':
              return <div key={index}>
                {block.summary && <p className="answer-text">{block.summary}</p>}
                <ul className="answer-checklist">
                  {block.items.map((item, itemIndex) => <li key={itemIndex}>
                    <p className="answer-text">
                      <span className="checklist-verdict">{checklistLabels[item.verdict]}</span>
                      {' '}{item.label}{renderCitations(item.cite)}
                    </p>
                    {item.detail && <p className="checklist-detail">{item.detail}</p>}
                  </li>)}
                </ul>
              </div>;
            case 'comparison':
              return <div key={index}>
                <p className="answer-text">{renderSegments(block.sentence)}</p>
                {block.formula && !generalChat && <details className="answer-disclosure" onToggle={scrollOpenDisclosure}>
                  <summary>계산식 보기</summary>
                  <div className="answer-formula">
                    <p>{block.formula.display}</p>
                    {block.formula.detail && <p>{block.formula.detail}</p>}
                    {block.formula.baseline_note && <p>{block.formula.baseline_note}</p>}
                  </div>
                </details>}
              </div>;
            case 'claim_verdicts':
              return <ul className="answer-checklist" key={index}>
                {block.items.map((item, itemIndex) => {
                  const display = claimDisplay(item);
                  const atoms = visibleAtoms(item);
                  return <li key={itemIndex}>
                    <p className="answer-text">
                      <span className="checklist-verdict" data-single-occurrence={display.singleOccurrence || undefined}>
                        {display.label}
                      </span>
                      {' '}{item.statement}{renderCitations(item.cite)}
                    </p>
                    <p className="checklist-detail">{display.singleOccurrence ? display.note : item.detail}
                      {item.confirmed_label && <span className="claim-count"> · {item.confirmed_label}</span>}
                    </p>
                    {!display.singleOccurrence && display.note && <p className="checklist-detail claim-note">{display.note}</p>}
                    {atoms.length > 0 && <ul className="claim-atoms">
                      {atoms.map((atom, atomIndex) => {
                        const atomDisplay = claimDisplay(atom);
                        return <li key={atomIndex}>
                          <span className={`claim-atom-verdict verdict-${atom.verdict}`}
                            data-single-occurrence={atomDisplay.singleOccurrence || undefined}>
                            {atomDisplay.label}
                          </span>
                          {' '}{atom.text}{renderCitations(atom.cite)}
                          {atomDisplay.note && <span className="claim-note"> · {atomDisplay.note}</span>}
                        </li>;
                      })}
                    </ul>}
                  </li>;
                })}
              </ul>;
            case 'document_summary':
              return <section key={index} className="answer-document-summary">
                <h3>{block.title}</h3>
                <p className="evidence-notice">
                  {block.page_count === null ? `읽을 수 있었던 ${block.examined_count}쪽 확인` : `전체 ${block.page_count}쪽 중 ${block.examined_count}쪽 원문 확인`}
                </p>
                {block.unavailable_pages.length > 0 && <p className="evidence-notice">텍스트를 읽지 못한 쪽 {block.unavailable_pages.join(', ')}</p>}
                {block.pending_pages.length > 0 && <p className="evidence-notice">검토 대기 쪽 {block.pending_pages.join(', ')}</p>}
                {block.notice && <p className="evidence-notice">{block.notice}</p>}
                {(() => {
                  const body = summaryBody(block);
                  const folded = foldedExcerpts(block);
                  return <>
                    {body.kind === 'excerpts' && block.sections.length === 0 &&
                      <p className="answer-text">요약에 인용할 원문을 확인하지 못했어요.</p>}
                    {body.kind === 'excerpts' && renderSummarySections(block.sections)}
                    {body.kind === 'sentences' && <p className="answer-text">{renderSegments(body.segments)}</p>}
                    {(body.kind === 'bullets' || body.kind === 'outline') && <ul className="answer-checklist">
                      {body.segments.map((segment, segmentIndex) =>
                        <li className="answer-text" key={segmentIndex}>{renderSegments([segment])}</li>)}
                    </ul>}
                    {body.kind === 'table' && <table className="summary-table">
                      <thead><tr><th scope="col">번호</th><th scope="col">내용</th></tr></thead>
                      <tbody>{body.segments.map((segment, segmentIndex) => <tr key={segmentIndex}>
                        <td>{segmentIndex + 1}</td><td>{renderSegments([segment])}</td>
                      </tr>)}</tbody>
                    </table>}
                    {body.kind === 'pages' && <table className="summary-table">
                      <thead><tr><th scope="col">쪽</th><th scope="col">내용</th></tr></thead>
                      <tbody>{body.rows.map((row) => <tr key={row.page}>
                        <td>p.{row.page}</td>
                        <td>{row.segments.length > 0 ? renderSegments(row.segments)
                          : <span className="evidence-notice">{pageStatusLabel(row.status) ?? '인용할 원문 없음'}</span>}</td>
                      </tr>)}</tbody>
                    </table>}
                    {folded.length > 0 && <details className="answer-disclosure summary-excerpts" onToggle={scrollOpenDisclosure}>
                      <summary>원문 발췌 {excerptCount(folded)}건 보기</summary>
                      {renderSummarySections(folded)}
                    </details>}
                  </>;
                })()}
              </section>;
          }
        })}
      </div>
      {!generalChat && (answer.choices?.length ?? 0) > 0 && <div className="answer-choices" role="group" aria-label="비교 항목 선택">
        {answer.choices?.map((choice) => <button type="button" className="tonal-button" key={`${choice.choice}:${choice.baseline_year ?? ''}`}
          disabled={!onChoose} onClick={() => onChoose?.(choice)}>{choice.label}</button>)}
      </div>}
      {visibleNotices.map((notice) => <p key={notice.code} className="evidence-notice">{notice.text}</p>)}
      {!generalChat && <RegionImages citations={citations} onJump={jump} />}
      {citations.length > 0 && <details className="answer-disclosure"
        onToggle={(event) => {
          if (event.currentTarget.open) setCitationsViewed(true);
          scrollOpenDisclosure(event);
        }}>
        <summary>참고 근거 {citations.length}건</summary>
        <ul className="citation-list">
          {citations.map((citation) => <li key={citation.n}>
            <div className="citation-heading">
              <span>[{citation.n}] {citation.title} · p.{citation.page}{citation.image_reading && <ImageReadingBadge />}</span>
              <button type="button" className="text-button" onClick={() => jump(citation)}
                aria-label={`근거 ${citation.n}, ${citation.title} p.${citation.page} 이동`}>이동</button>
            </div>
            {citationsViewed && citation.region_image && !citation.block_only &&
              <SourceText key={sourceKey(citation)} source={citationSource(citation)} tableOnly />}
            {citation.quote && <blockquote className="original-text">{citation.quote}</blockquote>}
          </li>)}
        </ul>
      </details>}
    </> : <LegacyAnswer review={review} documents={documents} onJump={onJump} />}
    {(showEvidenceAudit || review.route === 'evidence_audit') && review.evidence_audit &&
      <EvidenceDetails audit={review.evidence_audit} onJump={onJump} expanded={review.route === 'evidence_audit'} />}
    {fallbackNotice && <div className="answer-indicators">
      <span className="fallback-dot-wrap" tabIndex={0} role="note" aria-label={fallbackNotice.text}>
        <span className="fallback-dot" aria-hidden="true" />
        <span className="fallback-dot-tooltip" role="tooltip">{fallbackNotice.text}</span>
      </span>
    </div>}
  </div>;
}
