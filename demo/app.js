const $ = id => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
let library, info, activeDocument, response, selectedSource, currentTab = 'pdf';
let lastQaAnswer;
const conversationTurns = [];
let selectedIds = new Set(), busy = false, uploadBusy = false, editingDocument;
const routeNames = {qa:'질의·검증', workflow:'질의·검증', comparison:'정량 비교',
  claim_verification:'주장 검증', criteria_review:'기준 검토', summary:'문서 요약', search:'검색만',
  evidence_audit:'직전 근거 조회', clarification:'추가 확인', chat:'대화', history:'대화 기록'};
let documentVersion = 0, currentPage = 1, pageSheets = [], highlightPages = new Map();
let pendingScrollFrame;
let reviewDocument, currentReview, reviewOffset = 0, reviewImageReady = false, reviewRequest = 0;
let reviewFocus = new Map(), reviewDrag;
const pageObserver = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (!isIntersecting || !target.isConnected) continue;
    target.querySelector('img').src = target.dataset.preview;
    pageObserver.unobserve(target);
  }
}, {root:$('viewer-scroll'), rootMargin:'450px 0px'});

function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function icon(name) {
  const svg = document.createElementNS(SVG, 'svg');
  const use = document.createElementNS(SVG, 'use');
  use.setAttribute('href', '#i-' + name); svg.append(use); svg.setAttribute('aria-hidden', 'true');
  return svg;
}
async function jsonFetch(path, options) {
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || '요청을 처리하지 못했습니다.');
  return data;
}
function post(path, body) {
  return jsonFetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
}
function notice(message, error = false) {
  $('notice').textContent = message; $('notice').classList.toggle('error', error); $('notice').hidden = !message;
}
function syncControls() {
  const blocked = busy || uploadBusy;
  $('search-button').disabled = blocked || !library;
  $('export').disabled = blocked || !conversationTurns.length;
  $('export-result').disabled = blocked || !response;
  $('upload-button').disabled = blocked || !library?.upload.enabled;
  $('reset').disabled = blocked;
  $('top-k').disabled = blocked;
  $('model-apply').disabled = blocked;
  $('select-all').disabled = blocked;
  document.querySelectorAll('.document-row button, .document-row input, .sample').forEach(n => n.disabled = blocked);
  document.querySelectorAll('.comparison-choice').forEach(button => {
    button.disabled = blocked || !selectedIds.has(button.dataset.documentKey);
  });
  $('scope-caption').textContent = selectedIds.size ? `${selectedIds.size}개 자료를 검색 범위로 선택했어요.` : '검색할 자료의 체크박스를 선택하세요.';
  $('chat-scope').textContent = selectedIds.size ? `문서 질문은 선택한 자료 ${selectedIds.size}개에서 확인해요.` : '대화할 수 있어요. 문서 질문은 자료를 선택해 주세요.';
  $('composer-hint').textContent = lastQaAnswer || conversationTurns.some(turn => turn.result?.comparison_memory)
    ? '후속 질문이나 직전 근거를 물어보세요.'
    : '질문에 맞는 기능을 자동으로 선택해요.';
}
function clearConversation() {
  lastQaAnswer = undefined;
  conversationTurns.length = 0;
  response = undefined; $('chat-log').replaceChildren(); $('chat-intro').hidden = false;
  selectedSource = undefined; $('source-context-header').hidden = true; setHighlights([]);
  $('source-text').textContent = '오른쪽에서 질문을 실행하고 근거를 선택하세요.';
  $('source-blocks').replaceChildren();
  if (info) renderMetadata(null);
  $('raw-json').textContent = '질문을 실행하면 표시됩니다.'; notice(''); syncControls();
}
function renderDocuments() {
  const filter = $('document-filter').value.trim().toLocaleLowerCase();
  const active = library.documents.filter(d => d.active);
  $('document-count').textContent = active.length;
  $('document-list').replaceChildren(); $('archived-list').replaceChildren();
  active.filter(d => d.title.toLocaleLowerCase().includes(filter)).forEach(doc => {
    const row = element('div', undefined, 'document-row');
    row.classList.toggle('active', doc.id === activeDocument);
    const check = element('input'); check.type = 'checkbox'; check.checked = selectedIds.has(doc.id);
    check.setAttribute('aria-label', `${doc.title} 검색 범위에 포함`);
    check.addEventListener('change', () => {
      check.checked ? selectedIds.add(doc.id) : selectedIds.delete(doc.id);
      setHighlights([]); syncControls();
    });
    const open = element('button', undefined, 'document-open'); open.type = 'button'; open.title = doc.title;
    const copy = element('span', undefined, 'document-copy');
    copy.append(element('strong', doc.title), element('small', `${doc.page_count}쪽 · ${doc.chunk_count}개 청크`));
    open.append(icon('file'), copy);
    open.addEventListener('click', () => { showDocument(doc.id); closeLibrary(); });
    const manage = element('button', '⋯', 'document-manage'); manage.title = '자료 관리'; manage.setAttribute('aria-label', doc.title + ' 관리');
    manage.addEventListener('click', () => {
      editingDocument = doc.id; $('document-name').value = doc.title;
      $('document-dialog').querySelector('.manage-description').textContent = '이름을 바꿔도 문서 ID와 원문은 유지됩니다.';
      $('review-extractions').hidden = !doc.review_chunks;
      $('document-dialog').showModal();
    });
    row.append(check, open, manage); $('document-list').append(row);
  });
  const archived = library.documents.filter(d => !d.active);
  $('archive-count').textContent = archived.length;
  archived.forEach(doc => {
    const row = element('div', undefined, 'document-row');
    const copy = element('span', undefined, 'document-copy'); copy.append(element('strong', doc.title), element('small', `${doc.page_count}쪽`));
    const restore = element('button', '복원', 'restore-button');
    restore.setAttribute('aria-label', doc.title + ' 복원');
    restore.addEventListener('click', async () => {
      try { await post('/api/documents/update', {document_id:doc.id, active:true}); await refreshLibrary(doc.id); }
      catch (error) { notice(error.message, true); }
    });
    row.append(copy, restore); $('archived-list').append(row);
  });
  $('library-empty').hidden = active.length > 0;
  if (active.length && !$('document-list').children.length) $('document-list').append(element('p', '이름과 일치하는 자료가 없어요.', 'scope-caption'));
  $('library-footer-title').textContent = active.length ? '자료함 준비 완료' : 'PDF를 추가해보세요';
  $('library-footer-detail').textContent = `${active.length}개 자료 · ${active.reduce((n,d) => n + d.page_count,0)}쪽 · 로컬 저장`;
  syncControls();
}
function renderModel() {
  const generation = library.generation;
  $('model-summary').textContent = generation.enabled ? generation.model : '검색 전용';
  if (document.activeElement !== $('model-input')) $('model-input').value = generation.model || '';
  $('provider').value = generation.provider || 'local';
  $('runtime-label').textContent = generation.test_response ? 'TEST · MOCK MODEL'
    : generation.enabled && generation.provider === 'cloud' ? 'OLLAMA CLOUD' : 'LOCAL WORKSPACE';
  $('runtime-badge').classList.toggle('cloud', generation.provider === 'cloud' || generation.test_response);
  $('model-state').textContent = generation.enabled ? generation.data_handling : '모델 없이 자료 업로드·검색·원문 확인을 사용할 수 있어요.';
  if (!library.upload.enabled) $('upload-state').textContent = 'PDF 업로드에는 PyMuPDF 환경이 필요합니다.';
  $('upload-state').hidden = library.upload.enabled && !uploadBusy;
}
async function refreshLibrary(selectNew) {
  library = await jsonFetch('/api/documents');
  const active = library.documents.filter(d => d.active);
  selectedIds = new Set([...selectedIds].filter(id => active.some(d => d.id === id)));
  if (selectNew && active.some(d => d.id === selectNew)) selectedIds = new Set([selectNew]);
  if (!selectedIds.size && active.length && !activeDocument) selectedIds.add(active[0].id);
  const next = selectNew || (active.some(d => d.id === activeDocument) ? activeDocument : active[0]?.id);
  renderDocuments(); renderModel();
  if (next) await showDocument(next);
  else {
    activeDocument = undefined; info = undefined; selectedSource = undefined; documentVersion++;
    resetPdfPages();
    $('active-document-title').textContent = '자료를 선택하세요'; $('viewer-empty').hidden = false;
    $('pdf-status').hidden = true; $('source-context-header').hidden = true;
    syncPageControls(1);
  }
}
async function showDocument(id, source = null, highlights = []) {
  const version = ++documentVersion;
  try {
    const data = await jsonFetch('/api/info?' + new URLSearchParams({document_id:id}));
    if (version !== documentVersion) return;
    const sameDocument = id === activeDocument && info?.version === data.version;
    activeDocument = id; info = data; selectedSource = source;
    $('active-document-title').textContent = data.title;
    $('viewer-empty').hidden = true; $('source-context-header').hidden = !source || currentTab !== 'pdf';
    $('source-title').textContent = source?.title || data.title;
    $('source-page').textContent = source ? '근거 · p.' + source.pages.join(', ') : '';
    if (!sameDocument) buildPdfPages();
    setHighlights(highlights);
    $('source-text').textContent = source?.context_text || '오른쪽에서 질문을 실행하고 근거를 선택하세요.';
    $('source-blocks').replaceChildren();
    (source?.context_source_spans || []).forEach((span, i) => {
      const detail = element('details');
      detail.append(element('summary', `${i + 1}. ${span.block_id} · 문자 ${span.start_char}–${span.end_char}`), element('pre', span.text));
      $('source-blocks').append(detail);
    });
    renderMetadata(source); renderDocuments();
    const best = highlights[0]?.locator;
    const targetPage = best?.pdf_page || source?.pages[0] || (sameDocument ? currentPage : 1);
    if (!sameDocument || source) navigatePage(targetPage, best ? boxPosition(best)?.top : undefined);
    else syncPageControls(targetPage);
  } catch (error) { notice(error.message, true); }
}
function renderMetadata(source) {
  $('metadata').replaceChildren();
  const fields = [['자료', info.title], ['문서 ID', info.document_id], ['문서 버전 · SHA-256', info.version],
    ['페이지 / 청크 / 블록', `${info.page_count} / ${info.chunk_count} / ${info.block_count}`],
    ['추출 상태', info.extractor === 'nw-vlm-pipeline'
      ? 'PyMuPDF·Docling·OCR/VLM 통합 추출 · OCR·VLM 결과는 미검증' : 'PyMuPDF native text · 표 구조·OCR 정확도 미검증']];
  if (source) {
    fields.push(['검색 청크', source.chunk_id], ['추출 검증 상태', source.verification_status]);
    if (source.human_review) fields.push(['추출 검토', '원문 대조 승인 완료']);
    if (source.review_required) fields.push(['추출 검토', 'OCR·VLM으로 읽은 값이 포함됨 · 원문 이미지와 대조 필요']);
    if (typeof source.score === 'number') fields.push(['검색 점수', `${source.score.toFixed(4)} · 관련성 점수이며 확률이 아님`],
      ['원문 연결', `참조 블록 ${source.source_spans.length}개 · 복원 일치`]);
  }
  fields.forEach(([key,value]) => $('metadata').append(element('dt', key), element('dd', String(value))));
}
function resetPdfPages() {
  pageObserver.disconnect();
  pageSheets = []; highlightPages = new Map();
  $('pdf-pages').replaceChildren();
}
function buildPdfPages() {
  resetPdfPages();
  const layouts = info.page_layouts || [];
  $('pdf-status').hidden = layouts.length > 0;
  $('pdf-status').textContent = info.pdf_available ? '새 PDF 뷰어를 사용하려면 데모 서버를 다시 시작하세요.'
    : 'PDF 미연결 · 추출 텍스트에서 원문을 확인하세요.';
  pageSheets = layouts.map(({width, height}, i) => {
    const page = i + 1;
    const sheet = element('div', undefined, 'pdf-sheet');
    sheet.dataset.page = page;
    sheet.dataset.preview = '/api/preview?' + new URLSearchParams({document_id:activeDocument, page});
    sheet.style.aspectRatio = width + ' / ' + height;
    const image = element('img');
    image.alt = 'PDF ' + page + '쪽'; image.decoding = 'async'; image.hidden = true;
    const placeholder = element('span', page + '쪽 불러오는 중…', 'pdf-placeholder');
    const layer = element('div', undefined, 'pdf-highlights');
    layer.setAttribute('aria-hidden', 'true');
    image.addEventListener('load', () => {
      image.hidden = false; placeholder.hidden = true;
      if (sheet.isConnected && page === currentPage) syncPageControls(page);
    });
    image.addEventListener('error', () => { placeholder.textContent = page + '쪽을 표시하지 못했어요.'; });
    sheet.append(image, placeholder, layer);
    pageObserver.observe(sheet);
    return sheet;
  });
  $('pdf-pages').replaceChildren(...pageSheets);
}
function syncPageControls(page) {
  currentPage = page;
  const available = Boolean(pageSheets.length);
  $('page-select').max = pageSheets.length || 1;
  if (document.activeElement !== $('page-select')) $('page-select').value = page;
  $('page-select').disabled = !available;
  $('previous-page').disabled = !available || page <= 1;
  $('next-page').disabled = !available || page >= pageSheets.length;
  $('page-caption').textContent = info ? 'p.' + page + ' / ' + info.page_count : '자료 미선택';
  $('zoom').disabled = currentTab !== 'pdf' || pageSheets[page - 1]?.querySelector('img').hidden !== false;
}
function syncScrolledPage() {
  pendingScrollFrame = undefined;
  if (currentTab !== 'pdf' || !pageSheets.length) return;
  const scroller = $('viewer-scroll');
  const reference = scroller.scrollTop + Math.min(100, scroller.clientHeight / 4);
  let low = 0, high = pageSheets.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    const sheet = pageSheets[middle];
    if (sheet.offsetTop + sheet.offsetHeight < reference) low = middle + 1;
    else high = middle;
  }
  if (scroller.scrollTop > 0 && scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 2) {
    low = pageSheets.length - 1;
  }
  syncPageControls(low + 1);
}
function boxPosition(locator) {
  const layout = info?.page_layouts?.[locator.pdf_page - 1];
  if (!layout || locator.coordinate_space !== 'pymupdf_unrotated_page' || locator.units !== 'pt') return;
  const [x0,y0,x1,y1] = locator.bbox;
  const [a,b,c,d,e,f] = layout.transform;
  const xs = [x0*a+y0*c+e, x0*a+y1*c+e, x1*a+y0*c+e, x1*a+y1*c+e];
  const ys = [x0*b+y0*d+f, x0*b+y1*d+f, x1*b+y0*d+f, x1*b+y1*d+f];
  const left = Math.max(0, Math.min(...xs) / layout.width);
  const right = Math.min(1, Math.max(...xs) / layout.width);
  const top = Math.max(0, Math.min(...ys) / layout.height);
  const bottom = Math.min(1, Math.max(...ys) / layout.height);
  if (right > left && bottom > top) return {left, top, width:right-left, height:bottom-top};
}
function renderHighlights(layer, page) {
  layer.replaceChildren();
  if (!$('highlight').checked) return;
  for (const {locator, blockId} of highlightPages.get(page) || []) {
    const rect = boxPosition(locator);
    if (!rect) continue;
    const box = element('span', undefined, 'pdf-highlight');
    box.dataset.blockId = blockId;
    for (const [property, value] of Object.entries(rect)) box.style[property] = value * 100 + '%';
    layer.append(box);
  }
}
function setHighlights(highlights) {
  const affected = new Set(highlightPages.keys());
  highlightPages = new Map();
  for (const item of highlights) {
    const page = item.locator.pdf_page;
    if (!highlightPages.has(page)) highlightPages.set(page, []);
    highlightPages.get(page).push(item);
    affected.add(page);
  }
  for (const page of affected) {
    const layer = pageSheets[page - 1]?.querySelector('.pdf-highlights');
    if (layer) renderHighlights(layer, page);
  }
}

function normalized(text) {
  return text.normalize('NFKC').toLowerCase();
}
function evidenceFeatures(text) {
  const years = new Set();
  const withoutYears = normalized(text).replace(/(?:['’‘]\s*)?\b(\d{4}|\d{2})\s*년(?:도)?/g, (_, year) => {
    years.add(year.length === 2 ? '20' + year : year);
    return ' ';
  });
  const amounts = new Set((withoutYears.match(/\d+(?:,\d{3})*(?:\.\d+)?/g) || []).map(value => value.replaceAll(',', '')));
  const words = (withoutYears.match(/\p{L}{2,}/gu) || []).map(word =>
    word.length > 2 ? word.replace(/(?:입니다|이다|에서|으로|은|는|이|가|을|를|의)$/u, '') : word);
  return {years, amounts, words};
}
function approvedFocus(source, refs, claimText = '') {
  const regions = source.human_review?.focus_regions || [];
  const covers = (row, ref) => row.block_id === ref.block_id
    && row.start_char <= ref.start_offset && ref.end_offset <= row.end_char;
  let selected = regions.filter(row => refs.some(ref => covers(row, ref)));
  if (!selected.length && claimText) {
    const {amounts} = evidenceFeatures(claimText);
    const matching = amounts.size ? regions.filter(row =>
      refs.some(ref => row.block_id === ref.block_id && ref.start_offset <= row.start_char
        && row.end_char <= ref.end_offset)
      && [...amounts].every(amount => evidenceFeatures(row.text).amounts.has(amount))) : [];
    if (matching.length === 1) selected = matching;
  }
  return selected.map(row => ({blockId:row.block_id, locator:row.source_locator}));
}
function focusedHighlights(source, data, claim) {
  if (data.kind === 'criteria_review') {
    const refs = source.source_spans.filter(ref => ref.verified_anchor);
    const exact = approvedFocus(source, refs);
    return exact.length ? exact : refs.map(ref => ({blockId:ref.block_id, locator:ref.source_locator}));
  }
  if (data.kind === 'comparison' && source.target_id) {
    const anchor = data.comparison_result.verified_values.find(value => value.target_id === source.target_id)?.anchors?.value;
    if (!anchor?.source_locator) return [];
    const exact = approvedFocus(source, [{block_id:anchor.block_id, start_offset:anchor.source_start,
      end_offset:anchor.source_end}]);
    return exact.length ? exact : [{blockId:anchor.block_id, locator:anchor.source_locator}];
  }
  const checked = claim?.sources?.find(item => item.chunk_id === source.chunk_id)?.source_refs || [];
  const anchored = checked.filter(ref => ref.source_locator?.type === 'pdf_page_bbox' && ref.verified_anchor === true);
  if (anchored.length) {
    const exact = approvedFocus(source, anchored, claim?.claim_text);
    return exact.length ? exact : anchored.map(ref => ({blockId:ref.block_id, locator:ref.source_locator}));
  }
  if (data.kind === 'claim_verification' || source.summary_passage || Number.isInteger(source.reported_change)) {
    const refs = source.source_spans || [];
    if (refs.length === 1 && refs[0].verified_anchor) return [{blockId:refs[0].block_id, locator:refs[0].source_locator}];
  }
  const text = claim?.claim_text || (data.kind === 'search' ? data.query : '');
  if (!text && source.review_required) {
    const span = source.source_spans.find(item => item.source_locator?.type === 'pdf_page_bbox');
    return span ? [{blockId:span.block_id, locator:span.source_locator}] : [];
  }
  if (!text) return [];
  const {years, amounts, words} = evidenceFeatures(text);
  const terms = [...new Set([...words, ...(source.matched_tokens || [])])].filter(word => /^\p{L}{2,}$/u.test(word));
  const candidates = [];
  for (const span of source.source_spans || []) {
    const locator = span.source_locator;
    if (locator?.type !== 'pdf_page_bbox' || !source.pages.includes(locator.pdf_page)) continue;
    const features = evidenceFeatures(span.text);
    const compact = normalized(span.text).replace(/\s/g, '');
    const termScore = terms.reduce((score, word) => score + (compact.includes(word) ? Math.min(word.length, 6) : 0), 0);
    const yearMatches = [...years].filter(year => features.years.has(year)).length;
    if (years.size && features.years.size && !yearMatches) continue;
    const matching = [...amounts].filter(amount => features.amounts.has(amount));
    if (amounts.size ? matching.length : termScore) {
      candidates.push({blockId:span.block_id, locator, matching, score:termScore + 3 * yearMatches});
    }
  }
  candidates.sort((a,b) => b.matching.length - a.matching.length || b.score - a.score);
  if (!amounts.size) return candidates.slice(0, 1);
  const covered = new Set();
  const highlights = [];
  for (const candidate of candidates) {
    if (!candidate.matching.some(amount => !covered.has(amount))) continue;
    candidate.matching.forEach(amount => covered.add(amount));
    highlights.push(candidate);
    if (highlights.length === 3) break;
  }
  return highlights;
}
function showTab(name) {
  if (name === currentTab) return;
  currentTab = name;
  document.querySelectorAll('[data-tab]').forEach(button => {
    const active = button.dataset.tab === name; button.classList.toggle('active', active); button.setAttribute('aria-selected', String(active));
  });
  ['pdf','text','metadata'].forEach(tab => $(tab + '-pane').hidden = tab !== name);
  $('source-context-header').hidden = !selectedSource || name !== 'pdf';
  if (name === 'pdf') navigatePage(currentPage);
  else {
    $('viewer-scroll').scrollTop = 0;
    $('zoom').disabled = true;
  }
}
function selectSource(source, data, claim = null, page = null) {
  response = data; $('raw-json').textContent = JSON.stringify(data, null, 2); syncControls();
  showTab('pdf');
  const highlights = focusedHighlights(source, data, claim);
  showDocument(source.document_key, page === null ? source : {...source, pages:[page]},
    page === null ? highlights : highlights.filter(item => item.locator.pdf_page === page));
  if (innerWidth <= 580) document.querySelector('.evidence-panel').scrollIntoView({behavior:'smooth', block:'start'});
}
function addCitation(container, ref, data, source = data.sources.find(item => item.chunk_id === ref), claim = null, page = null) {
  if (!source) return;
  const button = element('button', undefined, 'citation-button'); button.type = 'button';
  button.append(icon('file'), element('span', `${source.title} · p.${page ?? source.pages.join(', ')}`
    + (source.review_required ? ' · 추출 검토 필요' : source.human_review ? ' · 원문 대조 승인' : '')));
  button.title = source.review_required ? 'OCR·VLM으로 읽은 미검증 추출입니다. 원문 이미지와 대조하세요.' : '원문 근거 보기'; button.addEventListener('click', () => selectSource(source, data, claim, page)); container.append(button);
}
function addRecordedPages(container, row, data) {
  const source = data?.sources.find(item => item.chunk_id === row.chunk_id) || {
    ...row, source_spans:[], context_source_spans:[], verification_status:'unverified',
  };
  const claim = data?.workflow_result?.verified_claims[row.claim_index];
  if (!row.pages.length) container.append(element('span', row.title + ' · 연결된 PDF 페이지 없음'));
  for (const page of row.pages) {
    addCitation(container, row.chunk_id, data || {kind:'evidence_audit', sources:[]}, source, claim, page);
  }
}
function appendEvidenceReport(article, report, base, open = false) {
  const details = element('details', undefined, 'run-details evidence-report');
  details.open = open;
  details.append(element('summary', '검색 후보 · 최종 인용 보기'));
  const searchLabel = report.search_status === 'partial' ? '검색 후보 (일부)' : '검색 후보 (N-01)';
  for (const [label, rows, empty] of [
    [searchLabel, report.candidates, ['success','partial'].includes(report.search_status) ? '검색 후보가 없어요.' : '완료된 검색 기록이 없어요.'],
    ['최종 인용', report.citations, '검증을 통과한 답변에 붙은 인용이 없어요.'],
  ]) {
    details.append(element('p', label, 'evidence-label'));
    if (!rows.length) details.append(element('p', empty, 'answer-footnote'));
    for (const row of rows) {
      const line = element('div', undefined, 'citation-row');
      if (row.rank) line.append(element('span', `${row.rank}위`, 'evidence-rank'));
      addRecordedPages(line, row, base);
      details.append(line);
    }
  }
  article.append(details);
}
function appendReviewSources(article, data, cited = new Set()) {
  const sources = data.sources.filter(source => source.review_required && !cited.has(source.chunk_id));
  if (!sources.length) return;
  const review = element('div', undefined, 'unconfirmed-box');
  review.append(element('strong', '검토할 추출 근거'));
  const citations = element('div', undefined, 'citation-row');
  sources.forEach(source => addCitation(citations, source.chunk_id, data, source));
  review.append(citations);
  article.append(review);
}
function syncReviewButton() {
  $('review-save').disabled = !currentReview || (currentReview.review_required &&
    (!reviewImageReady || !$('review-confirm').checked));
}
function renderReviewFocus(pending = null) {
  const layer = $('review-focus-layer');
  layer.replaceChildren();
  for (const [x0,y0,x1,y1] of [...reviewFocus.values(), ...(pending ? [pending] : [])]) {
    const mark = element('span', undefined, 'review-focus-mark');
    Object.assign(mark.style, {left:x0*100+'%', top:y0*100+'%', width:(x1-x0)*100+'%', height:(y1-y0)*100+'%'});
    layer.append(mark);
  }
}
function reviewPoint(event) {
  const rect = $('review-image').getBoundingClientRect();
  const clamp = value => Math.max(0, Math.min(1, value));
  return [clamp((event.clientX-rect.left)/rect.width), clamp((event.clientY-rect.top)/rect.height)];
}
function reviewRect(event) {
  const [x0,y0] = reviewDrag.point;
  const [x1,y1] = reviewPoint(event);
  return [Math.min(x0,x1),Math.min(y0,y1),Math.max(x0,x1),Math.max(y0,y1)];
}
function inspectExtraction(entry) {
  currentReview = entry;
  reviewImageReady = false;
  $('review-detail').hidden = false;
  $('review-confirm').checked = false;
  $('review-agreement').hidden = !entry.review_required;
  $('review-table-scope').disabled = !entry.review_required;
  $('review-table-scope').value = entry.human_review?.table_scope || '';
  reviewDrag = undefined;
  reviewFocus = new Map((entry.human_review?.focus_regions || []).map(region => [region.id, region.bbox]));
  const allowFocus = entry.review_required && entry.focus_lines?.length;
  $('review-focus-controls').hidden = !allowFocus;
  $('review-preview').classList.toggle('selecting', Boolean(allowFocus));
  $('review-line').replaceChildren(...(entry.focus_lines || []).map(line => {
    const option = element('option', line.text);
    option.value = line.id;
    return option;
  }));
  renderReviewFocus();
  $('review-source-title').textContent = 'PDF ' + entry.pages[0] + '쪽';
  $('review-text').textContent = entry.text;
  $('review-save').textContent = entry.review_required ? '승인하고 답변에 사용' : '승인 취소';
  const image = $('review-image');
  image.onload = () => { if (currentReview === entry) { reviewImageReady = true; syncReviewButton(); } };
  image.onerror = () => { if (currentReview === entry) $('review-message').textContent = '원문 페이지를 열지 못했습니다.'; };
  const params = new URLSearchParams({document_id:entry.document_key, page:entry.pages[0], chunk_id:entry.chunk_id, highlight:1});
  image.src = '/api/preview?' + params;
  syncReviewButton();
}
async function loadReviewQueue() {
  const request = ++reviewRequest;
  currentReview = undefined;
  $('review-detail').hidden = true;
  $('review-entries').replaceChildren();
  $('review-prev').disabled = true;
  $('review-next').disabled = true;
  $('review-message').textContent = '검토 목록을 불러오는 중입니다.';
  const page = $('review-page').value;
  const params = new URLSearchParams({document_id:reviewDocument, status:$('review-status').value, offset:reviewOffset});
  if (page) params.set('page', page);
  try {
    const queue = await jsonFetch('/api/review?' + params);
    if (request !== reviewRequest) return;
    if (!queue.entries.length && reviewOffset > 0) {
      reviewOffset = Math.max(0, reviewOffset - 8);
      return loadReviewQueue();
    }
    const options = queue.pages.map(item => {
      const option = element('option', 'p.' + item.page + ' · ' + item.count + '건'); option.value = item.page; return option;
    });
    const all = element('option', '전체'); all.value = '';
    $('review-page').replaceChildren(all, ...options);
    if (options.some(option => option.value === page)) $('review-page').value = page;
    $('review-range').textContent = queue.total ? (reviewOffset + 1) + '–' + (reviewOffset + queue.entries.length) + ' / ' + queue.total : '';
    $('review-prev').disabled = reviewOffset === 0;
    $('review-next').disabled = reviewOffset + queue.entries.length >= queue.total;
    $('review-message').textContent = queue.total ? '' : '해당하는 추출 근거가 없습니다.';
    for (const entry of queue.entries) {
      const button = element('button', undefined, 'search-source');
      button.type = 'button';
      button.append(element('strong', 'PDF ' + entry.pages.join(', ') + '쪽'), element('p', entry.text.slice(0, 200)));
      button.addEventListener('click', () => inspectExtraction(entry));
      $('review-entries').append(button);
    }
  } catch (error) {
    if (request === reviewRequest) $('review-message').textContent = error.message;
  }
}
function openReviewQueue(documentId) {
  reviewDocument = documentId;
  reviewOffset = 0;
  $('review-page').replaceChildren();
  $('review-status').value = 'pending';
  $('review-dialog').showModal();
  loadReviewQueue();
}

function answerHeader(article, label, cls, elapsed) {
  const heading = element('div', undefined, 'assistant-heading');
  const avatar = element('span', undefined, 'assistant-avatar'); avatar.append(icon('anchor'));
  heading.append(avatar, element('strong', '앵커'));
  const routeName = routeNames[article.dataset.route];
  if (routeName && routeName !== label) heading.append(element('span', routeName, 'answer-kind'));
  heading.append(element('span', label, 'answer-badge ' + cls),
    element('span', `${(elapsed / 1000).toFixed(1)}s`, 'answer-time'));
  article.append(heading);
}
function comparisonValueText(value) {
  const raw = value.raw_value_text;
  return raw + (value.raw_unit && !raw.replace(/\)$/, '').endsWith(value.raw_unit) ? value.raw_unit : '');
}
function comparisonConclusion(result, years, inherited) {
  const computed = result.calculations.filter(calc => calc.status === 'computed');
  if (!computed.length) {
    if (result.outcome === 'comparison_confirmed' && result.verified_values.length === 2) {
      const [first, second] = [...result.verified_values].sort((a, b) => years.get(a.target_id) - years.get(b.target_id));
      const firstYear = years.get(first.target_id);
      const secondYear = years.get(second.target_id);
      const prefix = inherited ? '앞서 비교한 ' : '';
      const amounts = `${comparisonValueText(first)}(${firstYear}년), ${comparisonValueText(second)}(${secondYear}년)`;
      const normalized = first.converted_unit && first.converted_unit === second.converted_unit;
      const sameUnit = normalized || (first.raw_unit && first.raw_unit === second.raw_unit);
      const [a, b] = [first, second].map(value => Number(
        (normalized ? value.converted_decimal_str : value.parsed_decimal_str) ?? NaN));
      const direction = sameUnit && Number.isFinite(a) && Number.isFinite(b) && a !== b
        ? ` ${secondYear}년 수치가 ${firstYear}년보다 더 ${b > a ? '높아요' : '낮아요'}.` : '';
      return `${prefix}${result.spec.metric} 수치는 ${amounts}으로 나와요.${direction}`;
    }
    if (result.outcome === 'calculation_not_applicable') return '두 해의 수치는 확인했어요.';
    if (result.verified_values.length === 2) return '두 해의 수치는 찾았어요. 다만 비교 결과는 확정하기 어려워요.';
    if (result.verified_values.length === 1) return '한 해의 수치만 확인할 수 있었어요.';
    return '';
  }
  const difference = computed.find(calc => calc.operation === 'difference');
  const rate = computed.find(calc => calc.operation === 'percent_change');
  const first = difference || rate;
  const [compared, baseline] = first.operand_target_ids.map(id => years.get(id));
  const subject = `${baseline}년 대비 ${compared}년 ${result.spec.metric} 수치`;
  const intro = inherited ? '앞서 비교한 ' : '';
  const firstValue = first.display_value.replace(/^[-+]/, '') + first.unit;
  const signed = Number(first.display_value);
  let sentence;
  if (signed === 0 && first.operation === 'percent_change') {
    sentence = `${intro}${subject}의 증감률은 ${first.display_value}%예요.`;
  } else if (signed === 0) {
    sentence = `${intro}${subject}에 변화가 없었어요.`;
  } else {
    sentence = `${intro}${subject}가 ${firstValue} ${signed < 0 ? '줄었어요' : '늘었어요'}.`;
  }
  if (difference && rate) {
    const label = Number(rate.display_value) < 0 ? '감소율' : signed > 0 ? '증가율' : signed < 0 ? '감소율' : '증감률';
    sentence += ` ${label}은 ${rate.display_value.replace(/^[-+]/, '')}%예요.`;
  }
  return sentence;
}
function appendComparison(article, data) {
  const result = data.comparison_result;
  const titles = {comparison_confirmed:'비교 확인', needs_clarification:'추가 확인', unsupported_comparison:'지원 범위 밖',
    insufficient_evidence:'근거 부족', not_comparable:'비교 불가', comparison_withheld:'원문 검증 보류',
    partial_calculation:'일부 계산 완료', calculation_not_applicable:'계산 조건 불충족'};
  const complete = result.outcome === 'comparison_confirmed';
  answerHeader(article, titles[result.outcome] || '실행 오류', result.status === 'error' ? 'error' : complete ? '' : 'partial', data.elapsed_ms);
  const targets = new Map((result.spec?.targets || []).map(target => [target.target_id, target.period.value]));
  const conclusion = comparisonConclusion(result, targets, data.conversation?.method === 'comparison_reference');
  if (conclusion) article.append(element('p', conclusion, 'verified-claim comparison-answer'));
  const clarification = {document:'어느 PDF에서 비교할까요? 자료 하나를 골라 주세요.', metric:'어떤 항목을 비교할까요?',
    period:'어느 두 해를 비교할까요?', baseline_target:'어느 해를 기준으로 증감액이나 증감률을 계산할까요?'};
  const unsupported = {cross_document:'여러 문서 간 비교', multiple_metrics:'여러 지표의 동시 비교',
    more_than_two_periods:'세 기간 이상의 추이', causal_analysis:'변동 원인 분석', qualitative_comparison:'정성 비교',
    unsupported_period:'연도 외 기간 비교', unsupported_operation:'지원 범위 밖의 연산'};
  const reasons = {VALUE_NATURE_UNKNOWN:'두 수치가 모두 예산인지, 실적이 섞여 있는지 확인이 필요해요.',
    AGGREGATION_SCOPE_UNKNOWN:'두 수치가 같은 범위를 합산한 값인지 확인이 필요해요.',
    VALUE_OR_HEADER_UNCONFIRMED:'값과 연도를 연결할 근거가 부족합니다.',
    VALUE_NOT_FOUND:'관련 값의 원문 근거를 찾지 못했습니다.', UNIT_UNKNOWN:'정확한 단위를 확인하기 어렵습니다.',
    UNIT_INCOMPATIBLE:'두 값의 단위 종류가 다릅니다.', CONFLICTING_UNIT:'서로 다른 단위 표기가 확인됐습니다.',
    VALUE_NATURE_MISMATCH:'두 값의 수치 성격이 다릅니다.', SCOPE_MISMATCH:'두 값의 집계 범위가 다릅니다.',
    FOOTNOTE_UNRESOLVED:'비교 기준에 영향을 주는 각주를 확인해야 합니다.',
    CONFLICTING_VALUES:'같은 조건으로 보이는 근거에서 서로 다른 값이 검색됐습니다.',
    PERIOD_GRANULARITY_UNCONFIRMED:'두 값을 같은 연간 기준으로 연결할 수 없습니다.',
    VALUE_TOKEN_MISMATCH:'모델이 선택한 값이 원문과 정확히 일치하지 않습니다.',
    REPORTED_CHANGE_MISMATCH:'원문에 표기된 증감과 계산값이 같지 않아 결과 확정을 보류했습니다.',
    VALUE_NOT_VERIFIED:'값을 원문과 대조해 확인하지 못했습니다.', VALUE_CONTRADICTED:'값 주장이 원문 근거와 충돌합니다.'};
  result.missing_fields.forEach(field => article.append(element('p', clarification[field] || field, 'verified-claim')));
  if (result.unsupported_reasons.length) article.append(element('p',
    `한 PDF 안에서 같은 항목의 두 해 수치를 비교할 수 있어요. 이번 요청에서 지원하기 어려운 작업은 ${result.unsupported_reasons.map(reason => unsupported[reason] || reason).join(', ')}이에요.`,
    'unconfirmed-box'));
  const details = element('details', undefined, 'run-details');
  details.append(element('summary', '계산과 원문 자세히 보기'));
  const mainCitations = element('div', undefined, 'citation-row');
  const citedPages = new Set();
  result.verified_values.forEach(value => {
    const row = element('div', undefined, 'verified-claim');
    const raw = comparisonValueText(value);
    const basis = value.anchors?.aggregation_total ? ' · 지출계획 합계 확인' : '';
    row.append(element('p', `${targets.get(value.target_id)}년 ${result.spec.metric} · ${raw}${basis}`));
    const source = data.sources.find(item => item.target_id === value.target_id);
    if (source) {
      const citations = element('div', undefined, 'citation-row');
      addCitation(citations, source.chunk_id, data, source); row.append(citations);
      const key = JSON.stringify([source.document_key, source.pages]);
      if (!citedPages.has(key)) {
        addCitation(mainCitations, source.chunk_id, data, source);
        citedPages.add(key);
      }
    }
    details.append(row);
  });
  if (mainCitations.childElementCount) article.append(mainCitations);
  if (result.formula_display) details.append(element('p', `계산 기준 · ${result.formula_display}`, 'answer-footnote'));
  result.calculations.forEach(calc => {
    const name = calc.operation === 'difference' ? '차이' : '증감률';
    if (calc.status === 'computed') {
      details.append(element('p', `${name} · ${calc.display_value}${calc.unit}`, 'verified-claim'));
    } else {
      const why = calc.reason === 'baseline_zero' ? '기준값이 0이라' : '기준값이 음수라';
      article.append(element('p', `${why} ${name} 계산을 보류했어요.`, 'verified-claim'));
    }
  });
  (result.reported_changes || []).forEach((change, index) => {
    const row = element('div', undefined, change.matches ? 'verified-claim' : 'unconfirmed-box contradicted');
    row.append(element('p', `원문 표기 ${change.reported_text} · 같은 자릿수로 계산 ${change.calculation_at_reported_precision}`));
    const source = data.sources.find(item => item.reported_change === index);
    if (source) addCitation(row, source.chunk_id, data, source);
    details.append(row);
  });
  const issues = [...new Set(result.issues.map(issue => reasons[issue.code] || issue.code))];
  if (issues.length) article.append(element('p', issues.join(' '), 'unconfirmed-box'));
  if (result.errors.length) {
    article.append(element('p', '실행 중 오류가 발생했습니다. 모델 상태와 실행 상세를 확인하세요.', 'unconfirmed-box contradicted'),
      element('p', result.errors.map(error => `${error.node} · ${error.error_code}`).join(' · '), 'answer-footnote'));
  }
  appendReviewSources(details, data);
  if (details.childElementCount > 1) article.append(details);
}

function appendDocumentSummary(article, data) {
  const passages = new Map(data.sources.filter(source => source.summary_passage).map(source => [source.chunk_id, source]));
  function showPassages(parent, refs) {
    for (const ref of refs) {
      const source = passages.get(ref);
      if (!source) continue;
      const quote = element('div', undefined, 'summary-excerpt');
      quote.append(element('p', source.text));
      addCitation(quote, ref, data, source);
      parent.append(quote);
    }
  }
  for (const summary of data.summary_result.documents) {
    const group = element('section', undefined, 'document-summary');
    group.append(element('h3', summary.title));
    const known = summary.page_count !== null;
    const coverage = known ? '원문 확인 ' + summary.examined_pages.length + '/' + summary.page_count + '쪽'
      : '추출 자료 ' + summary.examined_pages.length + '쪽 · 전체 페이지 수 미확인';
    group.append(element('p', coverage, 'summary-coverage'));
    if (summary.unavailable_pages.length) {
      const missing = summary.pages.filter(page => page.status === 'pending_review').map(page => page.pdf_page);
      const empty = summary.pages.filter(page => page.status === 'no_extracted_text').map(page => page.pdf_page);
      if (empty.length) group.append(element('p', '추출 원문 없음 · ' + empty.join(', ') + '쪽', 'evidence-warning'));
      if (missing.length) group.append(element('p', '추출 검토 대기 · ' + missing.join(', ') + '쪽', 'evidence-warning'));
    }
    for (const theme of summary.themes) {
      const topic = element('section', undefined, 'summary-topic');
      topic.append(element('h4', theme.title));
      showPassages(topic, theme.passage_refs);
      if (!theme.passage_refs.length) topic.append(element('p', '이 범위에 해당하는 원문 발췌를 확보하지 못했습니다.'));
      group.append(topic);
    }
    for (const section of summary.sections) {
      const details = element('details', undefined, 'summary-section');
      details.open = summary.themes.length === 0;
      const pages = section.first_page === section.last_page ? 'p.' + section.first_page : 'p.' + section.first_page + '–' + section.last_page;
      details.append(element('summary', section.title + ' · ' + pages));
      showPassages(details, section.passage_refs);
      group.append(details);
    }
    const everyPage = element('details', undefined, 'summary-section');
    everyPage.append(element('summary', '페이지별 원문 발췌'));
    for (const page of summary.pages) {
      if (!page.passages.length) continue;
      const details = element('details', undefined, 'summary-page');
      details.append(element('summary', 'p.' + page.pdf_page + ' · ' + page.section));
      showPassages(details, page.passages.map(passage => passage.ref));
      everyPage.append(details);
    }
    group.append(everyPage);
    article.append(group);
  }
}
function appendCriteriaReview(article, data) {
  const result = data.criteria_result;
  const labels = {met:'충족', not_met:'미충족', undetermined:'확인 보류'};
  const outcomeLabels = {needs_clarification:'기준 확인 필요', unsupported_structure:'지원하지 않는 기준 구조',
    insufficient_evidence:'근거 부족', partial_criteria:'일부 기준 검토'};
  const failed = result.status === 'error';
  const label = failed ? '실행 오류' : outcomeLabels[result.outcome] ||
    (result.status === 'partial' ? '일부 결과' : '기준 검토 완료');
  answerHeader(article, label, failed ? 'error' : result.outcome || result.status === 'partial' ? 'partial' : '', data.elapsed_ms);
  if (failed) {
    article.append(element('p', '기준 검토를 완료하지 못했어요. 모델 연결과 실행 상세를 확인해 주세요.',
      'unconfirmed-box contradicted'));
  }
  for (const finding of result.findings) {
    const row = element('div', undefined, finding.verdict === 'undetermined' ? 'unconfirmed-box' : 'verified-claim');
    row.append(element('strong', labels[finding.verdict]), element('p', finding.original_text));
    for (const condition of finding.conditions) {
      if (finding.conditions.length > 1) row.append(element('strong', labels[condition.verdict]));
      if (condition.verified_claim_text) row.append(element('p', condition.verified_claim_text));
      row.append(element('p', condition.reason));
      const citations = element('div', undefined, 'citation-row');
      for (const source of data.sources.filter(item => item.claim_id === condition.claim_id)) {
        for (const page of source.pages) addCitation(citations, source.chunk_id, data, source, null, page);
      }
      if (citations.childElementCount) row.append(citations);
    }
    article.append(row);
  }
  for (const criterion of result.unprocessed_criteria) {
    article.append(element('p', criterion.reason, 'unconfirmed-box'));
  }
  if (result.outcome === 'needs_clarification' && !result.unprocessed_criteria.length) {
    article.append(element('p', '어떤 기준을 충족해야 하는지 알려주세요.', 'verified-claim'));
  }
  if (result.evidence_incomplete) {
    article.append(element('p', '일부 근거를 가져오지 못했어요. 확인한 원문 범위에서의 결과예요.', 'evidence-warning'));
  }
}
function appendAnswer(data) {
  const article = element('article', undefined, 'assistant-message');
  article.dataset.route = data.kind;
  if (data.kind === 'chat' || data.kind === 'history') {
    answerHeader(article, routeNames[data.kind], '', data.elapsed_ms);
    const reply = element('div', undefined, 'verified-claim');
    reply.append(element('p', data.kind === 'history' ? data.message : data.answer));
    if (data.questions?.length) {
      const questions = element('ol');
      data.questions.forEach(question => questions.append(element('li', question)));
      reply.append(questions);
    }
    article.append(reply);
    $('chat-log').append(article); $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
    return article;
  }
  if (data.kind === 'clarification') {
    answerHeader(article, '추가 확인', 'partial', data.elapsed_ms);
    article.append(element('p', data.message, 'verified-claim'));
    const comparison = data.comparison_context;
    for (const item of comparison?.candidates ?? []) {
      const button = element('button', undefined, 'search-source comparison-choice');
      button.type = 'button';
      button.dataset.documentKey = item.document_key;
      const conditions = [`${item.years.join('년 · ')}년`, item.baseline_year && `${item.baseline_year}년 기준`,
        ...item.constraints.map(constraint => constraint.value)].filter(Boolean).join(' / ');
      button.append(element('strong', item.metric), element('p', `${item.title} · ${conditions}`));
      button.addEventListener('click', () => ask(data.query, {
        choice:item.ref,
        ...(comparison.reason === 'baseline_required' ? {baseline_year:item.baseline_year} : {}),
      }));
      article.append(button);
    }
    $('chat-log').append(article); $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
    return article;
  }
  if (data.kind === 'evidence_audit') {
    const audit = data.evidence_audit;
    answerHeader(article, '직전 근거 기록', '', data.elapsed_ms);
    if (audit.status === 'available') {
      article.append(element('p', `직전 질문 · ${audit.previous_query}`, 'answer-footnote'));
      for (const check of audit.checks) article.append(element('p', check.message, 'verified-claim'));
      appendEvidenceReport(article, audit, lastQaAnswer, true);
    } else article.append(element('p', audit.message, 'verified-claim'));
    $('chat-log').append(article); $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
    return article;
  } else if (data.kind === 'summary') {
    answerHeader(article, '문서 전체 요약', '', data.elapsed_ms);
    appendDocumentSummary(article, data);
  } else if (data.kind === 'claim_verification') {
    const result = data.claim_result;
    answerHeader(article, '주장 검증', result.status === 'error' ? 'error' : '', data.elapsed_ms);
    const labels = {supported:'근거 지지', contradicted:'원문과 충돌', insufficient:'판정 보류'};
    for (const finding of result.findings) {
      const row = element('div', undefined, finding.verdict === 'supported' ? 'verified-claim' : 'unconfirmed-box');
      row.append(element('strong', labels[finding.verdict] || '실행 오류'), element('p', finding.statement),
                 element('p', finding.reason));
      const citations = element('div', undefined, 'citation-row');
      for (const source of data.sources.filter(item => item.claim_id === finding.claim_id)) {
        addCitation(citations, source.chunk_id, data, source,
          {claim_text:finding.statement, sources:finding.sources});
      }
      row.append(citations); article.append(row);
    }
  } else if (data.kind === 'comparison') {
    appendComparison(article, data);
  } else if (data.kind === 'criteria_review') {
    appendCriteriaReview(article, data);
  } else if (data.kind === 'workflow') {
    const result = data.workflow_result;
    const label = result.status === 'error' ? '실행 오류' : result.outcome === 'partial_answer' ? '부분 답변'
      : result.outcome === 'insufficient_evidence' ? '확인 보류' : '근거 지지';
    answerHeader(article, label, result.status === 'error' ? 'error' : result.outcome ? 'partial' : '', data.elapsed_ms);
    if (result.status === 'error') {
      const box = element('div', undefined, 'unconfirmed-box contradicted');
      const formatError = ['INVALID_DRAFT_RESPONSE','INVALID_VERIFICATION_RESPONSE'].includes(result.error.error_code);
      box.append(element('strong', formatError ? '모델 응답 구조를 확인하지 못했어요.' : '검토를 완료하지 못했어요.'), element('p', formatError ? '모델은 응답했지만 답변 형식이나 근거 참조 검사를 통과하지 못했습니다. 서버를 최신 코드로 재시작한 뒤 다시 시도하세요.' : '선택한 자료와 Ollama 서버·모델 설정을 확인한 뒤 다시 시도하세요.'),
        element('p', `${result.error.node} · ${result.error.error_code}`)); article.append(box);
    }
    result.verified_claims.forEach((claim, index) => {
      const row = element('div', undefined, 'verified-claim'); row.append(element('p', claim.claim_text));
      const citations = element('div', undefined, 'citation-row');
      if (data.evidence_report) {
        data.evidence_report.citations.filter(item => item.claim_index === index)
          .forEach(item => addRecordedPages(citations, item, data));
      } else claim.evidence_refs.forEach(ref => addCitation(citations, ref, data, undefined, claim));
      row.append(citations); article.append(row);
    });
    if (!result.verified_claims.length && result.status !== 'error') article.append(element('p', '확보한 자료에서는 질문에 답할 내용을 충분히 확인하지 못했어요.', 'verified-claim'));
    result.unconfirmed_items.forEach(item => {
      const red = ['contradicted','revision_failed','revision_unavailable'].includes(item.reason_code);
      const box = element('div', undefined, 'unconfirmed-box' + (red ? ' contradicted' : ''));
      box.append(element('strong', red ? '원문과 충돌 · 확인되지 않은 항목' : '추가 확인이 필요한 항목'));
      box.append(element('p', item.reason));
      const citations = element('div', undefined, 'citation-row'); item.evidence_refs.forEach(ref => addCitation(citations, ref, data)); box.append(citations); article.append(box);
    });
    if (data.summary_result) appendDocumentSummary(article, data);
    if (data.evidence_report) appendEvidenceReport(article, data.evidence_report, data);
    appendReviewSources(article, data, new Set(result.unconfirmed_items.flatMap(item => item.evidence_refs)));
    if (result.evidence_incomplete) article.append(element('p', '일부 자료 수집이 누락되었어요. 확보한 근거 범위에서만 검토한 결과입니다.', 'evidence-warning'));
    article.append(element('p', data.generation.test_response ? '화면 검사에 사용한 모의 모델 응답입니다. 실제 사실 검증 결과가 아닙니다.'
      : '추출 원문과 대조한 결과입니다. 중요한 판단은 원문 근거를 함께 확인하세요.', 'answer-footnote'));
  } else {
    const failed = data.retrieval.status === 'error' || data.source_context?.status === 'error';
    answerHeader(article, failed ? '실행 오류' : '검색 결과', failed ? 'error' : '', data.elapsed_ms);
    article.append(element('p', failed ? '검색이나 원문 조회를 완료하지 못했어요. 아래 실행 상세를 확인하세요.'
      : data.sources.length ? `관련 원문 ${data.sources.length}개를 찾았어요. 근거를 눌러 원문을 확인하세요.`
      : '이번 검색에서는 관련 근거를 찾지 못했어요. 문서 전체에 정보가 없다는 뜻은 아닙니다.', 'verified-claim'));
    data.sources.forEach(source => {
      const button = element('button', undefined, 'search-source');
      button.append(element('strong', `${source.title} · p.${source.pages.join(', ')}`), element('p', (source.review_required ? '추출 검토 필요 · ' : '') + source.text.slice(0,200)));
      button.addEventListener('click', () => selectSource(source, data)); article.append(button);
    });
  }
  const details = element('details', undefined, 'run-details'); details.append(element('summary', '실행 과정과 JSON 보기'));
  if (data.conversation) {
    const note = data.conversation.method === 'context_unavailable'
      ? '직전 답변을 이어받지 못했어요. 무엇에 대한 질문인지 함께 적어 주세요.'
      : data.conversation.method === 'comparison_reference' && data.conversation.document_title
        ? `${data.conversation.document_title}의 앞선 비교를 이어갔어요 · ${data.conversation.effective_query}`
        : `직전 대화를 이어 이렇게 처리했어요 · ${data.conversation.effective_query}`;
    if (data.kind === 'comparison') details.append(element('p', note, 'answer-footnote'));
    else article.insertBefore(element('p', note, 'answer-footnote'), article.children[1] ?? null);
  }
  const labels = {n01:'관련 근거 검색',n02:'원문 문맥 연결',n04:'답변 초안',n03:'주장·근거 대조',n04_revision:'모순 주장 1회 보정',n03_recheck:'수정 주장 재검증', n05:'검토 기준 정리', n07:'비교 기준 정리', n08:'비교 가능성 검사', n09:'비교 값과 계산'};
  Object.entries(data.trace || {n01:data.retrieval,n02:data.source_context}).forEach(([key,result]) => {
    if (!result) return; const row = element('div', undefined, 'run-step'); row.classList.toggle('failed', result.status === 'error');
    row.append(element('span', labels[key] || key), element('span', result.status)); details.append(row);
  });
  details.append(element('pre', JSON.stringify(data.criteria_result ?? data.claim_result ?? data.comparison_result ?? data.workflow_result ?? data.summary_result ?? data.retrieval,null,2))); article.append(details);
  $('chat-log').append(article); $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
  return article;
}
async function pollJob(id, update) {
  while (true) {
    const job = await jsonFetch('/api/jobs?' + new URLSearchParams({id}));
    if (update) update(job);
    if (job.status === 'completed') return job.result;
    if (job.status === 'error') throw new Error(job.error || '작업을 완료하지 못했어요.');
    await new Promise(resolve => setTimeout(resolve, 700));
  }
}
function comparisonContext(body, selection) {
  const context = {turn:conversationTurns.length + 1, records:[], ...selection};
  const records = conversationTurns.map(turn => turn.result?.comparison_memory).filter(Boolean);
  const selected = selection && records.find(record => record.request_ref === selection.choice);
  const latest = records.slice(-24).reverse();
  const prioritized = selected ? [selected, ...latest.filter(record => record !== selected)] : latest;
  const encoder = new TextEncoder();
  for (const record of prioritized.slice(0, 24)) {
    context.records.push(record);
    if (encoder.encode(JSON.stringify({...body, comparison_context:context})).length > 23000) {
      context.records.pop();
      break;
    }
  }
  return context;
}
function conversationHistory(body) {
  const turns = [];
  const encoder = new TextEncoder();
  for (const item of conversationTurns.slice(-12).reverse()) {
    const kind = item.result?.kind || 'error';
    const turn = {query:item.request.query, kind};
    if (kind === 'chat' && item.result.answer) turn.answer = item.result.answer.slice(0, 1200);
    turns.unshift(turn);
    if (encoder.encode(JSON.stringify({...body, conversation_history:turns})).length > 31000) {
      turns.shift();
      break;
    }
  }
  return turns;
}
async function ask(query, selection) {
  if (busy || uploadBusy || !query.trim() || !library) return;
  const body = {query, top_k:Number($('top-k').value), document_ids:[...selectedIds],
    request_ref:'web_' + crypto.randomUUID().replaceAll('-','')};
  if (lastQaAnswer) body.previous_request_ref = lastQaAnswer.request_ref;
  body.comparison_context = comparisonContext(body, selection);
  body.conversation_history = conversationHistory(body);
  const {enabled, model, provider} = library.generation;
  const {records, ...comparisonRequest} = body.comparison_context;
  const {conversation_history:history, ...request} = body;
  const turn = {submitted_at:new Date().toISOString(), request:{...request,
    comparison_context:{...comparisonRequest, record_refs:records.map(record => record.request_ref)},
    conversation_history_turns:history.length}, model:{enabled, model, provider},
    documents:library.documents.filter(doc => selectedIds.has(doc.id))
      .map(({id, doc_id, title, version}) => ({id, doc_id, title, version})),
    route:null};
  busy = true; syncControls(); notice(''); $('chat-intro').hidden = true;
  $('chat-log').append(element('div', query, 'user-message'));
  const progress = element('div', undefined, 'status-card'); progress.append(element('span',undefined,'spinner'),element('span','질문을 확인하고 있어요…'));
  $('chat-log').append(progress); $('query').value = ''; $('chat-scroll').scrollTop = $('chat-scroll').scrollHeight;
  try {
    const routed = await post('/api/ask', body);
    turn.route = routed.route;
    if (routed.job_id) turn.job_id = routed.job_id;
    const data = routed.job_id ? await pollJob(routed.job_id, state => {
      turn.last_stage = state.stage;
      progress.lastElementChild.textContent = `${routeNames[routed.route]} · ${state.stage}…`;
    }) : routed.result;
    if (routed.route === 'chat' && data.kind !== 'chat') turn.route = data.kind === 'workflow' ? 'qa' : data.kind;
    response = data;
    turn.result = data;
    $('raw-json').textContent = JSON.stringify(data,null,2);
    turn.answer_text = appendAnswer(data).innerText.trim();
    turn.status = 'received';
    if (['evidence_audit', 'clarification', 'chat', 'history'].includes(data.kind)) return;
    lastQaAnswer = data.kind === 'workflow' ? data : undefined;
    const firstClaim = data.workflow_result?.verified_claims[0];
    const firstCitation = firstClaim?.evidence_refs[0];
    const firstSource = data.sources.find(source => source.chunk_id === firstCitation) || data.sources[0];
    if (firstSource) selectSource(firstSource, data, firstCitation === firstSource.chunk_id ? firstClaim : null,
      data.evidence_report?.citations.find(row => row.chunk_id === firstSource.chunk_id)?.pages[0] ?? null);
    else setHighlights([]);
  } catch (error) {
    turn.status = 'error';
    turn.error = error.message;
    if (!$('query').value) $('query').value = query;
    notice(error.message, true);
  }
  finally {
    turn.finished_at = new Date().toISOString();
    conversationTurns.push(turn);
    progress.remove(); busy = false; syncControls(); $('query').focus();
  }
}
async function uploadFiles(files) {
  if (busy || uploadBusy || !files.length || !library?.upload.enabled) return;
  uploadBusy = true; syncControls(); $('upload-state').hidden = false; $('upload-state').classList.remove('error');
  try {
    for (const file of files) {
      if (!file.name.toLowerCase().endsWith('.pdf') || file.size > library.upload.max_bytes) throw new Error('30MB 이하의 PDF 파일을 선택하세요.');
      $('upload-state').textContent = file.name + ' · 전송 중…';
      const job = await jsonFetch('/api/documents/upload?' + new URLSearchParams({filename:file.name}),
        {method:'POST',headers:{'Content-Type':'application/pdf'},body:file});
      const record = await pollJob(job.id, state => { $('upload-state').textContent = file.name + ' · ' + state.stage; });
      await refreshLibrary(record.id);
      $('upload-state').hidden = false; $('upload-state').textContent = file.name + ' · 자료 추가 완료';
    }
  } catch (error) { $('upload-state').hidden = false; $('upload-state').classList.add('error'); $('upload-state').textContent = error.message; }
  finally { uploadBusy = false; $('upload-input').value = ''; syncControls(); }
}
function closeLibrary() { document.body.classList.remove('library-open'); $('library-toggle').setAttribute('aria-expanded','false'); }

$('search-form').addEventListener('submit', event => { event.preventDefault(); ask($('query').value); });
$('query').addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); ask($('query').value); } });
document.querySelectorAll('.sample').forEach(button => button.addEventListener('click', () => ask(button.dataset.query)));
document.querySelectorAll('[data-tab]').forEach(button => button.addEventListener('click', () => showTab(button.dataset.tab)));
$('document-filter').addEventListener('input', renderDocuments);
$('select-all').addEventListener('click', () => { const ids = library.documents.filter(d => d.active).map(d => d.id); selectedIds = selectedIds.size === ids.length ? new Set() : new Set(ids); setHighlights([]); renderDocuments(); });
$('upload-button').addEventListener('click', () => $('upload-input').click());
$('upload-input').addEventListener('change', () => uploadFiles([...$('upload-input').files]));
['dragenter','dragover'].forEach(type => $('drop-zone').addEventListener(type, event => { event.preventDefault(); $('drop-zone').classList.add('dragover'); }));
['dragleave','drop'].forEach(type => $('drop-zone').addEventListener(type, event => { event.preventDefault(); $('drop-zone').classList.remove('dragover'); if (type === 'drop') uploadFiles([...event.dataTransfer.files]); }));
$('show-archived').addEventListener('click', () => { $('archived-list').hidden = !$('archived-list').hidden; $('show-archived').setAttribute('aria-expanded', String(!$('archived-list').hidden)); });
$('close-document-dialog').addEventListener('click', () => $('document-dialog').close());
$('review-extractions').addEventListener('click', () => { $('document-dialog').close(); openReviewQueue(editingDocument); });
$('close-review-dialog').addEventListener('click', () => $('review-dialog').close());
$('review-dialog').addEventListener('close', () => { ++reviewRequest; currentReview = undefined; });
$('review-status').addEventListener('change', () => { reviewOffset = 0; $('review-page').replaceChildren(); loadReviewQueue(); });
$('review-page').addEventListener('change', () => { reviewOffset = 0; loadReviewQueue(); });
$('review-prev').addEventListener('click', () => { reviewOffset -= 8; loadReviewQueue(); });
$('review-next').addEventListener('click', () => { reviewOffset += 8; loadReviewQueue(); });
$('review-confirm').addEventListener('change', syncReviewButton);
$('review-image').addEventListener('dragstart', event => event.preventDefault());
$('review-image').addEventListener('pointerdown', event => {
  if (!reviewImageReady || $('review-focus-controls').hidden || event.button !== 0) return;
  const line = Number($('review-line').value);
  if (reviewFocus.size >= 32 && !reviewFocus.has(line)) {
    $('review-message').textContent = '한 영역에서 최대 32개 추출 줄을 표시할 수 있습니다.';
    return;
  }
  event.preventDefault();
  reviewDrag = {pointer:event.pointerId, line, point:reviewPoint(event)};
  event.currentTarget.setPointerCapture(event.pointerId);
});
$('review-image').addEventListener('pointermove', event => {
  if (reviewDrag?.pointer === event.pointerId) renderReviewFocus(reviewRect(event));
});
$('review-image').addEventListener('pointerup', event => {
  if (reviewDrag?.pointer !== event.pointerId) return;
  const bbox = reviewRect(event);
  if (bbox[2] - bbox[0] > .002 && bbox[3] - bbox[1] > .002) reviewFocus.set(reviewDrag.line, bbox);
  reviewDrag = undefined;
  renderReviewFocus();
});
$('review-image').addEventListener('pointercancel', () => { reviewDrag = undefined; renderReviewFocus(); });
$('review-focus-clear').addEventListener('click', () => {
  reviewFocus.delete(Number($('review-line').value)); renderReviewFocus();
});
$('review-save').addEventListener('click', async () => {
  const entry = currentReview;
  if (!entry || $('review-save').disabled) return;
  $('review-save').disabled = true;
  try {
    await post('/api/review', {document_id:entry.document_key, chunk_id:entry.chunk_id,
      fingerprint:entry.fingerprint, approved:entry.review_required, table_scope:$('review-table-scope').value || null,
      focus_regions:entry.review_required ? [...reviewFocus].map(([line,bbox]) => ({line,bbox})) : []});
    if (currentReview === entry) await loadReviewQueue();
  } catch (error) {
    if (currentReview === entry) { $('review-message').textContent = error.message; syncReviewButton(); }
  }
});
$('document-edit-form').addEventListener('submit', async event => {
  event.preventDefault();
  try { await post('/api/documents/update',{document_id:editingDocument,title:$('document-name').value}); $('document-dialog').close(); await refreshLibrary(); }
  catch (error) { $('document-dialog').querySelector('.manage-description').textContent = error.message; }
});
$('archive-document').addEventListener('click', async () => {
  try { await post('/api/documents/update',{document_id:editingDocument,active:false}); $('document-dialog').close(); await refreshLibrary(); }
  catch (error) { $('document-dialog').querySelector('.manage-description').textContent = error.message; }
});
$('model-form').addEventListener('submit', async event => {
  event.preventDefault(); if (busy || uploadBusy) return;
  busy = true; syncControls(); $('model-state').textContent = '모델 설정을 적용하고 있어요…';
  try { library.generation = await post('/api/model',{model:$('model-input').value,provider:$('provider').value}); renderModel(); $('model-state').textContent = '설정 저장 완료 · 실제 실행 시 모델 연결을 확인합니다.'; }
  catch (error) { $('model-state').textContent = error.message; }
  finally { busy = false; syncControls(); }
});
function navigatePage(value, highlightTop) {
  if (!pageSheets.length) { syncPageControls(1); return; }
  const page = Math.max(1, Math.min(pageSheets.length, Math.trunc(value)));
  syncPageControls(page);
  $('page-select').value = page;
  if (currentTab !== 'pdf') return;
  const sheet = pageSheets[page - 1];
  const scroller = $('viewer-scroll');
  const focus = (highlightTop ?? 0) * sheet.offsetHeight;
  scroller.scrollTop = sheet.offsetTop + Math.max(-8, focus - scroller.clientHeight * 0.25);
}
$('viewer-scroll').addEventListener('scroll', () => {
  if (pendingScrollFrame === undefined) pendingScrollFrame = requestAnimationFrame(syncScrolledPage);
}, {passive:true});
function goToPage(value) {
  showTab('pdf');
  navigatePage(value);
}
$('page-select').addEventListener('change', () => goToPage(Number($('page-select').value) || 1));
$('previous-page').addEventListener('click', () => goToPage(currentPage - 1));
$('next-page').addEventListener('click', () => goToPage(currentPage + 1));
$('highlight').addEventListener('change', () => {
  for (const page of highlightPages.keys()) {
    const layer = pageSheets[page - 1]?.lastElementChild;
    if (layer) renderHighlights(layer, page);
  }
});
$('zoom').addEventListener('click', () => {
  $('large-image').src = pageSheets[currentPage - 1].querySelector('img').src;
  renderHighlights($('large-highlights'), currentPage);
  $('pdf-dialog').showModal();
});
$('close-dialog').addEventListener('click', () => $('pdf-dialog').close());
$('reset').addEventListener('click', clearConversation);
function downloadJson(data, filename) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type:'application/json'}));
  const anchor = element('a');
  anchor.href = url; anchor.download = filename;
  document.body.append(anchor); anchor.click(); anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('export').addEventListener('click', () => {
  if (!conversationTurns.length) return;
  const exportedAt = new Date().toISOString();
  downloadJson({schema_version:'reportanchor.conversation.v1', exported_at:exportedAt, turns:conversationTurns},
    `reportanchor-conversation-${exportedAt.replace(/[:.]/g, '-')}.json`);
});
$('export-result').addEventListener('click', () => {
  if (response) downloadJson(response, `reportanchor-${response.request_ref || 'result'}.json`);
});
$('library-toggle').addEventListener('click', () => { document.body.classList.toggle('library-open'); $('library-toggle').setAttribute('aria-expanded', String(document.body.classList.contains('library-open'))); });
$('close-library').addEventListener('click', closeLibrary);
refreshLibrary().catch(error => { notice('자료함 연결 실패: '+error.message,true); });
