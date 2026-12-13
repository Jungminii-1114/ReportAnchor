import { useEffect, useState } from 'react';
import { Check, Cloud, KeyRound, Laptop, RefreshCw, Search } from 'lucide-react';
import { api, apiErrorText } from './api';
import { Dialog } from './Controls';
import { threadLabels } from './contracts';
import type { DocumentItem, HandoffKey, ModelChoices, ModelConfig, ModelConnections, ModelRequest, Provider, SessionDetails } from './contracts';

const handoffLabels: Record<HandoffKey, string> = {
  active_documents: '활성 문서',
  resolved_entities: '확인된 대상',
  completed_topics: '완료한 질문',
  open_questions: '남은 질문',
  user_constraints: '사용자 요청 사항',
  comparison_anchors: '비교 기준',
};

const handoffStatusLabels: Record<string, string> = {
  ...threadLabels, completed: '답변 완료', failed: '오류', cancelled: '중단됨',
};
const tokenFormat = new Intl.NumberFormat('ko-KR');

function handoffText(item: unknown): string {
  if (typeof item === 'string' || typeof item === 'number') return String(item);
  if (typeof item === 'boolean') return item ? '예' : '아니요';
  if (Array.isArray(item)) return item.map(handoffText).filter(Boolean).join(', ');
  if (item && typeof item === 'object') {
    return Object.entries(item).map(([key, value]) => {
      if (key === 'status' && typeof value === 'string' && Object.hasOwn(handoffStatusLabels, value)) {
        return handoffStatusLabels[value];
      }
      return handoffText(value);
    }).filter(Boolean).join(' · ');
  }
  return '';
}

export type CompactionDialogContent = { pending: string } | { message: string; error: boolean } |
  Pick<SessionDetails, 'compaction' | 'budget'>;

export function CompactionDialog({ content, onClose }: { content: CompactionDialogContent; onClose: () => void }) {
  const compaction = 'compaction' in content ? content.compaction : null;
  return <Dialog title="대화 컨텍스트 압축" onClose={onClose}>
    <div className="dialog-body compaction-details">
      {'pending' in content ? <p role="status">{content.pending}</p> : 'message' in content ?
        <p role={content.error ? 'alert' : 'status'}>{content.message}</p> : <>
          <dl className="compaction-budget" aria-label="토큰 사용량">
            <div><dt>사용 중인 토큰</dt><dd>{tokenFormat.format(content.budget.active_tokens)}</dd></div>
            <div><dt>압축 기준</dt><dd>{tokenFormat.format(content.budget.threshold_tokens)}</dd></div>
            <div><dt>최대 한도</dt><dd>{tokenFormat.format(content.budget.context_limit_tokens)}</dd></div>
          </dl>
          {compaction ? <>
            <p className="compaction-note">이 메모는 대화를 이어가는 데만 사용하며, 수치는 원문에서 다시 확인합니다.</p>
            <p className="compaction-summary">{compaction.summary_text}</p>
            <dl className="compaction-handoff">{(Object.keys(handoffLabels) as HandoffKey[]).map((key) => {
              const items = compaction.handoff_items[key].map(handoffText).filter(Boolean);
              return <div key={key}>
                <dt>{handoffLabels[key]}</dt>
                <dd>{items.length ? <ul>{items.map((item, index) => <li key={index}>{item}</li>)}</ul> : '없음'}</dd>
              </div>;
            })}</dl>
          </> : <p>아직 압축 메모가 없습니다.</p>}
        </>}
    </div>
  </Dialog>;
}

const providers = [
  { id: 'local', label: '로컬 Ollama', detail: '내 컴퓨터에 설치된 모델', icon: Laptop },
  { id: 'cloud', label: 'Ollama Cloud', detail: 'DeepSeek 및 클라우드 모델', icon: Cloud },
] as const;
const providerNames = { local: '로컬', cloud: '클라우드' };

export function ModelDialog({ config, onClose, onSave, onConnectionChange }: {
  config: ModelConfig;
  onClose: () => void;
  onSave: (config: ModelRequest) => Promise<void>;
  onConnectionChange: () => void;
}) {
  const [provider, setProvider] = useState<Provider>(config.provider);
  const [drafts, setDrafts] = useState<Partial<Record<Provider, ModelConfig>>>({ [config.provider]: config });
  const [connections, setConnections] = useState<ModelConnections>();
  const [catalog, setCatalog] = useState<{ key: string; choices?: ModelChoices; error?: string }>();
  const [catalogRefresh, setCatalogRefresh] = useState(0);
  const [filter, setFilter] = useState('');
  const [custom, setCustom] = useState('');
  const [key, setKey] = useState('');
  const [keyOpen, setKeyOpen] = useState(false);
  const [pending, setPending] = useState<'model' | 'key'>();
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');
  const address = drafts[provider]?.base_url?.trim() ?? '';
  const cloudReady = provider !== 'cloud' || Boolean(connections?.cloud_allowed && connections.credential_source);
  const catalogKey = JSON.stringify([provider, address, catalogRefresh, cloudReady]);
  const currentCatalog = catalog?.key === catalogKey ? catalog : undefined;
  const selected = drafts[provider]?.model || currentCatalog?.choices?.recommended || '';
  const query = filter.trim().toLowerCase();
  const options = [...new Set([...(currentCatalog?.choices?.models ?? []), ...(selected ? [selected] : [])])]
    .filter((option) => option.toLowerCase().includes(query));
  const name = (custom.trim() || selected).trim();
  const canApply = Boolean(name && cloudReady && (provider === 'local' || currentCatalog?.choices));

  useEffect(() => {
    const controller = new AbortController();
    api.modelConnections(controller.signal).then((result) => {
      if (controller.signal.aborted) return;
      setConnections(result);
      setDrafts((old) => ({ ...result.profiles, ...old }));
    }).catch((issue) => {
      if (!controller.signal.aborted) setError(apiErrorText(issue, '연결 설정을 읽지 못했어요.'));
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!cloudReady) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const choices = await api.models(provider, address, controller.signal);
        if (!controller.signal.aborted) setCatalog({ key: catalogKey, choices });
      } catch (issue) {
        if (!controller.signal.aborted) setCatalog({
          key: catalogKey, error: apiErrorText(issue, '모델 목록을 불러오지 못했어요.'),
        });
      }
    }, 200);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [provider, address, catalogKey, cloudReady]);

  function updateDraft(patch: Partial<ModelConfig>) {
    setDrafts((old) => ({ ...old, [provider]: { provider, model: null, ...old[provider], ...patch } }));
  }

  async function saveKey(value: string | null) {
    setPending('key');
    setError('');
    setFeedback('');
    try {
      const result = await api.cloudKey(value);
      setConnections(result);
      setKey('');
      setKeyOpen(false);
      setCatalogRefresh((n) => n + 1);
      setFeedback(value ? '연결을 확인하고 시스템에 키를 저장했어요.' : '시스템에 저장된 키를 삭제했어요.');
      onConnectionChange();
    } catch (issue) {
      setError(apiErrorText(issue, '클라우드 키를 변경하지 못했어요.'));
    } finally {
      setPending(undefined);
    }
  }

  return <Dialog title="AI 모델과 연결" onClose={onClose}>
    <form className="dialog-body model-picker" onSubmit={async (event) => {
      event.preventDefault();
      if (pending || !canApply) return;
      setPending('model');
      setError('');
      try {
        await onSave({ provider, model: name, ...(address ? { base_url: address } : {}) });
        onClose();
      } catch (issue) {
        setError(apiErrorText(issue, '모델 설정을 적용하지 못했어요.'));
        setPending(undefined);
      }
    }}>
      <header className="model-active">
        <span className="model-active-dot" data-active={Boolean(config.enabled)} aria-hidden="true" />
        <span>{config.model ? '현재 선택' : '모델 미선택'}</span>
        {config.model && <strong>{config.model}</strong>}
        {config.model && <span className="model-meta">{providerNames[config.provider]}</span>}
      </header>
      <fieldset className="model-providers" disabled={Boolean(pending)}>
        <legend>실행 환경</legend>
        {providers.map(({ id, label, detail, icon: Icon }) => <label key={id} className="model-provider">
          <input type="radio" name="model-provider" checked={provider === id} onChange={() => {
            setProvider(id); setFilter(''); setCustom(''); setKey(''); setKeyOpen(false); setError(''); setFeedback('');
          }} />
          <span className="model-provider-content">
            <Icon size={19} aria-hidden="true" />
            <span><strong>{label}</strong><small>{detail}</small></span>
            {provider === id && <Check size={16} className="model-check" aria-hidden="true" />}
          </span>
        </label>)}
      </fieldset>
      {provider === 'cloud' && <section className="model-credential" aria-label="클라우드 연결">
        <div className="model-credential-heading">
          <KeyRound size={18} aria-hidden="true" />
          <div>
            <strong>클라우드 연결</strong>
            <small>{!connections ? '설정 확인 중' : !connections.cloud_allowed ? '공개 자료용 클라우드 설정 꺼짐' :
              connections.credential_source === 'system' ? '시스템에 키 저장됨' :
              connections.credential_source === 'environment'
                ? `서버 환경 변수의 키 사용 중${connections.saved_key ? ' · 저장한 키는 환경 변수가 없을 때 쓰여요' : ''}`
                : 'API 키 필요'}</small>
          </div>
          {connections?.cloud_allowed && <button type="button" className="tonal-button" disabled={Boolean(pending)}
            onClick={() => { setKeyOpen(!keyOpen); setKey(''); setError(''); }}>
            {keyOpen ? '닫기' : connections.credential_source ? '키 변경' : '키 등록'}
          </button>}
        </div>
        {connections?.cloud_allowed && <small>공개 자료에 사용하세요. 질문과 선택한 원문이 Ollama Cloud로 전송될 수 있어요.</small>}
        {keyOpen && <div className="model-key-entry">
          {connections?.credential_source === 'environment' && <small>서버 환경 변수의 키가 우선이에요. 여기서 저장한 키는 환경 변수를 지웠을 때 쓰여요.</small>}
          <label className="field">Ollama Cloud API 키
            <input type="password" value={key} maxLength={4096} autoComplete="off"
              onChange={(event) => setKey(event.target.value)} disabled={Boolean(pending)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') {
                  event.preventDefault();
                  if (key.trim() && !pending) void saveKey(key.trim());
                }
              }} />
          </label>
          <div className="model-key-actions">
            {connections?.saved_key && <button className="text-button" type="button"
              disabled={Boolean(pending)} onClick={() => void saveKey(null)}>저장된 키 삭제</button>}
            <button type="button" className="tonal-button" disabled={!key.trim() || Boolean(pending)}
              onClick={() => void saveKey(key.trim())}>{pending === 'key' ? '연결 확인 중…' : '연결 확인 및 저장'}</button>
          </div>
        </div>}
      </section>}
      {cloudReady && <fieldset className="model-catalog" disabled={Boolean(pending)}>
        <legend>모델 선택</legend>
        <div className="model-catalog-controls">
          <label className="model-filter">
            <Search size={17} aria-hidden="true" />
            <input type="search" value={filter} placeholder="모델 검색" aria-label="모델 검색"
              onChange={(event) => setFilter(event.target.value)} />
          </label>
          <button type="button" className="icon-button" onClick={() => setCatalogRefresh((n) => n + 1)}
            title="목록 새로고침" aria-label="목록 새로고침"><RefreshCw size={17} /></button>
        </div>
        {!currentCatalog && <p className="model-meta" role="status">모델 목록을 불러오는 중…</p>}
        {currentCatalog?.error && <p role="alert">{currentCatalog.error}</p>}
        {currentCatalog?.choices && options.length === 0 && <p className="model-meta" role="status">
          {query ? '검색 결과가 없어요.' : '선택할 모델이 없어요.'}</p>}
        <div className="model-options">
          {options.map((option) => <label key={option} className="model-option">
            <input type="radio" name="server-model" checked={selected === option && !custom}
              onChange={() => { updateDraft({ model: option }); setCustom(''); }} />
            <span className="model-option-content">
              <strong>{option}</strong>
              {option === config.model && provider === config.provider && <span className="model-meta">현재 선택</span>}
              {selected === option && !custom && <Check size={16} className="model-check" aria-hidden="true" />}
            </span>
          </label>)}
        </div>
        <details className="model-advanced">
          <summary>고급 설정</summary>
          {provider === 'local' && <label className="field">로컬 Ollama 주소
            <input type="url" placeholder="http://127.0.0.1:11434" maxLength={300} value={drafts.local?.base_url ?? ''}
              onChange={(event) => updateDraft({ base_url: event.target.value })} />
          </label>}
          <label className="field">모델 이름 직접 입력
            <input type="text" maxLength={200} value={custom} onChange={(event) => setCustom(event.target.value)} />
          </label>
        </details>
      </fieldset>}
      {feedback && <p className="model-feedback" role="status">{feedback}</p>}
      {error && <p role="alert">{error}</p>}
      <footer className="model-actions">
        <button type="button" className="text-button" onClick={onClose}>닫기</button>
        <button className="primary-button" disabled={Boolean(pending) || !canApply}>
          {pending === 'model' ? '적용 중…' : '이 모델 사용'}
        </button>
      </footer>
    </form>
  </Dialog>;
}

export function RenameDialog({ item, onClose, onSave }: {
  item: DocumentItem;
  onClose: () => void;
  onSave: (title: string) => Promise<void>;
}) {
  const [title, setTitle] = useState(item.title);
  const [saving, setSaving] = useState(false);
  const [failed, setFailed] = useState(false);
  return <Dialog title="자료 이름 변경" onClose={onClose}>
    <form className="dialog-body form-stack" onSubmit={async (event) => {
      event.preventDefault();
      if (saving || !title.trim()) return;
      setSaving(true);
      setFailed(false);
      try {
        await onSave(title.trim());
        onClose();
      } catch {
        setFailed(true);
        setSaving(false);
      }
    }}>
      <label className="field">이름<input type="text" autoFocus required maxLength={200} value={title}
        onChange={(event) => setTitle(event.target.value)} /></label>
      {failed && <p role="alert">이름을 변경하지 못했습니다.</p>}
      <div className="dialog-actions"><button className="primary-button" disabled={saving || !title.trim() || title.trim() === item.title}>
        {saving ? '저장 중…' : '저장'}</button></div>
    </form>
  </Dialog>;
}

export function RestoreDialog({ items, onClose, onRestore }: {
  items: DocumentItem[];
  onClose: () => void;
  onRestore: (item: DocumentItem) => Promise<void>;
}) {
  const [restoring, setRestoring] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  return <Dialog title="제외한 자료" onClose={onClose}>
    <div className="dialog-body">
      {items.length ? <ul className="restore-list">{items.map((item) => <li key={item.document_id}>
        <span>{item.title}</span><button className="tonal-button" disabled={restoring !== null}
          aria-label={`${item.title} 복원`} onClick={async () => {
            setRestoring(item.document_id);
            setFailed(false);
            try { await onRestore(item); } catch { setFailed(true); } finally { setRestoring(null); }
          }}>{restoring === item.document_id ? '복원 중…' : '복원'}</button>
      </li>)}</ul> : <p>제외한 자료가 없습니다.</p>}
      {failed && <p role="alert">자료를 복원하지 못했습니다.</p>}
    </div>
  </Dialog>;
}
