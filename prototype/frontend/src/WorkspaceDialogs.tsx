import { useEffect, useState } from 'react';
import { api, apiErrorText } from './api';
import { Dialog } from './Controls';
import type { DocumentItem, ModelChoices, ModelConfig, ModelRequest, Provider } from './contracts';

export function ModelDialog({ config, onClose, onSave }: {
  config: ModelConfig;
  onClose: () => void;
  onSave: (config: ModelRequest) => Promise<void>;
}) {
  const [provider, setProvider] = useState<Provider>(config.provider);
  const [model, setModel] = useState<string | null>(config.model || null);
  const [manual, setManual] = useState(false);
  const [customModel, setCustomModel] = useState('');
  const [addresses, setAddresses] = useState({ local: '', cloud: '', [config.provider]: config.base_url ?? '' });
  const [catalog, setCatalog] = useState<{ key: string; choices?: ModelChoices; error?: string }>();
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const address = addresses[provider].trim();
  const catalogKey = JSON.stringify([provider, address]);
  const currentCatalog = catalog?.key === catalogKey ? catalog : undefined;
  const selected = model ?? currentCatalog?.choices?.recommended ?? '';
  const options = [...new Set([...(currentCatalog?.choices?.models ?? []), ...(selected ? [selected] : [])])];
  const name = (manual ? customModel : selected).trim();
  const canApply = Boolean(name) && (provider === 'local' || Boolean(currentCatalog?.choices));

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const choices = await api.models(provider, address, controller.signal);
        if (!controller.signal.aborted) setCatalog({ key: catalogKey, choices });
      } catch (error) {
        if (!controller.signal.aborted) {
          setCatalog({ key: catalogKey, error: apiErrorText(error, 'Ollama 모델 목록을 불러오지 못했습니다.') });
        }
      }
    }, 250);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [provider, address, catalogKey]);

  function changeProvider(next: Provider) {
    setProvider(next);
    setModel(next === config.provider ? config.model || null : null);
    setManual(false);
    setCustomModel('');
    setCatalog(undefined);
    setError('');
  }

  return <Dialog title="설정" onClose={onClose}>
    <form className="dialog-body form-stack" onSubmit={async (event) => {
      event.preventDefault();
      if (saving || !canApply) return;
      if (address && !/^https?:\/\//i.test(address)) {
        setError('서버 주소를 http:// 또는 https://로 입력하세요.');
        return;
      }
      setSaving(true);
      setError('');
      try {
        await onSave({ provider, model: name, ...(address ? { base_url: address } : {}) });
        onClose();
      } catch (error) {
        setError(apiErrorText(error, '모델 설정을 적용하지 못했습니다.'));
        setSaving(false);
      }
    }}>
      <fieldset className="mode-field" disabled={saving}><legend>Ollama 실행 모드</legend>
        <label><input type="radio" name="provider" checked={provider === 'local'} onChange={() => changeProvider('local')} />로컬</label>
        <label><input type="radio" name="provider" checked={provider === 'cloud'} onChange={() => changeProvider('cloud')} />클라우드</label>
      </fieldset>
      {provider === 'cloud' && <p className="field">공개 자료 실험용입니다. 질문과 선택한 원문이 외부로 전송될 수 있습니다.</p>}
      <label className="field">서버 주소<input type="url" maxLength={300} value={addresses[provider]}
        disabled={saving}
        placeholder={provider === 'local' ? 'http://127.0.0.1:11434' : 'https://ollama.com'}
        onChange={(event) => {
          if (event.target.value.trim() !== address) setCatalog(undefined);
          setAddresses({ ...addresses, [provider]: event.target.value });
        }} /></label>
      <label className="field">모델
        <select value={manual ? 'manual' : selected ? `model:${selected}` : ''} disabled={saving}
          onChange={(event) => {
            const value = event.target.value;
            setManual(value === 'manual');
            if (value !== 'manual') setModel(value.slice('model:'.length));
          }}>
          <option value="" disabled>모델을 선택하세요</option>
          {options.map((option) => <option key={option} value={`model:${option}`}>
            {option}{option === currentCatalog?.choices?.recommended ? ' (개발·검증 기준)' : ''}
          </option>)}
          <option value="manual">직접 입력</option>
        </select>
      </label>
      {manual && <label className="field">모델 이름 직접 입력<input type="text" required maxLength={200}
        disabled={saving} value={customModel} onChange={(event) => setCustomModel(event.target.value)} /></label>}
      {!currentCatalog && <p className="field" role="status">모델 목록을 불러오는 중…</p>}
      {currentCatalog?.error && <p role="alert">{currentCatalog.error}</p>}
      {currentCatalog?.choices?.models.length === 0 && <p className="field" role="status">서버에 설치된 로컬 모델이 없습니다.</p>}
      {error && <p role="alert">{error}</p>}
      <div className="dialog-actions"><button className="primary-button" disabled={saving || !canApply}>
        {saving ? '적용 중…' : '적용'}</button></div>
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
