import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

// Bundle the frontend's extensionless TypeScript imports in memory for Node's test runner.
async function importFrontend(path) {
  const { outputFiles } = await build({
    entryPoints: [fileURLToPath(new URL(path, import.meta.url))],
    bundle: true,
    write: false,
    format: 'esm',
  });
  const source = Buffer.from(outputFiles[0].contents).toString('base64');
  return import(`data:text/javascript;base64,${source}`);
}

const { deleteSavedSession, openSession, restoreTurn, resumeSessionTurn } = await importFrontend('./sessionRestore.ts');
const { buildConversationExport } = await importFrontend('./conversationExport.ts');

const storageKey = 'reportanchor.session_id';
const savedId = 's_0123456789abcdef01234567';
const replacementId = 's_abcdef0123456789abcdef01';
const details = { session: { session_id: savedId }, turns: [] };
const turn = {
  turn_id: 't_1', session_id: savedId, job_id: 'job_1', request_ref: 'req_1', mode: 'qa',
  question: '수치를 비교해 주세요.', status: 'queued', created_at: '2026-12-11T00:00:00Z',
};
const review = {
  request_ref: turn.request_ref, mode: turn.mode, thread_status: 'complete',
  summary_text: '수치 비교를 마쳤습니다.', verified_claims: [], unconfirmed_items: [], sources: [],
};
const answerText = '  수치 비교를 마쳤습니다.\r\n(120 - 100) / 100 = 20%\r\n기준 연도는 2024년입니다.\r\n';
const interruptedNotice = '질문 처리가 중단되었습니다. 질문을 다시 보내 주세요.';

function fakeStorage(t) {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  const storage = new Map([[storageKey, savedId]]);
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
    getItem: (key) => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, value),
    removeItem: (key) => storage.delete(key),
  } });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'localStorage', original);
    else delete globalThis.localStorage;
  });
  return storage;
}

function fakePolling(t, ...responses) {
  globalThis.window = { setTimeout: (callback) => setTimeout(callback, 0), clearTimeout };
  t.after(() => { delete globalThis.window; });
  return t.mock.method(globalThis, 'fetch', async (path) => {
    assert.equal(path, `/api/jobs/${turn.job_id}`);
    assert.ok(responses.length, 'Unexpected job poll');
    const response = responses.shift();
    if (response instanceof Error) throw response;
    return response;
  });
}

for (const failure of ['network failure', 'HTTP 500']) {
  test(`keeps the saved session after ${failure} and restores it on retry`, async (t) => {
    const storage = fakeStorage(t);
    const calls = [];
    t.mock.method(globalThis, 'fetch', async (path, options) => {
      const method = options?.method ?? 'GET';
      calls.push([method, path]);
      if (method === 'POST') return Response.json({ session_id: replacementId }, { status: 201 });
      if (calls.length === 1) {
        if (failure === 'network failure') throw new TypeError('Failed to fetch');
        return Response.json({}, { status: 500 });
      }
      return Response.json(details);
    });
    const { signal } = new AbortController();

    await assert.rejects(openSession([], signal));
    assert.equal(storage.get(storageKey), savedId);
    assert.deepEqual(await openSession([], signal), details);
    assert.deepEqual(calls, [['GET', `/api/sessions/${savedId}`], ['GET', `/api/sessions/${savedId}`]]);
  });
}

test('replaces the saved session after HTTP 404', async (t) => {
  const storage = fakeStorage(t);
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([options?.method ?? 'GET', path]);
    return calls.length === 1 ? Response.json({}, { status: 404 }) :
      Response.json({ session_id: replacementId }, { status: 201 });
  });

  assert.equal((await openSession([], new AbortController().signal)).session.session_id, replacementId);
  assert.equal(storage.get(storageKey), replacementId);
  assert.deepEqual(calls, [['GET', `/api/sessions/${savedId}`], ['POST', '/api/sessions']]);
});

for (const status of [200, 404]) {
  test(`clears the saved ID after DELETE returns ${status} and opens an empty session`, async (t) => {
    const storage = fakeStorage(t);
    const { signal } = new AbortController();
    const calls = [];
    t.mock.method(globalThis, 'fetch', async (path, options) => {
      calls.push([options.method, path]);
      if (options.method === 'POST') return Response.json({ session_id: replacementId }, { status: 201 });
      return Response.json(status === 200 ? { deleted: true, session_id: savedId } : {}, { status });
    });

    await deleteSavedSession(savedId, signal);
    assert.equal(storage.has(storageKey), false);
    assert.deepEqual(await openSession([], signal), { session: { session_id: replacementId }, turns: [] });
    assert.equal(storage.get(storageKey), replacementId);
    assert.deepEqual(calls, [['DELETE', `/api/sessions/${savedId}`], ['POST', '/api/sessions']]);
  });
}

for (const status of [409, 500]) {
  test(`keeps the saved session when DELETE returns ${status}`, async (t) => {
    const storage = fakeStorage(t);
    t.mock.method(globalThis, 'fetch', async () => Response.json({}, { status }));

    await assert.rejects(deleteSavedSession(savedId, new AbortController().signal), { status });
    assert.equal(storage.get(storageKey), savedId);
  });
}

for (const status of ['queued', 'running']) {
  test(`resumes a restored ${status} turn and applies its completed review`, async (t) => {
    const sessionTurn = { ...turn, status };
    const restored = restoreTurn(sessionTurn);
    assert.equal(restored.notice, undefined);
    assert.equal(restored.stage, status);

    const fetch = fakePolling(t,
      Response.json({ status: 'running', stage: 'verifying' }),
      new TypeError('Failed to fetch'),
      Response.json({}, { status: 503 }),
      Response.json({ status: 'completed', result: review, answer_text: '' }),
    );
    const updates = [];
    await resumeSessionTurn(sessionTurn, new AbortController().signal, (result) => updates.push(result));
    assert.equal(fetch.mock.callCount(), 4);
    assert.deepEqual(updates[0], { stage: 'verifying' });
    assert.deepEqual(updates.at(-1).review, review);
    assert.equal(updates.at(-1).answerText, '');
    assert.ok(updates.every((update) => !update.notice && !update.error));
  });
}

test('shows the interruption notice when the restored job returns HTTP 404', async (t) => {
  fakePolling(t, Response.json({}, { status: 404 }));
  const restored = restoreTurn(turn);
  assert.equal(restored.notice, undefined);
  await resumeSessionTurn(turn, new AbortController().signal, (update) => Object.assign(restored, update));
  assert.equal(restored.notice, interruptedNotice);
});

for (const status of ['interrupted', 'cancelled']) {
  test(`shows the interruption notice for a saved ${status} turn without polling`, async (t) => {
    const fetch = fakePolling(t);
    const sessionTurn = { ...turn, status };
    assert.equal(restoreTurn(sessionTurn).notice, interruptedNotice);
    await resumeSessionTurn(sessionTurn, new AbortController().signal, () => assert.fail('Unexpected turn update'));
    assert.equal(fetch.mock.callCount(), 0);
  });
}

test('surfaces a restored job failure as an error', async (t) => {
  const message = '문서를 읽지 못했습니다.';
  fakePolling(t, Response.json({ status: 'failed', error: message }));
  const restored = restoreTurn(turn);
  await resumeSessionTurn(turn, new AbortController().signal, (update) => Object.assign(restored, update));
  assert.equal(restored.error, message);
  assert.equal(restored.notice, undefined);
});

test('keeps restored jobs pending until both the queued and running jobs settle', async (t) => {
  const runningTurn = { ...turn, turn_id: 't_2', job_id: 'job_2', status: 'running' };
  const restored = [restoreTurn(turn), restoreTurn(runningTurn)];
  assert.deepEqual(restored.map(({ pending }) => pending), [true, true]);

  let finishRunning;
  const runningResponse = new Promise((resolve) => { finishRunning = resolve; });
  globalThis.window = { setTimeout: (callback) => setTimeout(callback, 0), clearTimeout };
  t.after(() => { delete globalThis.window; });
  t.mock.method(globalThis, 'fetch', async (path) => {
    if (path === `/api/jobs/${turn.job_id}`) return Response.json({ status: 'completed', result: { ...review, answer_text: answerText } });
    assert.equal(path, `/api/jobs/${runningTurn.job_id}`);
    return runningResponse;
  });
  const { signal } = new AbortController();
  const queued = resumeSessionTurn(turn, signal, (update) => Object.assign(restored[0], update));
  const running = resumeSessionTurn(runningTurn, signal, (update) => Object.assign(restored[1], update));

  await queued;
  assert.deepEqual(restored.map(({ pending }) => pending), [false, true]);
  finishRunning(Response.json({ status: 'failed', error: '문서를 읽지 못했습니다.' }));
  await running;
  assert.deepEqual(restored.map(({ pending }) => pending), [false, false]);
});

for (const source of ['job result', 'session refetch']) {
  test(`exports comparison formula lines immediately after a restored job settles using the ${source}`, async (t) => {
    const comparisonReview = { ...review, answer: { blocks: [{
      type: 'comparison', sentence: [{ text: review.summary_text }],
      formula: { display: '(120 - 100) / 100 = 20%', baseline_note: '기준 연도는 2024년입니다.' },
    }] } };
    const fromJob = source === 'job result';
    const result = fromJob ? { ...comparisonReview, answer_text: answerText } : comparisonReview;
    const jobPath = `/api/jobs/${turn.job_id}`;
    const sessionPath = `/api/sessions/${savedId}`;
    const { signal } = new AbortController();
    globalThis.window = { setTimeout: (callback) => setTimeout(callback, 0), clearTimeout };
    t.after(() => { delete globalThis.window; });
    const calls = [];
    t.mock.method(globalThis, 'fetch', async (path, options) => {
      calls.push(path);
      assert.equal(options.signal, signal);
      if (path === jobPath) return Response.json({ status: 'completed', result });
      assert.equal(path, sessionPath);
      return Response.json({ ...details, turns: [
        { ...turn, turn_id: 't_other', job_id: 'job_other', answer_text: '이전 답변입니다.' },
        { ...turn, status: 'completed', final_review: comparisonReview, answer_text: answerText },
      ] });
    });

    const restored = restoreTurn(turn);
    const exportedAnswers = [];
    await resumeSessionTurn(turn, signal, (update) => {
      Object.assign(restored, update);
      if (update.pending === false) {
        exportedAnswers.push(buildConversationExport([restored], turn.created_at).turns[0].answer_text);
      }
    });

    assert.equal(restored.pending, false);
    assert.equal(restored.error, undefined);
    assert.deepEqual(exportedAnswers, [answerText]);
    assert.deepEqual(calls, fromJob ? [jobPath] : [jobPath, sessionPath]);
  });
}

test('exports persisted answer text verbatim and reconstructs only missing answer text', () => {
  const turns = [answerText, '', null].map((answer_text) => restoreTurn({
    ...turn, status: 'completed', final_review: review, answer_text,
  }));

  const exported = buildConversationExport(turns, turn.created_at);
  assert.deepEqual(exported.turns.map(({ answer_text }) => answer_text), [answerText, '', review.summary_text]);
});
