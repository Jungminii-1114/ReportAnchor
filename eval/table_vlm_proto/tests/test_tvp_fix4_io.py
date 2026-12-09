"""Full 실행을 위한 캐시 복구, 다운로드 재시도, 스레드 안전성을 검사한다."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from eval.table_vlm_proto import extract_docling, fetch_corpus, vlm_client as vc
from eval.table_vlm_proto.common import sha256_bytes


@pytest.fixture
def auth(monkeypatch):
    """모의 전송 전용 인증 값을 설정한다."""
    env, token = "TVP_FIX4_TEST_TOKEN", "fixture-token-for-fix4-cache"
    monkeypatch.setenv(env, token)
    return env, token


def _envelope(data, **fields):
    """모의 Ollama JSON 응답을 만든다."""
    return json.dumps({"message": {"content": json.dumps(data)}, **fields}).encode()


@pytest.mark.parametrize("corrupt", [b'{"size": [', b'\xff', b'null'])
def test_docling_recomputes_only_broken_pages_and_replaces_atomically(tmp_path, monkeypatch, corrupt):
    """손상된 쪽 캐시를 다시 계산하고 완료된 임시 파일로 교체한다."""
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"mock PDF for hashing")
    monkeypatch.setattr(extract_docling, "docling_version", lambda: "test-version")
    settings = extract_docling.DoclingSettings()
    root = tmp_path / "cache"
    cache_dir = root / sha256_bytes(pdf.read_bytes())[:16] / settings.key()
    cache_dir.mkdir(parents=True)
    good, broken = cache_dir / "p0001.json", cache_dir / "p0002.json"
    cached_page = {"size": [50, 50], "tables": [], "pictures": [], "texts": []}
    good.write_text(json.dumps(cached_page), encoding="utf-8")
    broken.write_bytes(corrupt)
    calls, replacements = [], []

    def convert(path, *, page_range):
        """문제 있는 쪽의 모의 Docling 결과를 반환한다."""
        calls.append((Path(path), page_range))
        export = {"pages": {"2": {"size": {"width": 80, "height": 120}}}}
        return SimpleNamespace(document=SimpleNamespace(export_to_dict=lambda: export))

    path_replace = Path.replace

    def replace_cache(source, target):
        """교체 직전 기존 캐시와 완성된 임시 파일을 확인한다."""
        assert Path(target) == broken and broken.read_bytes() == corrupt
        assert source.parent == cache_dir and source != broken
        assert json.loads(source.read_text(encoding="utf-8"))["size"] == [80, 120]
        replacements.append(source)
        return path_replace(source, target)

    monkeypatch.setattr(extract_docling, "_converter", lambda _: SimpleNamespace(convert=convert))
    monkeypatch.setattr(Path, "replace", replace_cache)
    pages, info = extract_docling.run_docling(pdf, [1, 2], settings=settings, cache_dir=root)
    again, cached = extract_docling.run_docling(pdf, [1, 2], settings=settings, cache_dir=root)

    assert (info["cached_pages"], info["computed_pages"]) == ([1], [2])
    assert cached["cached_pages"] == [1, 2] and cached["computed_pages"] == []
    assert pages == again and pages[1] == cached_page and pages[2]["size"] == [80, 120]
    assert calls == [(pdf, (2, 2))]
    assert len(replacements) == 1 and not replacements[0].exists()


def test_null_required_values_are_rejected_and_credentials_redacted(tmp_path, auth):
    """기존 null 캐시는 재요청하고 정상·무효 응답에서 인증 값을 제거한다."""
    env, token = auth
    request = vc.VlmRequest("image_table", "table", required_keys=("html",))
    key = replace(request, options={**request.options, "num_predict": 16384}, think=False).key()
    cache = vc.DiskCache(tmp_path)
    cache.put(key, {"data": {"html": None}})
    with pytest.raises(vc.LiveCallBlocked):
        vc.OllamaCloudVlmClient(cache=cache).complete(request)

    response = {"html": f"<td>{token}</td>", "meta": [{token: [token, 0, False, None]}]}
    envelopes = iter([_envelope({"html": None, "debug": token}, done_reason=token),
                      _envelope(response, eval_count=token)])
    client = vc.OllamaCloudVlmClient(cache=cache, allow_live=True, api_key_env=env, transport=lambda *_: next(envelopes))
    with pytest.raises(vc.VlmResponseError) as exc:
        client.complete(request)
    invalid = cache.get(key + "_invalid")
    assert token not in str(exc.value) and token not in json.dumps(invalid)
    assert "[redacted]" in invalid["raw_content"] and invalid["done_reason"] == "[redacted]"
    assert cache.get(key)["data"] == {"html": None}

    live = client.complete(request)
    cached = client.complete(request)
    expected = {"html": "<td>[redacted]</td>", "meta": [{"[redacted]": ["[redacted]", 0, False, None]}]}
    assert live.data == cached.data == cache.get(key)["data"] == expected
    assert live.usage == cached.usage and cached.usage["eval_count"] == "[redacted]"
    assert token not in json.dumps(cache.get(key))


def test_all_5xx_errors_back_off_in_both_clients(tmp_path, auth):
    """522·599 등 전체 5xx 범위에 지수 백오프와 Retry-After 상한을 적용한다."""
    url = "https://example.org/source"
    statuses = (500, 522, 599)

    def error(code):
        """두 번째 응답에만 Retry-After를 준다."""
        headers = {"Retry-After": "180"} if code == 522 else {}
        return HTTPError(url, code, "temporary", headers, None)

    def failures_then_success(return_value):
        """세 가지 5xx 오류 뒤에 지정된 결과를 준다."""
        outstanding = iter(statuses)

        def call(*_args, **_kwargs):
            """다음 모의 응답을 반환한다."""
            code = next(outstanding, None)
            if code is not None:
                raise error(code)
            return return_value

        return call

    vlm_waits, fetch_waits = [], []
    transport = failures_then_success(_envelope({"kind": "other"}))
    client = vc.OllamaCloudVlmClient(allow_live=True, api_key_env=auth[0], transport=transport, sleep=vlm_waits.append)
    assert client.complete(vc.VlmRequest("figure_observations", "figure")).data == {"kind": "other"}
    destination = tmp_path / "data"
    result = fetch_corpus.fetch_file(url, destination, opener=failures_then_success(io.BytesIO(b"data")),
                                     sleep=fetch_waits.append)
    assert result["status"] == "ok" and destination.read_bytes() == b"data"
    assert vlm_waits == fetch_waits == [5, 120, 20]


def test_fetch_cli_reports_and_optionally_skips_prior_permanent_failures(tmp_path, monkeypatch):
    """기본 재시도와 선택적 건너뛰기가 저장된 보고서로 이어지는지 확인한다."""
    data = b"%PDF-1.7\nfixture\n"
    url = "https://example.org/sample.pdf"
    doc = {"id": "sample", "sha256": sha256_bytes(data), "url": url, "tiers": ["quick"]}
    monkeypatch.setattr(fetch_corpus, "load_manifest", lambda: {"documents": [doc], "datasets": []})
    responses = iter([404, 403, None])
    calls = []

    def opener(request, *, timeout):
        """처음 두 다운로드를 영구 HTTP 오류로 끝낸다."""
        calls.append(request.full_url)
        status = next(responses)
        if status is not None:
            raise HTTPError(url, status, "unavailable", {}, None)
        return io.BytesIO(data)

    monkeypatch.setattr(fetch_corpus, "_paced_opener", lambda: opener)
    args = ["--tier", "quick", "--only", "docs", "--out", str(tmp_path)]
    report_path = tmp_path / "fetch_report.json"
    assert fetch_corpus.main(args) == 1
    assert json.loads(report_path.read_text(encoding="utf-8"))["items"][0]["http_status"] == 404
    assert fetch_corpus.main(args) == 1 and calls == [url, url]
    for _ in range(2):
        assert fetch_corpus.main([*args, "--skip-failed"]) == 1
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["summary"]["skipped_failed"] == 1
        assert report["items"][0]["status"] == "skipped_failed" and report["items"][0]["http_status"] == 403
        assert calls == [url, url]

    changed_url = "https://example.org/revised.pdf"
    doc["url"] = changed_url
    assert fetch_corpus.main([*args, "--skip-failed"]) == 0
    assert calls == [url, url, changed_url]
    assert (tmp_path / "pdfs" / "sample.pdf").read_bytes() == data


def test_eight_threads_share_stats_and_replace_one_cache_record(tmp_path, auth):
    """같은 키에 대한 8개 동시 요청 뒤에도 캐시와 통계가 완전하다."""
    env, _ = auth
    workers = 8
    barrier = Barrier(workers, timeout=10)
    stats = vc.CallStats()

    def transport(*_args):
        """여덟 요청이 모두 캐시 미스를 낸 뒤 서로 다른 본문을 반환한다."""
        index = barrier.wait()
        return _envelope({"description": str(index), "values": [index] * 50}, prompt_eval_count=2, eval_count=3)

    request = vc.VlmRequest("figure_description", "chart", required_keys=("description",))

    def describe(_item):
        """공유 캐시에 쓰고 다른 스레드의 쓰기와 동시에 읽는다."""
        client = vc.OllamaCloudVlmClient(cache=vc.DiskCache(tmp_path), stats=stats, allow_live=True,
                                         api_key_env=env, transport=transport)
        return client.complete(request), client.complete(request)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(describe, range(workers)))

    assert {live.data["description"] for live, _ in results} == {str(i) for i in range(workers)}
    assert len({live.request_key for live, _ in results}) == 1
    for live, cached in results:
        assert (live.source, cached.source) == ("live", "cache")
        assert cached.data["values"] == [int(cached.data["description"])] * 50
    snapshot = stats.as_dict()
    assert (snapshot["live"], snapshot["cache"], snapshot["prompt_tokens"], snapshot["output_tokens"]) == (8, 8, 16, 24)
    assert snapshot["live_seconds"] == round(sum(result.seconds for result, _ in results), 2)
    assert snapshot["by_task"][request.task] == {"live": 8, "cache": 8, "mock": 0, "dry_run": 0, "errors": 0}
    stats.note(request.task, "mock")
    assert snapshot["by_task"][request.task]["mock"] == 0
    assert len(list(tmp_path.rglob("*.json"))) == 1 and not list(tmp_path.rglob("*.tmp"))
