"""캐시, HTTP 전송, 코퍼스 다운로드, 수치 근거의 회귀를 오프라인에서 검사한다."""

import io
import json
from dataclasses import replace
from email.utils import formatdate
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import HTTPHandler, HTTPSHandler, ProxyHandler, build_opener
from urllib.response import addinfourl

import pytest

from eval.table_vlm_proto import extract_docling, fetch_corpus, vlm_client as vc
from eval.table_vlm_proto.common import sha256_bytes
from eval.table_vlm_proto.export import evidence_rows
from eval.table_vlm_proto.figures import VlmFigureAnalyzer, observations_from_response
from eval.table_vlm_proto.scorers.e2e_layer import allowed_numbers_from_evidence, ungrounded_numbers
from eval.table_vlm_proto.table_build import empty_document, empty_table, finalize_table, make_cell


@pytest.fixture
def mock_auth(monkeypatch):
    """모의 전송의 인증 값은 테스트 전용 환경변수에서 읽는다."""
    name, value = "TVP_TEST_TOKEN", "dummy-auth-value-for-mocked-requests"
    monkeypatch.setenv(name, value)
    return name, value


def _envelope(content) -> bytes:
    """Ollama 응답에 JSON 값을 담는다."""
    return json.dumps({"message": {"content": json.dumps(content)}}).encode()


@pytest.mark.parametrize("invalid", [{}, ["description"], {"debug": "dummy-auth-value-for-mocked-requests"}])
def test_vlm_invalid_response_is_quarantined_and_invalid_cache_is_a_miss(tmp_path, mock_auth, invalid):
    """필수 키와 객체 형식을 검사하고 실패 응답을 재사용하지 않는다."""
    auth_env, token = mock_auth
    request = vc.VlmRequest("figure_description", "prompt", required_keys=("description",))
    effective = replace(request, model="mock-model", options={**request.options, "num_predict": 18}, think=False)
    key = effective.key()
    assert request.key() == replace(request, required_keys=()).key()
    cache = vc.DiskCache(tmp_path)
    legacy = {"unexpected": 1}
    cache.put(key, {"data": legacy})
    with pytest.raises(vc.LiveCallBlocked):
        vc.OllamaCloudVlmClient(cache=cache, model="mock-model", num_predict=18).complete(request)

    responses = iter([invalid, {"description": "valid"}])
    client = vc.OllamaCloudVlmClient(cache=cache, model="mock-model", num_predict=18, allow_live=True,
                                     api_key_env=auth_env, transport=lambda *_: _envelope(next(responses)))
    with pytest.raises(vc.VlmResponseError) as error:
        client.complete(request)
    assert token not in str(error.value)
    assert token not in cache.get(key + "_invalid")["raw_content"]
    assert cache.get(key)["data"] == legacy
    assert client.complete(request).data == {"description": "valid"}
    assert client.complete(request).source == "cache"


def test_vlm_cache_key_tracks_sent_options(tmp_path, mock_auth):
    """전송한 옵션으로만 캐시 키를 계산하고 요청의 기본 옵션을 보존한다."""
    payloads = []

    def transport(_url, body, _headers, _timeout):
        """전송 본문에 들어간 옵션을 기록한다."""
        payloads.append(json.loads(body))
        return _envelope({"kind": "other"})

    cache = vc.DiskCache(tmp_path)
    request = vc.VlmRequest("figure_observations", "prompt", options={"temperature": 0.25, "seed": 17})
    first = vc.OllamaCloudVlmClient(cache=cache, num_predict=100, allow_live=True,
                                    api_key_env=mock_auth[0], transport=transport)
    second = vc.OllamaCloudVlmClient(cache=cache, num_predict=200, allow_live=True,
                                     api_key_env=mock_auth[0], transport=transport)
    before = first.complete(request)
    after = second.complete(request)
    assert before.request_key != after.request_key
    assert after.request_key == replace(request, options=payloads[1]["options"], think=False).key()
    assert [body["options"] for body in payloads] == [{"temperature": 0.25, "seed": 17, "num_predict": n}
                                                     for n in (100, 200)]
    assert second.complete(replace(request, options={**request.options, "num_predict": 100})).source == "cache"
    assert len(payloads) == 2 and request.options == {"temperature": 0.25, "seed": 17}


def test_docling_cache_key_tracks_version(monkeypatch):
    """같은 Docling 설정도 버전이 달라지면 새 키를 사용한다."""
    settings = extract_docling.DoclingSettings()
    monkeypatch.setattr(extract_docling, "docling_version", lambda: "2.1.0")
    first = settings.key()
    assert first == settings.key()
    monkeypatch.setattr(extract_docling, "docling_version", lambda: "2.2.0")
    assert first != settings.key()


def test_dataset_reuses_legacy_once_and_refreshes_changed_revision(tmp_path):
    """기존 파일은 메타데이터로 등록하고 리비전과 해시가 달라지면 다시 받는다."""
    path = tmp_path / "data.jsonl"
    metadata = path.with_name("data.jsonl.meta.json")
    path.write_bytes(b"legacy bytes")
    old = "https://huggingface.co/datasets/org/repo/resolve/old/data.jsonl"
    new = old.replace("/old/", "/new/")
    requested = []

    def opener(request, *, timeout):
        """대상 리비전의 바이트를 반환한다."""
        requested.append(request.full_url)
        return io.BytesIO(b"new bytes")

    args = {"opener": opener, "sleep": lambda _: pytest.fail("재시도 없음")}
    assert fetch_corpus.fetch_file(old, path, **args)["status"] == "skipped_cached"
    assert json.loads(metadata.read_text(encoding="utf-8")) == {
        "url": old, "revision": "old", "sha256": sha256_bytes(b"legacy bytes"),
    }
    assert fetch_corpus.fetch_file(new, path, **args)["status"] == "ok"
    assert fetch_corpus.fetch_file(new, path, **args)["status"] == "skipped_cached"
    assert requested == [new]
    assert json.loads(metadata.read_text(encoding="utf-8")) == {
        "url": new, "revision": "new", "sha256": sha256_bytes(b"new bytes"),
    }
    path.write_bytes(b"changed bytes")
    assert fetch_corpus.fetch_file(new, path, **args)["status"] == "ok"
    assert requested == [new, new]


@pytest.mark.parametrize("location", ["https://ollama.com/moved", "https://other.example/moved", "http://ollama.com/moved"])
def test_ollama_redirect_is_an_error_without_followup(monkeypatch, mock_auth, location):
    """같은 호스트든 다른 호스트든 인증 요청을 이동하지 않는다."""
    requests = []
    auth_env, token = mock_auth

    class FakeHTTPS(HTTPSHandler):
        def https_open(self, request):
            """첫 응답으로 302를 반환한다."""
            requests.append((request.full_url, request.get_header("Authorization")))
            response = addinfourl(io.BytesIO(), {"Location": location}, request.full_url, 302)
            response.msg = token
            return response

    class FakeHTTP(HTTPHandler):
        def http_open(self, request):
            """HTTP로 이동하려는 경우 소켓을 열기 전에 실패한다."""
            pytest.fail("리다이렉트로 새 HTTP 요청이 생성되었습니다.")

    monkeypatch.setattr(vc.urllib.request, "build_opener",
                        lambda handler: build_opener(ProxyHandler({}), FakeHTTP(), FakeHTTPS(), handler))
    client = vc.OllamaCloudVlmClient(allow_live=True, api_key_env=auth_env,
                                     sleep=lambda _: pytest.fail("3xx 재시도 없음"))
    with pytest.raises(RuntimeError, match=r"HTTP 302$"):
        client.complete(vc.VlmRequest("figure_observations", "prompt"))
    assert requests == [("https://ollama.com/api/chat", "Bearer " + token)]


def test_vlm_retries_transient_status_and_transfer_errors(mock_auth, monkeypatch):
    """HTTP 날짜와 초 단위 Retry-After, 불완전 전송과 연결 오류를 재시도한다."""
    now = 1_800_000_000
    monkeypatch.setattr(vc.time, "time", lambda: now)
    url = "https://ollama.com/api/chat"
    failures = iter([
        HTTPError(url, 507, "temporary", {"Retry-After": formatdate(now + 30, usegmt=True)}, None),
        IncompleteRead(b"data", 5),
        URLError(ConnectionResetError()),
        HTTPError(url, 425, "temporary", {"Retry-After": "900"}, None),
        None,
    ])
    waits = []

    def transport(*_args):
        """오류를 차례로 발생시킨 뒤 정상 응답을 준다."""
        error = next(failures)
        if error:
            raise error
        return _envelope({"kind": "other"})

    client = vc.OllamaCloudVlmClient(allow_live=True, api_key_env=mock_auth[0], transport=transport, sleep=waits.append)
    assert client.complete(vc.VlmRequest("figure_observations", "prompt")).data == {"kind": "other"}
    assert waits == [30, 10, 20, 120]


def test_vlm_retries_when_short_response_declares_a_longer_length(monkeypatch, mock_auth):
    """Ollama 기본 전송에서 Content-Length 불일치가 다음 요청으로 이어진다."""
    body = _envelope({"kind": "other"})
    responses = iter([body[:5], body])
    waits = []

    class FakeOpener:
        def open(self, request, *, timeout):
            """전체 길이를 선언한 모의 HTTP 응답을 반환한다."""
            response = io.BytesIO(next(responses))
            response.headers = {"Content-Length": str(len(body))}
            return response

    monkeypatch.setattr(vc.urllib.request, "build_opener", lambda _handler: FakeOpener())
    client = vc.OllamaCloudVlmClient(allow_live=True, api_key_env=mock_auth[0], sleep=waits.append)
    assert client.complete(vc.VlmRequest("figure_observations", "prompt")).data == {"kind": "other"}
    assert waits == [5]


def test_vlm_rejects_invalid_auth_without_exposing_it(mock_auth, monkeypatch):
    """줄바꿈을 포함한 인증 값을 HTTP 헤더에 넣기 전에 거부한다."""
    auth_env, token = mock_auth
    monkeypatch.setenv(auth_env, token + "\ninvalid")
    client = vc.OllamaCloudVlmClient(allow_live=True, api_key_env=auth_env,
                                     transport=lambda *_: pytest.fail("인증 요청 없음"))
    with pytest.raises(vc.LiveCallBlocked) as error:
        client.complete(vc.VlmRequest("figure_observations", "prompt"))
    assert token not in str(error.value)


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_http_errors_are_immediate_in_both_clients(mock_auth, tmp_path, code):
    """영구 HTTP 오류는 재시도하지 않고 VLM 오류에 인증 값이 나오지 않는다."""
    auth_env, token = mock_auth
    waits = []
    url = "https://example.org/dataset"

    def fail(*_args, **_kwargs):
        """고정 상태 코드로 실패한다."""
        raise HTTPError(url, code, token, {"Retry-After": "100"}, None)

    client = vc.OllamaCloudVlmClient(allow_live=True, api_key_env=auth_env, transport=fail, sleep=waits.append)
    with pytest.raises(RuntimeError, match=rf"HTTP {code}$"):
        client.complete(vc.VlmRequest("figure_observations", "prompt"))
    result = fetch_corpus.fetch_file(url, tmp_path / "data", opener=fail, sleep=waits.append)
    assert result["status"] == "failed" and result["error"] == f"HTTP {code}" and waits == []


def test_corpus_retries_short_transfers_and_preserves_previous_file(tmp_path):
    """재시도 때 파일을 처음부터 쓰고 마지막 실패 뒤 이전 파일과 임시 파일 상태를 확인한다."""
    path = tmp_path / "data"
    path.write_bytes(b"previous")
    url = "https://example.org/dataset"
    responses = iter([TimeoutError(), HTTPError(url, 408, "temporary", {"Retry-After": "15"}, None), b"x", b"ok"])
    waits = []

    def opener(_request, *, timeout):
        """타임아웃, HTTP 오류, 짧은 응답, 정상 응답을 차례로 만든다."""
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        response = io.BytesIO(item)
        response.headers = {"Content-Length": "2"}
        return response

    assert fetch_corpus.fetch_file(url, path, force=True, opener=opener, sleep=waits.append)["status"] == "ok"
    assert waits == [5, 15, 20] and path.read_bytes() == b"ok"

    def incomplete(_request, *, timeout):
        """전송 실패를 반복한다."""
        raise IncompleteRead(b"a", 2)

    waits.clear()
    result = fetch_corpus.fetch_file(url, path, force=True, opener=incomplete, sleep=waits.append, max_retries=1)
    assert result["status"] == "failed" and waits == [5]
    assert path.read_bytes() == b"ok" and list(tmp_path.iterdir()) == [path]


def test_only_pdf_figure_labels_and_pdf_cells_are_numeric_evidence():
    """축 눈금·바깥 숫자·검색용 설명을 제외하고 수치 근거의 문서 ID를 유지한다."""
    client = vc.MockVlmClient({
        "figure_observations": lambda _: {"kind": "bar_chart", "data_labels": [
            {"series": "Sales", "category": "2025", "value": "100"},
            {"series": "Sales", "category": "2025", "value": "50"},
            {"series": "Exports", "value": "80"},
        ]},
        "figure_description": lambda _: {"description": "Sales 50"},
    })
    words = [{"text": text, "bbox": box} for text, box in [
        ("30", [0, 20, 12, 30]), ("40", [0, 35, 12, 45]),
        ("50", [0, 50, 12, 60]), ("Sales", [50, 50, 70, 60]), ("2025", [72, 50, 90, 60]),
        ("100", [92, 50, 105, 60]), ("Exports", [122, 50, 155, 60]), ("80", [157, 50, 167, 60]),
    ]]
    figure = VlmFigureAnalyzer(client).analyze(b"", figure_id="figure", page=1, bbox=[0, 0, 110, 110], pdf_words=words)
    assert [request.required_keys for request in client.requests] == [("kind",), ("description",)]
    labels = figure["observations"]
    assert labels[0]["verified_in_pdf"] is True
    assert labels[1]["verified_in_pdf"] is False
    assert labels[2]["verified_in_pdf"] is False
    table = empty_table("table", 1, [0, 0, 100, 100], "pdf_text")
    table["cells"] = [make_cell("table", 0, i, text, bbox=[i * 10, 0, i * 10 + 10, 10], word_ids=[f"w{i}"])
                      for i, text in enumerate(("△1,200", "2026 예상"))]
    doc = empty_document("source", "0" * 64, [1])
    doc["tables"].append(finalize_table(table))
    doc["figures"].append(figure)
    rows = evidence_rows(doc)
    assert all(row["doc_id"] == "source" for row in rows)
    assert [row["usable_as_number"] for row in rows] == [True, False, True, False, False, False]
    assert rows[3]["reason"] == "pdf_label_not_found"
    assert rows[4]["reason"] == "pdf_label_not_found"
    assert allowed_numbers_from_evidence(rows) == {"100", "-1200"}


@pytest.mark.parametrize("value_box, expected", [([30, 25, 40, 35], True), ([55, 10, 65, 20], True), (None, None)])
def test_pdf_label_verifies_a_located_value_without_nearby_series_text(value_box, expected):
    """다른 줄과 먼 값도 좌표로 확인하며 좌표가 없으면 판정을 보류한다."""
    client = vc.MockVlmClient({"figure_observations": lambda _: {
        "kind": "bar_chart", "data_labels": [{"series": "Sales", "value": "50"}],
    }})
    words = [{"text": "Sales", "bbox": [5, 10, 25, 20]}, {"text": "50", "bbox": value_box}]
    figure = VlmFigureAnalyzer(client, describe=False).analyze(
        b"", figure_id="figure", page=1, bbox=[0, 0, 110, 110], pdf_words=words,
    )
    assert figure["observations"][0].get("verified_in_pdf") is expected


def test_negative_answer_cannot_use_positive_evidence():
    """서로 다른 음수 표기를 같은 값으로 정규화하고 양수 근거와 구분한다."""
    evidence = [{"kind": "observation", "text": "2025 년 매출 100", "value": "100", "usable_as_number": True}]
    allowed = allowed_numbers_from_evidence(evidence)
    assert allowed == {"100"}
    assert ungrounded_numbers("100, −100, (100), △100", allowed) == ["-100", "-100", "-100"]
    assert ungrounded_numbers("−100, (100), △100", {"(100)"}) == []
