"""Ollama 추론 설정과 그림 수치의 3상태 검증을 오프라인에서 검사한다."""

import json
from dataclasses import replace

import pytest

from eval.table_vlm_proto import vlm_client as vc
from eval.table_vlm_proto.figures import observations_from_response


def test_think_and_default_num_predict_are_sent_and_keyed(tmp_path, monkeypatch):
    """기본 false, 명시적 true, 필드 생략의 전송 본문과 캐시를 구분한다."""
    monkeypatch.setenv("TVP_TEST_TOKEN", "mock-credential")
    payloads = []

    def transport(_url, body, _headers, _timeout):
        """보낼 JSON을 기록하고 정상 응답을 반환한다."""
        payloads.append(json.loads(body))
        return b'{"message":{"content":"{}"}}'

    cache = vc.DiskCache(tmp_path)
    request = vc.VlmRequest("figure_observations", "chart")
    params = {"cache": cache, "allow_live": True, "api_key_env": "TVP_TEST_TOKEN", "transport": transport}
    clients = [vc.OllamaCloudVlmClient(**params), vc.OllamaCloudVlmClient(**params, think=True),
               vc.OllamaCloudVlmClient(**params, think=None)]
    first = [client.complete(request) for client in clients]
    assert [item.source for item in first] == ["live", "live", "live"]
    assert [item.request_key for item in first] == [
        replace(request, options={"temperature": 0, "num_predict": 16384}, think=think).key()
        for think in (False, True, None)
    ]
    assert len({item.request_key for item in first}) == 3
    assert [payload.get("think") for payload in payloads] == [False, True, None]
    assert "think" not in payloads[-1]
    assert all(payload["options"]["num_predict"] == 16384 for payload in payloads)
    assert [client.complete(request).source for client in clients] == ["cache"] * 3
    assert len(payloads) == 3


@pytest.mark.parametrize("with_content", [True, False])
def test_invalid_length_response_keeps_diagnostic_counts_only(tmp_path, monkeypatch, with_content):
    """빈 본문과 생략된 본문에 대한 진단에서 추론 내용과 인증 값을 숨긴다."""
    token = "mock-credential"
    thinking = "private reasoning from transport"
    reason = "length" if with_content else "length " + token
    message = {"thinking": thinking}
    if with_content:
        message["content"] = ""
    payload = json.dumps({"message": message, "done_reason": reason, "eval_count": 16384}).encode()
    monkeypatch.setenv("TVP_TEST_TOKEN", token)
    cache = vc.DiskCache(tmp_path)
    client = vc.OllamaCloudVlmClient(cache=cache, allow_live=True, api_key_env="TVP_TEST_TOKEN",
                                     transport=lambda *_: payload)
    request = vc.VlmRequest("figure_observations", "chart", required_keys=("kind",))
    key = replace(request, options={**request.options, "num_predict": 16384}, think=False).key()
    with pytest.raises(vc.VlmResponseError, match=r"done_reason='length") as error:
        client.complete(request)
    record = cache.get(key + "_invalid")
    assert cache.get(key) is None
    assert record == {
        "task": request.task, "model": request.model, "raw_content": "",
        "done_reason": reason.replace(token, "[redacted]"), "eval_count": 16384,
        "thinking_chars": len(thinking), "content_chars": 0,
    }
    assert token not in str(error.value) and thinking not in str(error.value)
    assert client.stats.output_tokens == 16384


def test_bok_labels_survive_interleaved_numeric_axis_ticks():
    """BOK p0013_f03의 눈금과 사이에 끼인 데이터 라벨을 구분한다."""
    words = [{"text": value, "bbox": [x, y, x + width, y + 6]} for value, x, y, width in [
        ("0.55", 360.43, 327.56, 12.16),
        *[(f"{n / 10:.1f}", 366.16, 387.35 - i * 21.84, 8.05) for i, n in enumerate(range(0, 11, 2))],
        *[(f"{n:,}", 277.94, 387.35 - i * 21.84, 14.67) for i, n in enumerate(range(1100, 1601, 100))],
        ("43.3", 447.33, 288.92, 12.15), ("23.7", 447.33, 335.89, 12.15), ("39.7", 447.33, 304.24, 12.15),
        *[(str(n), 452.0, 388.43 - i * 22.25, 3.3 if n == 0 else 6.61) for i, n in enumerate(range(0, 51, 10))],
    ]]
    labels = ["0.55", "43.3", "23.7", "39.7", "50", "0.2", "1,300", "98"]
    observations = observations_from_response({"data_labels": [{"value": label} for label in labels]}, words)
    assert [item["verified_in_pdf"] for item in observations] == [True, True, True, True, False, False, False, False]


def test_kostat_raster_title_does_not_make_labels_checkable():
    """KOSTAT p0008_f01에 숫자 없는 PDF 제목만 있으면 확인을 보류한다."""
    words = [{"text": "<소득5분위별부채유형별규모>", "bbox": [355.44, 76.56, 492.4, 88.51]}]
    observations = observations_from_response({"data_labels": [{"value": "0.8"}, {"value": "7.2"}]}, words)
    assert all("verified_in_pdf" not in item for item in observations)


def test_tick_alignment_tolerance_and_percent_or_unit_labels():
    """어긋난 가로 눈금, 별도 값과 중복된 눈금, 공백과 단위가 있는 값을 대조한다."""
    words = [{"text": value, "bbox": box} for value, box in [
        ("0", [10, 90, 16, 96]), ("10", [30, 92, 36, 98]), ("20.09", [50, 91, 56, 97]),
        ("10", [34, 45, 40, 51]), ("77.5", [50, 64, 62, 70]), ("%", [63, 64, 67, 70]),
        ("1,200억 원", [68, 23, 80, 29]),
    ]]
    data = {"data_labels": [{"value": value} for value in ("0", "10", "20.09", "77.5 %", "1200 원")]}
    observations = observations_from_response(data, words)
    assert [item["verified_in_pdf"] for item in observations] == [False, True, False, True, True]
