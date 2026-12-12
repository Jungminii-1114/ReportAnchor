from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reportanchor.model_bridge import ManagedChatClient
from reportanchor.router import interpret
from rag.llm.response_schemas import verification_response_schema


@pytest.mark.parametrize("question", [
    "이 공고문을 사업 목적, 지원 규모, 사업 기간 중심으로 요약해 주세요.",
    "연차보고서의 전략 전반을 인력과 연구 성과 중심으로 요약해줘",
    "이 추진계획의 추진 방향을 경제, 투자, 기술 세 축으로 요약해 주세요.",
    "이 2쪽 게시물의 목차를 사업계획 검토, 비용 중심으로 요약해 주세요.",
    "해당 문서를 간단히 요약해줘",
])
def test_explicit_document_summary(question):
    reply = dict(route="T-01", requested_tools=["T-01"], summary_scope="none")
    result = interpret(reply, question, 1)
    assert result.route == result.executed_tool == "T-05" and result.ai_route == "T-01"
    assert interpret(reply, question, 0).route == "needs_clarification"


@pytest.mark.parametrize("question", [
    "이 보고서의 3장만 비용 중심으로 요약해줘", "2쪽에서 본 문서를 요약해줘",
    "사업 계획을 요약하고 2024년 금액도 따로 적어줘", "문서 요약은 빼고 비용을 알려줘",
    "이 보고서에서 비용은 얼마야?", "요약하지 말고 문서 전체에서 금액을 찾아줘",
])
def test_limited_or_mixed_scope(question):
    assert interpret(dict(route="T-01", requested_tools=["T-01"], summary_scope="none"), question, 1).route == "T-01"


@pytest.mark.parametrize("route,question,expected", [
    ("T-01", "총예산은 얼마인가?", "T-01"),
    ("T-03", "작년 대비 인건비가 얼마나 늘었어?", "T-03"),
    ("T-02", "내년 목표 기준을 충족하나요?", "T-02"),
    ("T-05", "모바일 신분증 발급은 몇 월이야?", "T-01"),
    ("T-05", "두 보고서가 무엇을 다루는지 각각 설명해줘.", "T-05"),
])
def test_scope_field_does_not_override_specific_task(route, question, expected):
    assert interpret(dict(route=route, summary_scope="whole"), question, 1).route == expected


def test_bounded_format_retry():
    manager = Mock()
    manager.get.return_value = SimpleNamespace(provider="local", model="test", base_url="http://localhost")
    client = ManagedChatClient(manager)
    messages = [dict(role="system", content="rules"), dict(role="user", content="original")]
    schema = verification_response_schema("id")
    valid = '{"claim_id":"id","verdict":"insufficient","reason":"unknown"}'
    manager.chat.side_effect = ["malformed", valid]
    assert client.chat(messages, response_format=schema) == valid
    assert manager.chat.call_count == 2 and messages[0]["content"] == "rules"
    assert manager.chat.call_args.args[0][-1] == messages[-1]
    for responses, count in [([valid], 1), (["{}", "{}"], 2), ([valid.replace('"id"', '"other"')], 1)]:
        manager.chat.reset_mock()
        manager.chat.side_effect = responses
        assert client.chat(messages, response_format=schema) == responses[-1]
        assert manager.chat.call_count == count
    manager.chat.reset_mock()
    manager.chat.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        client.chat(messages, response_format=schema)
    assert manager.chat.call_count == 1
