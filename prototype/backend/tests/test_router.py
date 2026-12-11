from reportanchor.config import Settings
from reportanchor.router import build_n10_messages, trim_history


def test_trim_history_obeys_fifo_turn_and_character_budgets():
    history = [{"question": "q", "answer": f"{i:02d}"} for i in range(12)]
    assert trim_history(history, turns=8, chars=24000) == history[-8:]
    assert trim_history(history, turns=8, chars=5) == history[-1:]
    assert trim_history(history, turns=8, chars=6) == history[-2:]
    assert trim_history(history, turns=0, chars=24000) == []

    latest = {"question": "질문", "answer": "대답"}
    mixed = [history[0], {"question": "긴 질문", "answer": "긴 대답"}, latest, {"question": " ", "answer": ""}]
    assert trim_history(mixed, turns=8, chars=6) == [latest]
    assert trim_history(mixed, turns=8, chars=3) == []
    assert len(mixed) == 4


def test_handoff_is_only_in_system_message_after_grounding_rule():
    handoff = "인계 내용에만 있는 문장"
    history = [{"question": "앞에서 한 질문", "answer": "앞에서 받은 답변"}]
    messages = build_n10_messages("그 내용은요?", ["보고서"], history, handoff=handoff)

    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert [message["role"] for message in messages if handoff in message["content"]] == ["system"]
    system = messages[0]["content"]
    assert system.index("Use handoff memory only to resolve references.") < system.index(handoff)
    assert "re-verify them from the original sources" in system
    assert "needs_clarification, never general_chat" in system
    assert messages[2]["content"] == history[0]["answer"]


def test_context_defaults_and_environment_settings(monkeypatch):
    for key in ("REPORTANCHOR_CONTEXT_TURNS", "REPORTANCHOR_CONTEXT_CHARS"):
        monkeypatch.delenv(key, raising=False)
    defaults = Settings.from_env()
    assert (defaults.context_turns, defaults.context_chars) == (8, 24000)

    monkeypatch.setenv("REPORTANCHOR_CONTEXT_TURNS", "3")
    monkeypatch.setenv("REPORTANCHOR_CONTEXT_CHARS", "900")
    settings = Settings.from_env()
    assert (settings.context_turns, settings.context_chars) == (3, 900)
