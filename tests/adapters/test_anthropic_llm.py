from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.adapters.outbound.llm.anthropic_llm import AnthropicLLM
from app.core.config import Settings
from app.domain.ports import LLMTruncatedError


@dataclass
class _FakeTextBlock:
    text: str
    type: str = "text"


@dataclass
class _FakeUsage:
    output_tokens: int = 10
    input_tokens: int = 20


@dataclass
class _FakeMessage:
    content: list[_FakeTextBlock]
    stop_reason: str = "end_turn"
    usage: _FakeUsage = None

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = _FakeUsage()


class _FakeMessagesResource:
    def __init__(self, reply_text: str = "an answer") -> None:
        self._reply_text = reply_text
        self.received_kwargs: dict[str, object] | None = None

    def create(self, **kwargs: object) -> _FakeMessage:
        self.received_kwargs = kwargs
        return _FakeMessage(content=[_FakeTextBlock(text=self._reply_text)])


class _FakeAnthropicClient:
    def __init__(self, reply_text: str = "an answer") -> None:
        self.messages = _FakeMessagesResource(reply_text)


def test_generate_sends_system_user_model_and_max_tokens() -> None:
    client = _FakeAnthropicClient()
    llm = AnthropicLLM(client, model_name="fake-model", max_tokens=512)

    llm.generate(system_prompt="be terse", user_prompt="2+2?")

    assert client.messages.received_kwargs == {
        "model": "fake-model",
        "max_tokens": 512,
        "system": "be terse",
        "messages": [{"role": "user", "content": "2+2?"}],
    }


def test_generate_returns_the_concatenated_text_of_text_blocks() -> None:
    client = _FakeAnthropicClient(reply_text="4")
    llm = AnthropicLLM(client, model_name="fake-model", max_tokens=512)

    result = llm.generate(system_prompt="be terse", user_prompt="2+2?")

    assert result.text == "4"


def test_generate_returns_output_tokens_from_usage() -> None:
    class _MessagesResource:
        @staticmethod
        def create(**kwargs: object) -> _FakeMessage:
            return _FakeMessage(
                content=[_FakeTextBlock(text="4")], usage=_FakeUsage(output_tokens=7)
            )

    class _Client:
        messages = _MessagesResource()

    llm = AnthropicLLM(_Client(), model_name="fake-model", max_tokens=512)

    result = llm.generate(system_prompt="be terse", user_prompt="2+2?")

    assert result.output_tokens == 7


def test_generate_returns_input_tokens_from_usage() -> None:
    class _MessagesResource:
        @staticmethod
        def create(**kwargs: object) -> _FakeMessage:
            return _FakeMessage(
                content=[_FakeTextBlock(text="4")], usage=_FakeUsage(input_tokens=13)
            )

    class _Client:
        messages = _MessagesResource()

    llm = AnthropicLLM(_Client(), model_name="fake-model", max_tokens=512)

    result = llm.generate(system_prompt="be terse", user_prompt="2+2?")

    assert result.input_tokens == 13


def test_generate_ignores_non_text_blocks() -> None:
    mixed_message = _FakeMessage(
        content=[
            _FakeTextBlock(text="tool_use", type="tool_use"),
            _FakeTextBlock(text="real answer", type="text"),
        ]
    )

    class _ClientReturningMixedContent:
        class messages:
            @staticmethod
            def create(**kwargs: object) -> _FakeMessage:
                return mixed_message

    llm = AnthropicLLM(
        _ClientReturningMixedContent(),
        model_name="fake-model",
        max_tokens=512,
    )

    result = llm.generate(system_prompt="sys", user_prompt="q")

    assert result.text == "real answer"


def test_model_name_property_exposes_the_configured_model() -> None:
    llm = AnthropicLLM(_FakeAnthropicClient(), model_name="fake-model", max_tokens=512)

    assert llm.model_name == "fake-model"


def test_from_settings_wires_api_key_model_and_max_tokens(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_anthropic_init(self, *, api_key):
        captured["api_key"] = api_key

    import app.adapters.outbound.llm.anthropic_llm as anthropic_llm_module

    monkeypatch.setattr(anthropic_llm_module.Anthropic, "__init__", fake_anthropic_init)

    settings = Settings(
        _env_file=None,
        VECTOR_DB_URL="postgresql://test:test@localhost:5432/test",
        ANTHROPIC_API_KEY="setting-key",
        LLM_MODEL="claude-haiku-5-5",
        LLM_MAX_TOKENS=256,
    )

    llm = AnthropicLLM.from_settings(settings)

    assert captured["api_key"] == "setting-key"
    assert llm.model_name == "claude-haiku-5-5"
    assert llm._max_tokens == 256


# --- truncation (stop_reason == "max_tokens") -------------------------------


def test_generate_raises_llm_truncated_error_when_stop_reason_is_max_tokens() -> None:
    class _TruncatingMessagesResource:
        @staticmethod
        def create(**kwargs: object) -> _FakeMessage:
            return _FakeMessage(
                content=[_FakeTextBlock(text='{"answer": "el contexto de ADR-')],
                stop_reason="max_tokens",
                usage=_FakeUsage(output_tokens=1024),
            )

    class _TruncatingClient:
        messages = _TruncatingMessagesResource()

    llm = AnthropicLLM(_TruncatingClient(), model_name="fake-model", max_tokens=1024)

    with pytest.raises(LLMTruncatedError) as exc_info:
        llm.generate(system_prompt="sys", user_prompt="q")

    assert exc_info.value.partial_text == '{"answer": "el contexto de ADR-'
    assert exc_info.value.output_tokens == 1024


def test_generate_raises_llm_truncated_error_with_empty_partial_text_when_budget_went_to_a_non_text_block() -> (
    None
):
    """The hypothesis this guards: a reasoning-heavy question can spend the
    whole max_tokens budget on a non-"text" block, leaving nothing in
    content with type == "text" -- partial_text is "" in that case, not an
    error, and it's still reported as "truncated", never silently as an
    empty success."""

    class _TruncatingMessagesResource:
        @staticmethod
        def create(**kwargs: object) -> _FakeMessage:
            return _FakeMessage(
                content=[_FakeTextBlock(text="reasoning...", type="thinking")],
                stop_reason="max_tokens",
                usage=_FakeUsage(output_tokens=1024),
            )

    class _TruncatingClient:
        messages = _TruncatingMessagesResource()

    llm = AnthropicLLM(_TruncatingClient(), model_name="fake-model", max_tokens=1024)

    with pytest.raises(LLMTruncatedError) as exc_info:
        llm.generate(system_prompt="sys", user_prompt="q")

    assert exc_info.value.partial_text == ""


def test_generate_does_not_raise_when_stop_reason_is_end_turn() -> None:
    client = _FakeAnthropicClient(reply_text="a complete answer")
    llm = AnthropicLLM(client, model_name="fake-model", max_tokens=512)

    result = llm.generate(system_prompt="sys", user_prompt="q")

    assert result.text == "a complete answer"
