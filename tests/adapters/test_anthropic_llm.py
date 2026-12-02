from __future__ import annotations

from dataclasses import dataclass

from app.adapters.outbound.llm.anthropic_llm import AnthropicLLM
from app.core.config import Settings


@dataclass
class _FakeTextBlock:
    text: str
    type: str = "text"


@dataclass
class _FakeMessage:
    content: list[_FakeTextBlock]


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


def test_generate_sends_system_user_model_temperature_and_max_tokens() -> None:
    client = _FakeAnthropicClient()
    llm = AnthropicLLM(client, model_name="fake-model", temperature=0.0, max_tokens=512)

    llm.generate(system_prompt="be terse", user_prompt="2+2?")

    assert client.messages.received_kwargs == {
        "model": "fake-model",
        "max_tokens": 512,
        "temperature": 0.0,
        "system": "be terse",
        "messages": [{"role": "user", "content": "2+2?"}],
    }


def test_generate_returns_the_concatenated_text_of_text_blocks() -> None:
    client = _FakeAnthropicClient(reply_text="4")
    llm = AnthropicLLM(client, model_name="fake-model", temperature=0.0, max_tokens=512)

    result = llm.generate(system_prompt="be terse", user_prompt="2+2?")

    assert result == "4"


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
        temperature=0.0,
        max_tokens=512,
    )

    result = llm.generate(system_prompt="sys", user_prompt="q")

    assert result == "real answer"


def test_model_name_property_exposes_the_configured_model() -> None:
    llm = AnthropicLLM(
        _FakeAnthropicClient(), model_name="fake-model", temperature=0.0, max_tokens=512
    )

    assert llm.model_name == "fake-model"


def test_from_settings_wires_api_key_model_temperature_and_max_tokens(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_anthropic_init(self, *, api_key):
        captured["api_key"] = api_key

    import app.adapters.outbound.llm.anthropic_llm as anthropic_llm_module

    monkeypatch.setattr(
        anthropic_llm_module.Anthropic, "__init__", fake_anthropic_init
    )

    settings = Settings(
        _env_file=None,
        VECTOR_DB_URL="postgresql://test:test@localhost:5432/test",
        ANTHROPIC_API_KEY="setting-key",
        LLM_MODEL="claude-haiku-5-5",
        LLM_TEMPERATURE=0.2,
        LLM_MAX_TOKENS=256,
    )

    llm = AnthropicLLM.from_settings(settings)

    assert captured["api_key"] == "setting-key"
    assert llm.model_name == "claude-haiku-5-5"
    assert llm._temperature == 0.2
    assert llm._max_tokens == 256
