"""Adaptador LLMPort sobre el SDK de Anthropic (Claude).

Esqueleto: implementa domain.ports.LLMPort generate(system_prompt,
user_prompt) delegando en client.messages.create. Modelo, temperatura y
max_tokens vienen de Settings -- nada hardcodeado -- para poder comparar
modelos en el eval (scripts/retrieval_eval.py) sin tocar este archivo.
"""

from __future__ import annotations

from anthropic import Anthropic

from app.core.config import Settings


class AnthropicLLM:
    def __init__(
        self,
        client: Anthropic,
        model_name: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        self._client = client
        self._model_name = model_name
        self._temperature = temperature
        self._max_tokens = max_tokens

    @classmethod
    def from_settings(cls, settings: Settings) -> AnthropicLLM:
        client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        return cls(
            client,
            model_name=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.messages.create(
            model=self._model_name,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        # content es una lista de bloques (texto, tool_use, ...); un
        # generate() de solo texto no debería ver otra cosa, pero se filtra
        # por .type == "text" en lugar de asumir content[0].
        return "".join(
            block.text for block in response.content if block.type == "text"
        )
