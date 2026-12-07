"""Adaptador LLMPort sobre el SDK de Anthropic (Claude).

Esqueleto: implementa domain.ports.LLMPort generate(system_prompt,
user_prompt) delegando en client.messages.create. Modelo y max_tokens
vienen de Settings -- nada hardcodeado -- para poder comparar modelos en
el eval (scripts/retrieval_eval.py) sin tocar este archivo.

Sin `temperature`: el SDK instalado (anthropic>=2.16.0) ya no acepta ese
kwarg en Messages.create -- se quitó junto con top_p/top_k. No se fija la
versión a una anterior solo para recuperarlo.

Cada llamada loguea (nivel DEBUG) stop_reason, usage.output_tokens y los
tipos de bloque de content -- diagnóstico barato para el caso real que
motivó LLMTruncatedError: una pregunta compleja (multi_adr) hace que el
modelo gaste su presupuesto de max_tokens en razonamiento antes de llegar
al bloque de texto, y lo que se filtraba por `block.type == "text"`
desaparecía sin dejar rastro, dejando una respuesta vacía o cortada a
media frase que el parser JSON no podía distinguir de un fallo propio."""

from __future__ import annotations

import logging

from anthropic import Anthropic

from app.core.config import Settings
from app.domain.ports import LLMResponse, LLMTruncatedError

logger = logging.getLogger(__name__)


class AnthropicLLM:
    def __init__(
        self,
        client: Anthropic,
        model_name: str,
        max_tokens: int,
    ) -> None:
        self._client = client
        self._model_name = model_name
        self._max_tokens = max_tokens

    @classmethod
    def from_settings(cls, settings: Settings) -> AnthropicLLM:
        client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        return cls(
            client,
            model_name=settings.LLM_MODEL,
            max_tokens=settings.LLM_MAX_TOKENS,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        response = self._client.messages.create(
            model=self._model_name,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        # content es una lista de bloques (texto, thinking, tool_use, ...);
        # un generate() de solo texto no debería ver otra cosa además de
        # "text", pero se filtra por .type en lugar de asumir content[0].
        block_types = [block.type for block in response.content]
        text = "".join(block.text for block in response.content if block.type == "text")

        logger.debug(
            "AnthropicLLM.generate stop_reason=%s input_tokens=%s output_tokens=%s block_types=%s",
            response.stop_reason,
            response.usage.input_tokens,
            response.usage.output_tokens,
            block_types,
        )

        if response.stop_reason == "max_tokens":
            # Se agotó max_tokens antes de un final natural: `text` es lo
            # que alcanzó a salir (puede ser "" si el presupuesto se gastó
            # en bloques previos no-"text", p. ej. razonamiento). Nunca se
            # devuelve tal cual -- quien llama no podría distinguirlo de
            # una respuesta vacía o mal formada por otra razón.
            raise LLMTruncatedError(
                partial_text=text,
                output_tokens=response.usage.output_tokens,
                input_tokens=response.usage.input_tokens,
            )

        return LLMResponse(
            text=text,
            output_tokens=response.usage.output_tokens,
            input_tokens=response.usage.input_tokens,
        )
