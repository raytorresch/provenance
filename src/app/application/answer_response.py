"""Parseo y validación deterministas de la respuesta JSON del LLM.

build_answer_prompt (ver app.application.answer_prompt) le pide al modelo
{"answer": str, "cited": [ids], "coverage": "full"|"partial"|"none"}, donde
cada id es la posición 1-based de un chunk dentro del bloque <context> que
se le dio -- el mismo orden en que RetrieveChunksUseCase los devuelve.
parse_answer_response y validate_citations son funciones puras: sin I/O,
sin efectos secundarios, mismo resultado para el mismo input.

Esto reemplaza "confiar en el prompt" -- pedirle al modelo que cite y
asumir que lo hace, y que cita chunks reales -- por una verificación
determinista: cited ⊆ {1..N}. También reemplaza recuperar citas con un
regex sobre texto libre (frágil: el modelo tendría que reproducir
"[ADR-XXXX > ruta de encabezado]" al carácter) por copiar un entero
pequeño que ya tiene delante, mucho más difícil de desacertar.

"coverage" es la política de respuesta parcial: en vez de que el modelo
solo pueda responder del todo o decir "No lo sé" del todo, puede declarar
que el contexto cubre la pregunta a medias ("partial") y aun así citar lo
que sí respondió, en vez de forzar un "No lo sé" total que descarta
información real, o una respuesta completa que disimula el hueco.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from app.domain.entities import RetrievedChunk

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class AnswerCoverage(StrEnum):
    """Qué tan bien los chunks recuperados responden la pregunta, según el
    propio modelo. FULL y NONE son los dos extremos que ya existían
    (responder del todo, o el "No lo sé" de la capa 2); PARTIAL es la
    política de respuesta parcial: el contexto responde solo una parte, y
    "answer" debe decir cuál, citando, y decir también qué parte no cubre
    -- no una u otra cosa en silencio."""

    FULL = "full"
    PARTIAL = "partial"
    NONE = "none"


class MalformedAnswerResponseError(ValueError):
    """El texto crudo del LLM no es el objeto JSON {"answer": str, "cited":
    [int, ...], "coverage": "full"|"partial"|"none"} que build_answer_prompt
    pidió -- ni siquiera parsea como JSON, o le falta una clave, o alguna
    tiene el tipo o el valor equivocado."""


@dataclass(frozen=True)
class ParsedAnswer:
    answer: str
    cited: list[int]
    coverage: AnswerCoverage


def _strip_code_fence(raw: str) -> str:
    """La instrucción pide JSON puro, sin markdown, y el modelo la sigue la
    mayoría de las veces -- pero ocasionalmente igual envuelve la salida en
    un fence ```json ... ```. Se pela solo ese fence en vez de fallar toda
    la respuesta por eso."""
    stripped = raw.strip()
    return _CODE_FENCE_RE.sub("", stripped).strip()


def parse_answer_response(raw: str) -> ParsedAnswer:
    """Parsea el JSON crudo que devuelve LLMPort.generate(). Lanza
    MalformedAnswerResponseError si no es JSON, si no es un objeto, si le
    falta "answer" (str), "cited" (lista de enteros) o "coverage" (uno de
    AnswerCoverage) -- nunca intenta adivinar un valor por defecto para
    ninguna de las tres."""
    try:
        data = json.loads(_strip_code_fence(raw))
    except json.JSONDecodeError as exc:
        raise MalformedAnswerResponseError(
            f"LLM response is not valid JSON: {raw!r}"
        ) from exc

    if not isinstance(data, dict):
        raise MalformedAnswerResponseError(
            f"LLM response JSON is not an object: {raw!r}"
        )

    answer = data.get("answer")
    cited = data.get("cited")
    coverage = data.get("coverage")

    if not isinstance(answer, str):
        raise MalformedAnswerResponseError(
            f'LLM response is missing a string "answer": {raw!r}'
        )
    # bool es subclase de int en Python (isinstance(True, int) es True), así
    # que se excluye explícitamente: [true, false] no son ids válidos.
    if not isinstance(cited, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in cited
    ):
        raise MalformedAnswerResponseError(
            f'LLM response "cited" must be a list of integers: {raw!r}'
        )
    if not isinstance(coverage, str) or coverage not in set(AnswerCoverage):
        raise MalformedAnswerResponseError(
            f'LLM response "coverage" must be one of {[c.value for c in AnswerCoverage]}: {raw!r}'
        )

    return ParsedAnswer(answer=answer, cited=cited, coverage=AnswerCoverage(coverage))


@dataclass(frozen=True)
class CitationValidation:
    valid: bool
    invalid_citations: list[int]


def validate_citations(
    cited: Sequence[int], chunks: Sequence[RetrievedChunk]
) -> CitationValidation:
    """Verifica que cada id en `cited` corresponda a un chunk realmente
    recuperado: cited ⊆ {1..len(chunks)}, los mismos ids 1-based que
    build_answer_prompt asignó. Ningún chunk recuperado y ninguna cita es
    válido por vacuidad (nada que verificar, nada incorrecto)."""
    valid_ids = range(1, len(chunks) + 1)
    invalid = [cite for cite in cited if cite not in valid_ids]
    return CitationValidation(valid=not invalid, invalid_citations=invalid)
