from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from mcp.server import MCPServer
from pydantic import ValidationError

from app.adapters.inbound.mcp.tools import ask as ask_tool
from app.application.answer_question import AnswerResult
from app.application.answer_response import AnswerCoverage
from app.domain.entities import RetrievedChunk
from app.schemas.ask import CitedChunk


def _chunk(adr_code: str, similarity: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        adr_code=adr_code,
        title=f"{adr_code} title",
        heading_path="Decision",
        content="content",
        similarity=similarity,
    )


class _FakeUseCase:
    """Stands in for AnswerQuestionUseCase -- no real embedder/DB/LLM
    involved, the same role _FakeUseCase plays via dependency_overrides in
    tests/api/test_ask.py."""

    def __init__(self, result: AnswerResult) -> None:
        self._result = result
        self.received: tuple[str, int] | None = None

    def execute(self, question: str, top_k: int = 5) -> AnswerResult:
        self.received = (question, top_k)
        return self._result


def _patch_use_case(
    monkeypatch: pytest.MonkeyPatch, fake_use_case: _FakeUseCase
) -> None:
    """Substitutes app.bootstrap.answer_question_use_case as _ask looks it
    up -- MCP tools have no Depends/dependency_overrides to lean on (see
    _ask's docstring in app.adapters.inbound.mcp.tools.ask), so the fake is
    wired in by monkeypatching the name directly."""

    @contextmanager
    def _fake_factory() -> Iterator[_FakeUseCase]:
        yield fake_use_case

    monkeypatch.setattr(ask_tool, "answer_question_use_case", _fake_factory)


def test_ask_returns_the_answer_coverage_and_cited_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk("ADR-0001")
    result = AnswerResult(
        answer="La respuesta es X.",
        chunks=[chunk],
        cited_chunks=[(1, chunk)],
        coverage=AnswerCoverage.FULL,
    )
    _patch_use_case(monkeypatch, _FakeUseCase(result))

    response = ask_tool._ask("¿Qué es X en el sistema?")

    assert response.answer == "La respuesta es X."
    assert response.coverage == AnswerCoverage.FULL
    assert response.below_similarity_threshold is False
    assert response.failure is None
    assert response.cited_chunks == [
        CitedChunk(id=1, adr_code="ADR-0001", heading_path="Decision", similarity=0.8)
    ]


def test_ask_cited_chunks_carry_their_own_id_even_with_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same bug this guards against as in tests/api/test_ask.py: a client
    matching an inline "[n]" back to a source by position breaks the
    moment the model skips an id -- see CitedChunk.id."""
    chunks = [_chunk(f"ADR-{i:04d}") for i in range(1, 6)]
    result = AnswerResult(
        answer="answer [1][3][5].",
        chunks=chunks,
        cited_chunks=[(1, chunks[0]), (3, chunks[2]), (5, chunks[4])],
        coverage=AnswerCoverage.FULL,
    )
    _patch_use_case(monkeypatch, _FakeUseCase(result))

    response = ask_tool._ask("¿Qué es X en el sistema?")

    assert [chunk.id for chunk in response.cited_chunks] == [1, 3, 5]


def test_ask_reports_below_similarity_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = AnswerResult(
        answer="No lo sé.", chunks=[], below_similarity_threshold=True
    )
    _patch_use_case(monkeypatch, _FakeUseCase(result))

    response = ask_tool._ask("¿Cuál es la receta de la tortilla?")

    assert response.below_similarity_threshold is True
    assert response.coverage is None
    assert response.cited_chunks == []


def test_ask_reports_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    result = AnswerResult(
        answer="",
        chunks=[_chunk("ADR-0002")],
        citations_valid=False,
        failure="truncated",
    )
    _patch_use_case(monkeypatch, _FakeUseCase(result))

    response = ask_tool._ask("¿Cómo sincroniza el sistema todo?")

    assert response.failure == "truncated"


def test_ask_passes_the_question_and_top_k_through_to_the_use_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_use_case = _FakeUseCase(AnswerResult(answer="ok", chunks=[]))
    _patch_use_case(monkeypatch, fake_use_case)

    ask_tool._ask("¿Qué es X en el sistema?", top_k=8)

    assert fake_use_case.received == ("¿Qué es X en el sistema?", 8)


def test_ask_rejects_an_empty_question(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_use_case(monkeypatch, _FakeUseCase(AnswerResult(answer="ok", chunks=[])))

    with pytest.raises(ValidationError):
        ask_tool._ask("")


def test_ask_rejects_a_too_long_question(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_use_case(monkeypatch, _FakeUseCase(AnswerResult(answer="ok", chunks=[])))

    with pytest.raises(ValidationError):
        ask_tool._ask("a" * 256)


def test_ask_logs_a_structured_line_via_the_shared_observability_helper(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """This was the actual gap: before routing through log_ask_call (see
    app.adapters.inbound.observability), the MCP `ask` tool logged nothing
    at all -- only the FastAPI route did. Same helper, same payload shape,
    now used by both."""
    chunk = _chunk("ADR-0001", similarity=0.73)
    result = AnswerResult(
        answer="La respuesta es X.",
        chunks=[chunk],
        cited_chunks=[(1, chunk)],
        coverage=AnswerCoverage.FULL,
    )
    _patch_use_case(monkeypatch, _FakeUseCase(result))

    with caplog.at_level(logging.INFO, logger="app.adapters.inbound.mcp.tools.ask"):
        ask_tool._ask("¿Qué es X en el sistema?")

    assert len(caplog.records) == 1
    payload = json.loads(caplog.records[0].message)
    assert payload["coverage"] == "full"
    assert payload["top1_similarity"] == 0.73
    assert payload["top_k"] == 8


def test_register_adds_the_ask_tool() -> None:
    mcp = MCPServer("test")

    ask_tool.register(mcp)

    tools = asyncio.run(mcp.list_tools())
    assert [tool.name for tool in tools] == ["ask"]
