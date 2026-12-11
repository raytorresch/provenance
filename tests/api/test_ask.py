from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.adapters.inbound.api.v1.routes.ask import get_answer_question_use_case
from app.application.answer_question import AnswerResult
from app.application.answer_response import AnswerCoverage
from app.domain.entities import RetrievedChunk
from app.main import create_app


def _chunk(adr_code: str, similarity: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        adr_code=adr_code,
        title=f"{adr_code} title",
        heading_path="Decision",
        content="content",
        similarity=similarity,
    )


class _FakeUseCase:
    """Stands in for AnswerQuestionUseCase via dependency_overrides -- no
    real embedder/DB/LLM involved, exactly what
    get_answer_question_use_case exists to make possible."""

    def __init__(self, result: AnswerResult) -> None:
        self._result = result
        self.received: tuple[str, int] | None = None

    def execute(self, question: str, top_k: int = 5) -> AnswerResult:
        self.received = (question, top_k)
        return self._result


def _client_with(fake_use_case: _FakeUseCase) -> TestClient:
    """Builds a fresh app per test via create_app() -- see app.main for why
    there's no module-level `app` to import directly -- so each test's
    dependency_overrides are isolated by construction, with no shared
    global state to reset between tests."""
    app = create_app()
    app.dependency_overrides[get_answer_question_use_case] = lambda: fake_use_case
    return TestClient(app)


def test_ask_returns_200_with_answer_coverage_and_cited_chunks() -> None:
    chunk = _chunk("ADR-0001")
    result = AnswerResult(
        answer="La respuesta es X.",
        chunks=[chunk],
        cited_chunks=[(1, chunk)],
        coverage=AnswerCoverage.FULL,
    )
    client = _client_with(_FakeUseCase(result))

    response = client.post("/api/v1/ask", json={"question": "¿Qué es X en el sistema?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "La respuesta es X."
    assert body["coverage"] == "full"
    assert body["below_similarity_threshold"] is False
    assert body["failure"] is None
    assert body["cited_chunks"] == [
        {
            "id": 1,
            "adr_code": "ADR-0001",
            "heading_path": "Decision",
            "similarity": 0.8,
        }
    ]


def test_ask_cited_chunks_carry_their_own_id_even_with_a_gap() -> None:
    """The bug this guards against: a client matching an inline "[n]" in
    `answer` back to a source by position in cited_chunks breaks the
    moment the model skips an id -- see CitedChunk.id and
    AnswerResult.cited_chunks in app.application.answer_question."""
    chunks = [_chunk(f"ADR-{i:04d}") for i in range(1, 6)]
    result = AnswerResult(
        answer="answer [1][3][5].",
        chunks=chunks,
        cited_chunks=[(1, chunks[0]), (3, chunks[2]), (5, chunks[4])],
        coverage=AnswerCoverage.FULL,
    )
    client = _client_with(_FakeUseCase(result))

    response = client.post("/api/v1/ask", json={"question": "¿Qué es X en el sistema?"})

    assert response.status_code == 200
    ids = [chunk["id"] for chunk in response.json()["cited_chunks"]]
    assert ids == [1, 3, 5]


def test_ask_reports_below_similarity_threshold_as_a_200() -> None:
    result = AnswerResult(
        answer="No lo sé.", chunks=[], below_similarity_threshold=True
    )
    client = _client_with(_FakeUseCase(result))

    response = client.post(
        "/api/v1/ask", json={"question": "¿Cuál es la receta de la tortilla?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["below_similarity_threshold"] is True
    assert body["coverage"] is None
    assert body["cited_chunks"] == []


def test_ask_reports_a_failure_as_a_200_not_a_5xx() -> None:
    """truncated/empty/malformed are already-modeled AnswerResult outcomes,
    not transport errors -- see the ask route's docstring for why this
    stays a 200 instead of a 502."""
    result = AnswerResult(
        answer="",
        chunks=[_chunk("ADR-0002")],
        citations_valid=False,
        failure="truncated",
    )
    client = _client_with(_FakeUseCase(result))

    response = client.post(
        "/api/v1/ask", json={"question": "¿Cómo sincroniza el sistema todo?"}
    )

    assert response.status_code == 200
    assert response.json()["failure"] == "truncated"


def test_ask_passes_the_question_and_top_k_through_to_the_use_case() -> None:
    fake_use_case = _FakeUseCase(AnswerResult(answer="ok", chunks=[]))
    client = _client_with(fake_use_case)

    client.post(
        "/api/v1/ask",
        json={"question": "¿Qué es X en el sistema?", "top_k": 8},
    )

    assert fake_use_case.received == ("¿Qué es X en el sistema?", 8)


def test_ask_rejects_an_empty_question_with_422() -> None:
    client = _client_with(_FakeUseCase(AnswerResult(answer="ok", chunks=[])))

    response = client.post("/api/v1/ask", json={"question": ""})

    assert response.status_code == 422


def test_ask_rejects_a_too_long_question_with_422() -> None:
    client = _client_with(_FakeUseCase(AnswerResult(answer="ok", chunks=[])))

    response = client.post("/api/v1/ask", json={"question": "a" * 256})

    assert response.status_code == 422


def test_ask_logs_a_structured_line_via_the_shared_observability_helper(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression guard: this route's logging goes through
    log_ask_call (see app.adapters.inbound.observability), shared with the
    MCP `ask` tool -- not reimplemented inline here."""
    chunk = _chunk("ADR-0001", similarity=0.73)
    result = AnswerResult(
        answer="La respuesta es X.",
        chunks=[chunk],
        cited_chunks=[(1, chunk)],
        coverage=AnswerCoverage.FULL,
    )
    client = _client_with(_FakeUseCase(result))

    with caplog.at_level(logging.INFO, logger="app.adapters.inbound.api.v1.routes.ask"):
        client.post("/api/v1/ask", json={"question": "¿Qué es X en el sistema?"})

    assert len(caplog.records) == 1
    payload = json.loads(caplog.records[0].message)
    assert payload["coverage"] == "full"
    assert payload["top1_similarity"] == 0.73
    assert payload["top_k"] == 8
