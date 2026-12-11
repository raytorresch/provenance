from __future__ import annotations

import json
import logging

import pytest

from app.adapters.inbound.observability import log_ask_call
from app.application.answer_question import AnswerResult
from app.application.answer_response import AnswerCoverage
from app.domain.entities import RetrievedChunk


def _chunk(adr_code: str, similarity: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        adr_code=adr_code,
        title=f"{adr_code} title",
        heading_path="Decision",
        content="content",
        similarity=similarity,
    )


def test_log_ask_call_emits_one_json_line_with_the_operational_signals(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("test.observability")
    chunk = _chunk("ADR-0001", similarity=0.91)
    result = AnswerResult(
        answer="La respuesta es X.",
        chunks=[chunk],
        cited_chunks=[(1, chunk)],
        coverage=AnswerCoverage.FULL,
        input_tokens=120,
        output_tokens=42,
    )

    with caplog.at_level(logging.INFO, logger="test.observability"):
        log_ask_call(logger, result, top_k=8, total_ms=123.4)

    assert len(caplog.records) == 1
    payload = json.loads(caplog.records[0].message)
    assert payload == {
        "total_ms": 123.4,
        "input_tokens": 120,
        "output_tokens": 42,
        "coverage": AnswerCoverage.FULL,
        "failure": None,
        "below_similarity_threshold": False,
        "top1_similarity": 0.91,
        "top_k": 8,
    }


def test_log_ask_call_reports_no_top1_similarity_without_chunks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("test.observability")
    result = AnswerResult(
        answer="No lo sé.", chunks=[], below_similarity_threshold=True
    )

    with caplog.at_level(logging.INFO, logger="test.observability"):
        log_ask_call(logger, result, top_k=8, total_ms=5.0)

    payload = json.loads(caplog.records[0].message)
    assert payload["top1_similarity"] is None
    assert payload["below_similarity_threshold"] is True
