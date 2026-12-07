from __future__ import annotations

import pytest

from app.application.answer_response import (
    AnswerCoverage,
    MalformedAnswerResponseError,
    ParsedAnswer,
    parse_answer_response,
    validate_citations,
)
from app.domain.entities import RetrievedChunk


def _chunk(adr_code: str) -> RetrievedChunk:
    return RetrievedChunk(
        adr_code=adr_code,
        title="A decision",
        heading_path="Decision",
        content="Some content.",
        similarity=0.9,
    )


# --- parse_answer_response -------------------------------------------------


def test_parse_answer_response_parses_plain_json() -> None:
    raw = '{"answer": "We use pgvector [1].", "cited": [1], "coverage": "full"}'

    result = parse_answer_response(raw)

    assert result == ParsedAnswer(
        answer="We use pgvector [1].", cited=[1], coverage=AnswerCoverage.FULL
    )


def test_parse_answer_response_strips_a_json_markdown_fence() -> None:
    raw = (
        '```json\n{"answer": "We use pgvector [1].", "cited": [1], '
        '"coverage": "full"}\n```'
    )

    result = parse_answer_response(raw)

    assert result == ParsedAnswer(
        answer="We use pgvector [1].", cited=[1], coverage=AnswerCoverage.FULL
    )


def test_parse_answer_response_strips_a_bare_markdown_fence() -> None:
    raw = '```\n{"answer": "answer", "cited": [], "coverage": "none"}\n```'

    result = parse_answer_response(raw)

    assert result == ParsedAnswer(
        answer="answer", cited=[], coverage=AnswerCoverage.NONE
    )


def test_parse_answer_response_accepts_an_empty_cited_list() -> None:
    raw = '{"answer": "No lo sé.", "cited": [], "coverage": "none"}'

    result = parse_answer_response(raw)

    assert result == ParsedAnswer(
        answer="No lo sé.", cited=[], coverage=AnswerCoverage.NONE
    )


def test_parse_answer_response_accepts_multiple_citations_in_any_order() -> None:
    raw = '{"answer": "answer", "cited": [3, 1], "coverage": "full"}'

    result = parse_answer_response(raw)

    assert result.cited == [3, 1]


def test_parse_answer_response_accepts_a_partial_coverage_answer() -> None:
    raw = (
        '{"answer": "ADR-0009 explica por qué pgvector [1], pero no dice '
        'nada sobre el plan de migración.", "cited": [1], '
        '"coverage": "partial"}'
    )

    result = parse_answer_response(raw)

    assert result.coverage == AnswerCoverage.PARTIAL


def test_parse_answer_response_raises_on_invalid_json() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response("not json at all")


def test_parse_answer_response_raises_when_the_json_is_not_an_object() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('["answer", "cited"]')


def test_parse_answer_response_raises_when_answer_is_missing() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"cited": [1]}')


def test_parse_answer_response_raises_when_answer_is_not_a_string() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": 123, "cited": []}')


def test_parse_answer_response_raises_when_cited_is_missing() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": "a"}')


def test_parse_answer_response_raises_when_cited_is_not_a_list() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": "a", "cited": 1}')


def test_parse_answer_response_raises_when_cited_contains_non_integers() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": "a", "cited": [1, "2"]}')


def test_parse_answer_response_raises_when_cited_contains_booleans() -> None:
    # bool is an int subclass in Python; [true] must not silently pass as [1].
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": "a", "cited": [true]}')


def test_parse_answer_response_raises_when_coverage_is_missing() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": "a", "cited": []}')


def test_parse_answer_response_raises_when_coverage_is_not_a_string() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": "a", "cited": [], "coverage": 1}')


def test_parse_answer_response_raises_when_coverage_is_not_a_known_value() -> None:
    with pytest.raises(MalformedAnswerResponseError):
        parse_answer_response('{"answer": "a", "cited": [], "coverage": "mostly"}')


# --- validate_citations -----------------------------------------------------


def test_validate_citations_is_valid_when_every_cited_id_was_retrieved() -> None:
    chunks = [_chunk("ADR-0001"), _chunk("ADR-0002")]

    result = validate_citations([1, 2], chunks)

    assert result.valid is True
    assert result.invalid_citations == []


def test_validate_citations_is_valid_with_no_citations() -> None:
    chunks = [_chunk("ADR-0001")]

    result = validate_citations([], chunks)

    assert result.valid is True
    assert result.invalid_citations == []


def test_validate_citations_is_valid_with_no_chunks_and_no_citations() -> None:
    result = validate_citations([], [])

    assert result.valid is True
    assert result.invalid_citations == []


def test_validate_citations_flags_an_id_above_the_retrieved_range() -> None:
    chunks = [_chunk("ADR-0001")]

    result = validate_citations([1, 2], chunks)

    assert result.valid is False
    assert result.invalid_citations == [2]


def test_validate_citations_flags_an_id_of_zero_or_negative() -> None:
    chunks = [_chunk("ADR-0001")]

    result = validate_citations([0, -1], chunks)

    assert result.valid is False
    assert result.invalid_citations == [0, -1]


def test_validate_citations_flags_any_citation_when_no_chunks_were_retrieved() -> None:
    result = validate_citations([1], [])

    assert result.valid is False
    assert result.invalid_citations == [1]
