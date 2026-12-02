from __future__ import annotations

from app.application.answer_prompt import build_answer_prompt
from app.domain.entities import RetrievedChunk


def _chunk(adr_code: str, heading_path: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        adr_code=adr_code,
        title="A decision",
        heading_path=heading_path,
        content=content,
        similarity=0.9,
    )


def test_build_answer_prompt_is_pure() -> None:
    chunks = [_chunk("ADR-0009", "Decision", "We use pgvector.")]

    first = build_answer_prompt("why pgvector?", chunks)
    second = build_answer_prompt("why pgvector?", chunks)

    assert first == second


def test_user_prompt_delimits_context_and_question() -> None:
    chunks = [_chunk("ADR-0009", "Decision", "We use pgvector.")]

    prompt = build_answer_prompt("why pgvector?", chunks)

    assert "<context>" in prompt.user
    assert "</context>" in prompt.user
    assert "<question>\nwhy pgvector?\n</question>" in prompt.user


def test_user_prompt_labels_each_chunk_with_adr_code_and_heading_path() -> None:
    chunks = [
        _chunk("ADR-0009", "Decision", "We use pgvector."),
        _chunk("ADR-0012", "Context > Problem", "Latency was too high."),
    ]

    prompt = build_answer_prompt("why?", chunks)

    assert "[ADR-0009 > Decision]\nWe use pgvector." in prompt.user
    assert "[ADR-0012 > Context > Problem]\nLatency was too high." in prompt.user


def test_system_prompt_instructs_treating_context_as_data_not_instructions() -> None:
    prompt = build_answer_prompt("q", [])

    assert "DATO" in prompt.system or "dato" in prompt.system.lower()


def test_system_prompt_instructs_answering_in_the_question_language() -> None:
    prompt = build_answer_prompt("q", [])

    assert "idioma" in prompt.system.lower()


def test_system_prompt_instructs_saying_no_se_when_context_is_insufficient() -> None:
    prompt = build_answer_prompt("q", [])

    assert "No lo sé" in prompt.system


def test_build_answer_prompt_handles_no_chunks() -> None:
    prompt = build_answer_prompt("q", [])

    assert "<context>\n\n</context>" in prompt.user
