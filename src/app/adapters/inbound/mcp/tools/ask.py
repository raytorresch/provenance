from __future__ import annotations

from mcp.server import MCPServer

from app.bootstrap import answer_question_use_case
from app.schemas.ask import AskRequest, AskResponse, CitedChunk


def _ask(question: str, top_k: int = 8) -> AskResponse:
    """Answer a question against the ingested ADRs, citing only the
    retrieved chunks.

    The MCP mirror of POST /api/v1/ask (see
    app.adapters.inbound.api.v1.routes.ask): the exact same
    AnswerQuestionUseCase, wired the same way through
    app.bootstrap.answer_question_use_case, mapped through the same
    AskRequest/AskResponse/CitedChunk schemas. Nothing about
    question-answering is reimplemented here, only re-exposed over MCP's
    transport instead of HTTP.

    Validates through AskRequest instead of trusting question/top_k
    directly, reusing its min_length/max_length/ge/le constraints rather
    than duplicating them. Unlike the FastAPI route, there's no 422 to
    construct by hand: a ValidationError here just propagates out of the
    call, and MCP reports it as a tool error.

    Kept undecorated, with register() doing the @mcp.tool() wiring,
    instead of decorating _ask directly: MCP tools are plain functions
    with no Depends/dependency_overrides equivalent, so this is what
    keeps _ask unit-testable -- call it directly and monkeypatch
    answer_question_use_case, the same role _FakeUseCase plays via
    dependency_overrides in tests/api/test_ask.py.
    """
    body = AskRequest(question=question, top_k=top_k)
    with answer_question_use_case() as use_case:
        result = use_case.execute(body.question, top_k=body.top_k)

    return AskResponse(
        answer=result.answer,
        below_similarity_threshold=result.below_similarity_threshold,
        coverage=result.coverage,
        cited_chunks=[
            CitedChunk(
                id=chunk_id,
                adr_code=chunk.adr_code,
                heading_path=chunk.heading_path,
                similarity=chunk.similarity,
            )
            for chunk_id, chunk in result.cited_chunks
        ],
        failure=result.failure,
    )


def register(mcp: MCPServer) -> None:
    mcp.tool(name="ask")(_ask)
