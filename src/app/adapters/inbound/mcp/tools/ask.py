from __future__ import annotations

import logging
import time
from typing import Annotated

from mcp.server import MCPServer
from pydantic import Field

from app.adapters.inbound.observability import log_ask_call
from app.bootstrap import answer_question_use_case
from app.schemas.ask import AskRequest, AskResponse, CitedChunk

logger = logging.getLogger(__name__)

# Shown to the calling model by the MCP client -- what the tool does, when
# to reach for it, and what shape of answer to expect, not how it's
# implemented. Kept short on purpose: this (plus each parameter's own
# description below) is what the model spends tokens reading before
# deciding whether and how to call the tool; implementation notes here
# would just be more of that budget spent on something that doesn't help
# it decide.
_DESCRIPTION = (
    "Answer a question about this system's architecture decisions (ADRs), "
    "using only the ingested ADR corpus as context. Use it when asked why "
    "or how an architectural decision was made, or about something "
    "specific the ADRs document. The answer cites its sources inline as "
    "[n], matching the numbered entries in the response's cited_chunks; "
    "if nothing retrieved actually answers the question, it says so "
    "instead of guessing."
)


# Implementation notes (not shown to the model -- see _DESCRIPTION above
# for that): the MCP mirror of POST /api/v1/ask (see
# app.adapters.inbound.api.v1.routes.ask). Same AnswerQuestionUseCase,
# wired the same way through app.bootstrap.answer_question_use_case,
# mapped through the same AskRequest/AskResponse/CitedChunk schemas, and
# logged through the same log_ask_call (see
# app.adapters.inbound.observability) -- nothing about question-answering
# or its observability is reimplemented here, only re-exposed over MCP's
# transport instead of HTTP.
#
# question/top_k are Annotated with the same min_length/max_length/ge/le
# AskRequest already enforces, duplicated rather than shared, so the JSON
# schema MCP publishes for this tool actually carries those bounds -- a
# caller otherwise only learns top_k must be 8-10 by first getting a
# ValidationError back, which is exactly what this was reworked to avoid.
# Keep these in sync with AskRequest (app.schemas.ask) by hand if either
# changes.
#
# AskRequest is still constructed below despite that duplication: an MCP
# client isn't guaranteed to enforce a published schema before calling, so
# this is the actual (reused, single-source) validation -- the Annotated
# bounds are only what the model sees in advance, not what enforces
# anything.
#
# Kept undecorated, with register() doing the @mcp.tool() wiring, instead
# of decorating _ask directly: MCP tools are plain functions with no
# Depends/dependency_overrides equivalent, so this is what keeps _ask
# unit-testable -- call it directly and monkeypatch
# answer_question_use_case, the same role _FakeUseCase plays via
# dependency_overrides in tests/api/test_ask.py.
def _ask(
    question: Annotated[
        str,
        Field(
            min_length=10,
            max_length=255,
            description="The question to answer, in Spanish or English.",
        ),
    ],
    top_k: Annotated[
        int,
        Field(
            ge=8,
            le=10,
            description="How many chunks to retrieve before answering.",
        ),
    ] = 8,
) -> AskResponse:
    body = AskRequest(question=question, top_k=top_k)
    started_at = time.perf_counter()
    with answer_question_use_case() as use_case:
        result = use_case.execute(body.question, top_k=body.top_k)
    total_ms = round((time.perf_counter() - started_at) * 1000, 1)

    log_ask_call(logger, result, top_k=body.top_k, total_ms=total_ms)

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
    mcp.tool(name="ask", description=_DESCRIPTION)(_ask)
