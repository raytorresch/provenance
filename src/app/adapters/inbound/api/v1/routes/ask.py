from __future__ import annotations

import logging
import time
from collections.abc import Iterator

from fastapi import APIRouter, Depends

from app.adapters.inbound.observability import log_ask_call
from app.application.answer_question import AnswerQuestionUseCase
from app.bootstrap import answer_question_use_case
from app.schemas.ask import AskRequest, AskResponse, CitedChunk

router = APIRouter()
logger = logging.getLogger(__name__)


def get_answer_question_use_case() -> Iterator[AnswerQuestionUseCase]:
    """Adapts app.bootstrap.answer_question_use_case (a @contextmanager
    factory, not a generator function) into a FastAPI yield-dependency: a
    plain generator FastAPI recognizes and runs as `with ...: yield ...`,
    closing the use case's own engine/session once the request is done.
    Depends(get_answer_question_use_case) is what tests override via
    app.dependency_overrides to inject a fake use case instead of hitting a
    real database/LLM."""
    with answer_question_use_case() as use_case:
        yield use_case


@router.post("", response_model=AskResponse, status_code=200)
def ask(
    body: AskRequest,
    use_case: AnswerQuestionUseCase = Depends(get_answer_question_use_case),
) -> AskResponse:
    """Always a 200, even when AnswerResult reports below_similarity_threshold
    or a failure (truncated/empty/malformed, see app.application.answer_question):
    the HTTP request itself succeeded -- the use case ran and returned one
    of its documented, already-modeled outcomes, not a transport error. A
    5xx is reserved for what FastAPI's default exception handling already
    produces when execute() raises something unexpected instead (e.g. the
    LLM provider or the database is actually unreachable).

    Defined as a plain `def`, not `async def`: execute() is a blocking call
    (sync SQLAlchemy session, sync Anthropic client) -- FastAPI runs a sync
    path operation function in a worker thread instead of blocking the
    event loop on it.

    Emits one structured JSON log line per call via log_ask_call (see
    app.adapters.inbound.observability) -- shared with the MCP `ask` tool
    so this endpoint isn't the only inbound surface with observability.
    """
    started_at = time.perf_counter()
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
