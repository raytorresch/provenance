from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator

from fastapi import APIRouter, Depends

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

    Emits one structured JSON log line per call (level INFO) with the
    operational signals that matter for this endpoint specifically --
    total_ms, token counts, coverage/failure/below_similarity_threshold,
    top1_similarity and top_k -- rather than a generic request-logging
    middleware: these fields only make sense in terms of AnswerResult,
    which a middleware sitting outside the route has no access to.
    """
    started_at = time.perf_counter()
    result = use_case.execute(body.question, top_k=body.top_k)
    total_ms = round((time.perf_counter() - started_at) * 1000, 1)

    logger.info(
        json.dumps(
            {
                "total_ms": total_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "coverage": result.coverage,
                "failure": result.failure,
                "below_similarity_threshold": result.below_similarity_threshold,
                "top1_similarity": result.chunks[0].similarity
                if result.chunks
                else None,
                "top_k": body.top_k,
            }
        )
    )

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
