from __future__ import annotations

import json
import logging

from app.application.answer_question import AnswerResult


def log_ask_call(
    logger: logging.Logger,
    result: AnswerResult,
    *,
    top_k: int,
    total_ms: float,
) -> None:
    """One structured JSON log line (level INFO) per `ask` call, with the
    operational signals that matter for this use case specifically --
    total_ms, token counts, coverage/failure/below_similarity_threshold,
    top1_similarity and top_k -- rather than generic request-logging
    middleware: these fields only make sense in terms of AnswerResult,
    which a middleware sitting outside a route/tool has no access to.

    Shared by every inbound adapter that calls AnswerQuestionUseCase.execute()
    (currently the FastAPI route and the MCP tool) so the new surface --
    MCP today, whatever comes next -- doesn't silently fall outside
    observability the way the FastAPI-only version of this did.
    """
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
                "top_k": top_k,
            }
        )
    )
