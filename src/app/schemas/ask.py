from __future__ import annotations

from pydantic import BaseModel, Field

from app.application.answer_question import AnswerFailure
from app.application.answer_response import AnswerCoverage


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=10,
        max_length=255,
        description="Question to answer against the ingested ADRs, in Spanish or English.",
    )
    # 255 is a cap, not a tuned value: it bounds both LLM cost (a longer
    # question means a longer prompt) and the prompt-injection surface a
    # single request can carry, without requiring every real question seen
    # so far to fit much tighter than that.
    top_k: int = Field(
        8,
        ge=8,
        le=10,
        description="How many chunks to retrieve before answering.",
    )


class CitedChunk(BaseModel):
    # The 1-based id this chunk was cited under -- the same id `answer`'s
    # inline "[n]" markers refer to. Without this, a client has nothing
    # but position in cited_chunks to match "[n]" to a source, which is
    # wrong the moment the model skips any id: see
    # AnswerResult.cited_chunks in app.application.answer_question.
    id: int
    adr_code: str
    heading_path: str
    similarity: float


class AskResponse(BaseModel):
    answer: str
    # True when layer 1 (similarity threshold) rejected the question before
    # the LLM was ever called -- see AnswerResult in
    # app.application.answer_question.
    below_similarity_threshold: bool
    # None when there's no model judgment to report: below_similarity_threshold,
    # or a failure (see `failure` below) that never reached a parsed response.
    coverage: AnswerCoverage | None = None
    cited_chunks: list[CitedChunk] = Field(default_factory=list)
    # None on a normal answer. "truncated"/"empty"/"malformed" when
    # generate()'s raw output was unusable -- see AnswerFailure in
    # app.application.answer_question for what each one means. Still a 200
    # (see the ask route): the request was handled, this is a reported,
    # already-modeled outcome, not a transport error.
    failure: AnswerFailure | None = None
