"""RAG use case: retrieve chunks for a question, then ask an LLM to answer
citing only those chunks.

Composes RetrieveChunksUseCase rather than taking an embedder/repository of
its own -- the retrieval wiring (model, ChunkingConfig, NoChunksForConfigurationError)
already lives there, and duplicating it here is exactly the kind of drift
app.bootstrap was introduced to prevent.

Citations are never trusted on the model's word. build_answer_prompt asks
for {"answer": str, "cited": [ids], "coverage": "full"|"partial"|"none"}
(see app.application.answer_prompt); this use case parses that JSON and
runs validate_citations (see app.application.answer_response) to check,
deterministically, that every cited id is actually one of the retrieved
chunks. A malformed response (not JSON, or missing a key) is never
silently treated as a clean answer: citations_valid is set to False,
invalid_citations stays empty since there's nothing to check against, and
coverage stays None since there's no parsed judgment to report either.

"coverage" is the partial-answer policy: a question whose context only
partly answers it no longer has to collapse into either a full answer that
quietly papers over the gap, or a full "No lo sé" that throws away a real
partial answer. The model reports "partial" and says, in `answer`, both
what it could answer (citing it) and what it couldn't.

Two independent layers decide when the honest answer is "I don't know",
because neither alone is reliable:

1. A similarity threshold on the top-1 chunk, checked here before ever
   calling the LLM. Per scripts/retrieval_eval.py results
   (eval/results/*.csv), top-1 similarity for truly off-topic questions
   (sin_respuesta) tops out around 0.50, while every in-domain question --
   including the "negativa_dificil" hard negatives, which read like they
   belong to the ADRs but have no real answer in any of them -- scores
   0.56 or higher. So a threshold only filters obviously off-topic
   queries; it cannot tell a hard negative from a real answer, because
   their similarity ranges overlap (hard negatives 0.56-0.68 vs answerable
   questions 0.64-0.82 in that same eval run).
2. The system prompt's instruction (see app.application.answer_prompt) to
   answer "No lo sé" when the retrieved context doesn't actually contain
   the answer. This is what has to catch the hard negatives, since layer 1
   structurally can't.

DEFAULT_MIN_SIMILARITY=0.57 is picked from one eval run as a provisional
starting point (it sits just above the off-topic cluster), not a tuned
decision -- re-check it against eval/results/*.csv as the question set and
embedding model evolve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.application.answer_prompt import build_answer_prompt
from app.application.answer_response import (
    AnswerCoverage,
    MalformedAnswerResponseError,
    parse_answer_response,
    validate_citations,
)
from app.application.retrieve import RetrieveChunksUseCase
from app.domain.entities import RetrievedChunk
from app.domain.ports import LLMPort

DEFAULT_MIN_SIMILARITY = 0.57

# Returned without calling the LLM when the top-1 chunk is below
# min_similarity.
#
# KNOWN LIMITATION: this is a fixed Spanish string, unlike the LLM's own
# "No lo sé" (layer 2), which answers in the question's language because
# the model itself infers it. Layer 1 never calls the LLM, so there's
# nothing here to do that inference -- an English question below the
# threshold still gets "No lo sé." back. Fixing this properly means either
# a per-language message table keyed off a cheap language guess, or
# dropping layer 1's own message and only ever returning the LLM's,
# accepting the extra model call that was supposed to be avoided.
NO_ANSWER_MESSAGE = "No lo sé."


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    chunks: list[RetrievedChunk]
    # True when layer 1 (the similarity threshold) rejected the question
    # before the LLM was ever called; False when the LLM generated the
    # answer, including when the LLM itself said "No lo sé" (layer 2).
    below_similarity_threshold: bool = False
    # False means at least one id in "cited" didn't match a retrieved
    # chunk, or the LLM's response wasn't the expected JSON shape at all
    # (see MalformedAnswerResponseError). Defaults to True: layer 1 and an
    # empty "cited" both have nothing to invalidate.
    citations_valid: bool = True
    # The ids from "cited" that don't correspond to any retrieved chunk.
    # Always empty when citations_valid is True.
    invalid_citations: list[int] = field(default_factory=list)
    # The retrieved chunks the LLM actually cited, resolved from the valid
    # ids in "cited" (invalid ones are skipped, not index-error'd), in
    # citation order -- for a caller (a UI) to link straight to a source
    # instead of re-parsing `answer`.
    cited_chunks: list[RetrievedChunk] = field(default_factory=list)
    # The model's own judgment of how well the retrieved chunks answered
    # the question (see AnswerCoverage) -- the partial-answer policy: PARTIAL
    # lets the model answer the part the context supports, citing it, while
    # saying what it doesn't cover, instead of only ever being able to
    # answer fully or refuse fully. None when there's no model judgment to
    # report: layer 1 rejected the question before ever calling the LLM, or
    # the LLM's response didn't parse (see MalformedAnswerResponseError) --
    # distinct from AnswerCoverage.NONE, which *is* a value the model chose.
    coverage: AnswerCoverage | None = None


class AnswerQuestionUseCase:
    def __init__(
        self,
        retrieve: RetrieveChunksUseCase,
        llm: LLMPort,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> None:
        self._retrieve = retrieve
        self._llm = llm
        self._min_similarity = min_similarity

    def execute(self, question: str, top_k: int = 5) -> AnswerResult:
        chunks = self._retrieve.execute(question, top_k=top_k)

        if chunks and chunks[0].similarity < self._min_similarity:
            return AnswerResult(
                answer=NO_ANSWER_MESSAGE,
                chunks=chunks,
                below_similarity_threshold=True,
            )

        prompt = build_answer_prompt(question, chunks)
        raw = self._llm.generate(prompt.system, prompt.user)

        try:
            parsed = parse_answer_response(raw)
        except MalformedAnswerResponseError:
            # Surface the model's raw text as the answer, but never claim
            # citations_valid=True for a response that didn't even have a
            # "cited" field to check -- there's nothing to validate against.
            return AnswerResult(answer=raw, chunks=chunks, citations_valid=False)

        validation = validate_citations(parsed.cited, chunks)
        cited_chunks = [
            chunks[chunk_id - 1]
            for chunk_id in parsed.cited
            if 1 <= chunk_id <= len(chunks)
        ]
        return AnswerResult(
            answer=parsed.answer,
            chunks=chunks,
            citations_valid=validation.valid,
            invalid_citations=validation.invalid_citations,
            cited_chunks=cited_chunks,
            coverage=parsed.coverage,
        )
