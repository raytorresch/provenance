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

A response can also parse perfectly and still break the prompt's own
contract: coverage="none" ("nothing in the context answers this") with a
non-empty "cited" (observed in practice -- a "No lo sé" that still listed
sources; build_answer_prompt rule 3 says "cited" must be empty in that
case). This is flagged separately as AnswerResult.contract_violation,
not folded into citations_valid/invalid_citations: those two are
specifically about reference integrity (does an id correspond to a real
retrieved chunk at all -- a hallucinated reference), and in practice
every contract-violation case observed so far cites an id that *is* in
range -- the model pointing at the fragment it read while explaining
what doesn't cover the question, not inventing one. Measured on a real
eval run: 0 out-of-range ids across every contract-violation row.
Forcing citations_valid=False for all of them would misreport a
"the model explained itself" case as a reference-integrity failure.

Before any of that parsing happens, generate()'s raw output can already be
unusable in three different ways, each with a different cause -- collapsing
them into one generic "citations_valid=False" would hide which one
happened and so which fix applies (see AnswerResult.failure):
- "truncated": LLMTruncatedError (see app.domain.ports) -- the provider
  hit its max_tokens budget before finishing. Seen in practice on
  multi_adr questions: the model spends tokens on reasoning before the
  final text block, and a tight budget cuts the JSON off mid-object. Fix:
  raise LLM_MAX_TOKENS (see app.core.config), or shorten the prompt.
- "empty": generate() returned "" (or whitespace) with no error -- e.g.
  the whole budget went to a non-"text" content block. A fix for this
  looks the same as for "truncated" but the two are kept distinct because
  they're detected differently (one is an adapter-raised error, the other
  a return value) and an "empty" that *isn't* also hitting max_tokens would
  point at a different bug.
- "malformed": non-empty text that still isn't the {"answer", "cited",
  "coverage"} JSON shape (see MalformedAnswerResponseError) -- a prompt or
  model-compliance problem, not a budget one.

AnswerResult.output_tokens and .input_tokens are carried through from
LLMResponse (or LLMTruncatedError, on the "truncated" path) on every
branch that actually reached generate() -- real per-call cost data,
useful for comparing how many tokens different question types need,
unlike the provider's raw stop_reason (see app.domain.ports.LLMResponse
for why that one isn't exposed here).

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
from typing import Literal

from app.application.answer_prompt import build_answer_prompt
from app.application.answer_response import (
    AnswerCoverage,
    MalformedAnswerResponseError,
    parse_answer_response,
    validate_citations,
)
from app.application.retrieve import RetrieveChunksUseCase
from app.domain.entities import RetrievedChunk
from app.domain.ports import LLMPort, LLMTruncatedError

# Three distinct ways generate()'s raw output can be unusable, instead of
# all three collapsing into one generic "citations_valid=False": each has
# a different cause and a different fix (raise LLM_MAX_TOKENS vs. a prompt
# problem vs. the model dropping the ball entirely).
AnswerFailure = Literal["truncated", "empty", "malformed"]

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
    # The raw "cited" list exactly as the model returned it, valid and
    # invalid ids alike, in its original order -- unlike cited_chunks
    # (resolved, valid-only) or invalid_citations (invalid-only), this is
    # literally what the model said it cited, with nothing dropped or
    # resolved away. Empty whenever there was no parsed "cited" to report:
    # layer 1, or any of the three generate()-output failure modes.
    cited_ids: list[int] = field(default_factory=list)
    # The retrieved chunks the LLM actually cited, each paired with the id
    # it was cited under -- the same 1-based id "answer" uses inline (e.g.
    # "[7]") -- not just a plain list of RetrievedChunk. A caller matching
    # an inline "[n]" back to a source by *position* in this list breaks
    # the moment the model skips any id (e.g. cited=[1,2,3,5,6,7,8], no 4)
    # or an id is invalid and dropped: positions shift, so position n-1
    # stops meaning "[n]". Carrying the id alongside each chunk leaves
    # nothing for a caller to reconstruct, and so nothing to get wrong.
    # Invalid ids are skipped, not index-error'd, same as before; still in
    # citation order.
    cited_chunks: list[tuple[int, RetrievedChunk]] = field(default_factory=list)
    # The model's own judgment of how well the retrieved chunks answered
    # the question (see AnswerCoverage) -- the partial-answer policy: PARTIAL
    # lets the model answer the part the context supports, citing it, while
    # saying what it doesn't cover, instead of only ever being able to
    # answer fully or refuse fully. None when there's no model judgment to
    # report: layer 1 rejected the question before ever calling the LLM, or
    # the LLM's response didn't parse (see MalformedAnswerResponseError) --
    # distinct from AnswerCoverage.NONE, which *is* a value the model chose.
    coverage: AnswerCoverage | None = None
    # True when coverage is AnswerCoverage.NONE but "cited" was non-empty --
    # the model breaking build_answer_prompt rule 3 ("cited" must be empty
    # when coverage="none"). Orthogonal to citations_valid: this flags *that*
    # the model mixed a refusal with a citation, not *whether* the id it
    # cited is real -- a contract violation can have citations_valid=True
    # (the common case: a real, in-range fragment cited while explaining the
    # refusal) just as easily as False (an id that's both out of range and
    # alongside a "none" the model shouldn't have cited at all).
    contract_violation: bool = False
    # Which of the three ways generate()'s raw output was unusable, if any:
    # "truncated" (LLMTruncatedError -- hit max_tokens before finishing),
    # "empty" (generate() returned no text at all, e.g. the whole budget
    # went to a non-"text" block), or "malformed" (non-empty text that
    # still isn't the expected JSON shape). None for every other case,
    # including a successful parse with invalid citation ids -- that's a
    # citation-integrity problem, not a response-shape one.
    failure: AnswerFailure | None = None
    # How many output tokens this call cost, straight from LLMResponse /
    # LLMTruncatedError (see app.domain.ports) -- real per-call data,
    # unlike a raw provider stop_reason (nearly constant: "end_turn"
    # unless LLMTruncatedError already fired). None only when the LLM was
    # never called at all (below_similarity_threshold).
    output_tokens: int | None = None
    # How many input tokens this call cost (prompt + retrieved context),
    # straight from LLMResponse / LLMTruncatedError -- same provenance and
    # same None-only-when-the-LLM-was-never-called rule as output_tokens.
    input_tokens: int | None = None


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

    @property
    def embedding_model_name(self) -> str:
        return self._retrieve.model_name

    @property
    def llm_model_name(self) -> str:
        return self._llm.model_name

    def execute(self, question: str, top_k: int = 5) -> AnswerResult:
        chunks = self._retrieve.execute(question, top_k=top_k)

        if chunks and chunks[0].similarity < self._min_similarity:
            return AnswerResult(
                answer=NO_ANSWER_MESSAGE,
                chunks=chunks,
                below_similarity_threshold=True,
            )

        prompt = build_answer_prompt(question, chunks)

        try:
            llm_response = self._llm.generate(prompt.system, prompt.user)
        except LLMTruncatedError as exc:
            # exc.partial_text is whatever text came out before the budget
            # ran out -- possibly "" if it was all spent on a non-"text"
            # block. Either way it's not a usable answer: never pass it
            # through parse_answer_response, which would just report it as
            # "malformed" and hide the real cause (raise LLM_MAX_TOKENS).
            return AnswerResult(
                answer=exc.partial_text,
                chunks=chunks,
                citations_valid=False,
                failure="truncated",
                output_tokens=exc.output_tokens,
                input_tokens=exc.input_tokens,
            )

        raw = llm_response.text
        if not raw.strip():
            return AnswerResult(
                answer="",
                chunks=chunks,
                citations_valid=False,
                failure="empty",
                output_tokens=llm_response.output_tokens,
                input_tokens=llm_response.input_tokens,
            )

        try:
            parsed = parse_answer_response(raw)
        except MalformedAnswerResponseError:
            # Surface the model's raw text as the answer, but never claim
            # citations_valid=True for a response that didn't even have a
            # "cited" field to check -- there's nothing to validate against.
            return AnswerResult(
                answer=raw,
                chunks=chunks,
                citations_valid=False,
                failure="malformed",
                output_tokens=llm_response.output_tokens,
                input_tokens=llm_response.input_tokens,
            )

        # coverage="none" means the model judged that nothing in the
        # retrieved context answers the question -- build_answer_prompt
        # rule 3 says "cited" must then be empty. A non-empty "cited"
        # alongside "none" is flagged as contract_violation, but it is
        # NOT automatically a reference-integrity problem: citations_valid
        # below is still the real range check against `chunks`, run the
        # same way regardless of coverage. The two are independent signals.
        contract_violation = parsed.coverage is AnswerCoverage.NONE and bool(
            parsed.cited
        )

        validation = validate_citations(parsed.cited, chunks)
        cited_chunks = [
            (chunk_id, chunks[chunk_id - 1])
            for chunk_id in parsed.cited
            if 1 <= chunk_id <= len(chunks)
        ]
        return AnswerResult(
            answer=parsed.answer,
            chunks=chunks,
            citations_valid=validation.valid,
            invalid_citations=validation.invalid_citations,
            cited_chunks=cited_chunks,
            cited_ids=list(parsed.cited),
            coverage=parsed.coverage,
            contract_violation=contract_violation,
            output_tokens=llm_response.output_tokens,
            input_tokens=llm_response.input_tokens,
        )
