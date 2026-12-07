from __future__ import annotations

import json

from app.application.answer_question import (
    NO_ANSWER_MESSAGE,
    AnswerQuestionUseCase,
)
from app.application.answer_response import AnswerCoverage
from app.application.retrieve import RetrieveChunksUseCase
from app.domain.entities import RetrievedChunk
from app.domain.ports import LLMResponse, LLMTruncatedError


def _chunk(adr_code: str, similarity: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        adr_code=adr_code,
        title="A decision",
        heading_path="Decision",
        content="We use pgvector.",
        similarity=similarity,
    )


class _FakeEmbedder:
    @property
    def model_name(self) -> str:
        return "fake-model"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text))]


class _FakeChunkSearchRepository:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def find_similar_chunks(
        self,
        query_embedding: list[float],
        model_name: str,
        chunking_strategy: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        return self._chunks


class _FakeLLM:
    """Returns `raw` verbatim if given, else the JSON encoding of
    answer/cited/coverage -- the shape AnswerQuestionUseCase expects from a
    real LLMPort. output_tokens/input_tokens default to arbitrary fixed
    values since most tests don't care about them; tests that do pass
    their own."""

    def __init__(
        self,
        answer: str = "The answer.",
        cited: list[int] | None = None,
        coverage: str = "full",
        raw: str | None = None,
        output_tokens: int = 42,
        input_tokens: int = 100,
    ) -> None:
        self._raw = (
            raw
            if raw is not None
            else json.dumps(
                {"answer": answer, "cited": cited or [], "coverage": coverage}
            )
        )
        self._output_tokens = output_tokens
        self._input_tokens = input_tokens
        self.received_prompts: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return "fake-llm"

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.received_prompts.append((system_prompt, user_prompt))
        return LLMResponse(
            text=self._raw,
            output_tokens=self._output_tokens,
            input_tokens=self._input_tokens,
        )


def _make_use_case(
    chunks: list[RetrievedChunk], llm: _FakeLLM, min_similarity: float | None = None
) -> AnswerQuestionUseCase:
    retrieve = RetrieveChunksUseCase(
        embedder=_FakeEmbedder(), repository=_FakeChunkSearchRepository(chunks)
    )
    kwargs = {} if min_similarity is None else {"min_similarity": min_similarity}
    return AnswerQuestionUseCase(retrieve=retrieve, llm=llm, **kwargs)


def test_execute_returns_the_llm_answer_and_the_retrieved_chunks() -> None:
    chunks = [_chunk("ADR-0009")]
    llm = _FakeLLM(answer="We use pgvector [1].", cited=[1])
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("why pgvector?")

    assert result.answer == "We use pgvector [1]."
    assert result.chunks == chunks


def test_execute_sends_the_llm_a_prompt_built_from_the_retrieved_chunks() -> None:
    chunks = [_chunk("ADR-0009")]
    llm = _FakeLLM()
    use_case = _make_use_case(chunks, llm)

    use_case.execute("why pgvector?")

    assert len(llm.received_prompts) == 1
    system_prompt, user_prompt = llm.received_prompts[0]
    assert "DATA" in system_prompt
    assert "[1] ADR-0009 > Decision" in user_prompt
    assert "<question>\nwhy pgvector?\n</question>" in user_prompt


def test_execute_forwards_top_k_to_retrieval() -> None:
    chunks = [_chunk("ADR-0001"), _chunk("ADR-0002")]
    llm = _FakeLLM()
    retrieve_calls: list[int] = []

    class _TrackingRepo(_FakeChunkSearchRepository):
        def find_similar_chunks(
            self,
            query_embedding: list[float],
            model_name: str,
            chunking_strategy: str,
            top_k: int = 5,
        ) -> list[RetrievedChunk]:
            retrieve_calls.append(top_k)
            return self._chunks

    retrieve = RetrieveChunksUseCase(
        embedder=_FakeEmbedder(), repository=_TrackingRepo(chunks)
    )
    use_case = AnswerQuestionUseCase(retrieve=retrieve, llm=llm)

    use_case.execute("query", top_k=2)

    assert retrieve_calls == [2]


def test_execute_returns_no_answer_message_without_calling_the_llm_below_threshold() -> (
    None
):
    chunks = [_chunk("ADR-0001", similarity=0.50)]
    llm = _FakeLLM()
    use_case = _make_use_case(chunks, llm, min_similarity=0.57)

    result = use_case.execute("receta de tortilla de patatas")

    assert result.answer == NO_ANSWER_MESSAGE
    assert result.below_similarity_threshold is True
    assert result.chunks == chunks
    assert result.citations_valid is True
    assert result.invalid_citations == []
    assert result.cited_chunks == []
    assert result.coverage is None
    assert llm.received_prompts == []


def test_execute_calls_the_llm_at_or_above_threshold() -> None:
    chunks = [_chunk("ADR-0001", similarity=0.57)]
    llm = _FakeLLM(answer="An answer.", cited=[1])
    use_case = _make_use_case(chunks, llm, min_similarity=0.57)

    result = use_case.execute("query")

    assert result.answer == "An answer."
    assert result.below_similarity_threshold is False
    assert len(llm.received_prompts) == 1


# --- citation validation ----------------------------------------------------


def test_execute_marks_citations_valid_when_every_cited_id_was_retrieved() -> None:
    chunks = [_chunk("ADR-0001"), _chunk("ADR-0002")]
    llm = _FakeLLM(answer="answer [1][2].", cited=[1, 2])
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.citations_valid is True
    assert result.invalid_citations == []
    assert result.cited_chunks == [(1, chunks[0]), (2, chunks[1])]
    assert result.cited_ids == [1, 2]


def test_execute_marks_citations_invalid_for_an_id_outside_the_retrieved_range() -> (
    None
):
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(answer="answer [1][3].", cited=[1, 3])
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.citations_valid is False
    assert result.invalid_citations == [3]
    # The valid id is still resolved, paired with its own id (1, not 3),
    # even though another one was invalid.
    assert result.cited_chunks == [(1, chunks[0])]
    # cited_ids keeps the invalid id too -- it's the raw "cited" the model
    # returned, not filtered down like cited_chunks or invalid_citations.
    assert result.cited_ids == [1, 3]


def test_execute_treats_an_empty_cited_list_as_valid() -> None:
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(answer="No lo sé.", cited=[], coverage="none")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.citations_valid is True
    assert result.invalid_citations == []
    assert result.cited_chunks == []


def test_execute_resolves_cited_chunks_in_citation_order() -> None:
    chunks = [_chunk("ADR-0001"), _chunk("ADR-0002")]
    llm = _FakeLLM(answer="answer", cited=[2, 1])
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.cited_chunks == [(2, chunks[1]), (1, chunks[0])]


def test_execute_pairs_each_cited_chunk_with_its_own_id_across_a_gap() -> None:
    """Real bug this guards against: with 5 retrieved chunks and
    cited=[1, 3, 5] (the model never cites id 2 or 4 -- an entirely normal
    "didn't need that one" skip, not an invalid id), a caller matching
    "[n]" in `answer` back to a source by *position* in cited_chunks would
    read position 1 (0-indexed) as "[2]" when it's actually id 3, and
    position 2 as "[3]" when it's actually id 5. Pairing each chunk with
    its real id, not just its position, is what makes that reconstruction
    unnecessary -- and impossible to get wrong."""
    chunks = [_chunk(f"ADR-{i:04d}") for i in range(1, 6)]
    llm = _FakeLLM(answer="answer [1][3][5].", cited=[1, 3, 5])
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.cited_chunks == [(1, chunks[0]), (3, chunks[2]), (5, chunks[4])]


def test_execute_falls_back_to_raw_text_and_invalid_citations_on_malformed_json() -> (
    None
):
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(raw="this is not json")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.answer == "this is not json"
    assert result.citations_valid is False
    assert result.invalid_citations == []
    assert result.cited_chunks == []
    assert result.coverage is None
    assert result.failure == "malformed"


# --- generate() failure modes (truncated/empty/malformed) ------------------


def test_execute_reports_truncated_failure_without_calling_the_parser() -> None:
    chunks = [_chunk("ADR-0001")]

    class _TruncatingLLM:
        @property
        def model_name(self) -> str:
            return "fake-llm"

        def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            raise LLMTruncatedError(
                partial_text='{"answer": "el contexto de ADR-',
                output_tokens=1024,
                input_tokens=200,
            )

    use_case = _make_use_case(chunks, _TruncatingLLM())

    result = use_case.execute("query")

    assert result.failure == "truncated"
    assert result.answer == '{"answer": "el contexto de ADR-'
    assert result.citations_valid is False
    assert result.cited_chunks == []
    assert result.coverage is None


def test_execute_reports_empty_failure_when_generate_returns_no_text() -> None:
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(raw="")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.failure == "empty"
    assert result.answer == ""
    assert result.citations_valid is False
    assert result.cited_chunks == []
    assert result.coverage is None


def test_execute_reports_empty_failure_for_whitespace_only_output() -> None:
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(raw="   \n  ")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.failure == "empty"


# --- partial-answer policy (coverage) ---------------------------------------


def test_execute_reports_full_coverage_from_the_llm() -> None:
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(answer="An answer [1].", cited=[1], coverage="full")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.coverage == AnswerCoverage.FULL


def test_execute_reports_partial_coverage_from_the_llm() -> None:
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(
        answer="ADR-0001 explica el qué [1], pero no el cuándo.",
        cited=[1],
        coverage="partial",
    )
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.coverage == AnswerCoverage.PARTIAL
    # A partial answer can still cite real chunks -- it isn't forced into
    # an empty "cited" the way a full refusal is.
    assert result.cited_chunks == [(1, chunks[0])]


def test_execute_reports_none_coverage_from_the_llms_own_no_se() -> None:
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(answer="No lo sé.", cited=[], coverage="none")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.coverage == AnswerCoverage.NONE


# --- coverage=none/cited contract violation ---------------------------------


def test_execute_flags_contract_violation_but_not_citations_valid_for_an_in_range_id() -> (
    None
):
    """The common real case: the model cites the fragment it actually read
    while explaining a refusal. That id is real (in range), so this is NOT
    a reference-integrity problem -- citations_valid stays True. Measured
    on a real eval run: every observed contract-violation row cited an
    in-range id, 0 hallucinated references among them."""
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(answer="No lo sé.", cited=[1], coverage="none")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.coverage == AnswerCoverage.NONE
    assert result.contract_violation is True
    assert result.citations_valid is True
    assert result.invalid_citations == []
    assert result.cited_chunks == [(1, chunks[0])]
    assert result.cited_ids == [1]


def test_execute_flags_both_contract_violation_and_invalid_citations_for_an_out_of_range_id() -> (
    None
):
    """The two flags are independent: an out-of-range id alongside
    coverage="none" is both a contract violation (shouldn't have cited at
    all) and a genuine reference-integrity problem (the id doesn't exist)."""
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(answer="No lo sé.", cited=[3], coverage="none")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.contract_violation is True
    assert result.citations_valid is False
    assert result.invalid_citations == [3]
    assert result.cited_chunks == []


def test_execute_does_not_flag_contract_violation_when_coverage_is_not_none() -> None:
    """The contract-violation check is specific to coverage=none -- a
    citation that's merely out of range on a full/partial answer still
    goes through the ordinary validate_citations path, unaffected."""
    chunks = [_chunk("ADR-0001")]
    llm = _FakeLLM(answer="answer [1][3].", cited=[1, 3], coverage="full")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("query")

    assert result.contract_violation is False
    assert result.citations_valid is False
    assert result.invalid_citations == [3]
    assert result.cited_chunks == [(1, chunks[0])]


# --- exposed model names (for eval CSV naming) ------------------------------


def test_embedding_model_name_exposes_the_retrieve_use_cases_embedder() -> None:
    chunks = [_chunk("ADR-0001")]
    use_case = _make_use_case(chunks, _FakeLLM())

    assert use_case.embedding_model_name == "fake-model"


def test_llm_model_name_exposes_the_llms_model_name() -> None:
    chunks = [_chunk("ADR-0001")]
    use_case = _make_use_case(chunks, _FakeLLM())

    assert use_case.llm_model_name == "fake-llm"
