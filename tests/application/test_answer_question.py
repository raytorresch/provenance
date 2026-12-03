from __future__ import annotations

from app.application.answer_question import (
    NO_ANSWER_MESSAGE,
    AnswerQuestionUseCase,
)
from app.application.retrieve import RetrieveChunksUseCase
from app.domain.entities import RetrievedChunk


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
    def __init__(self, answer: str = "The answer.") -> None:
        self._answer = answer
        self.received_prompts: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return "fake-llm"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.received_prompts.append((system_prompt, user_prompt))
        return self._answer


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
    llm = _FakeLLM(answer="We use pgvector [ADR-0009 > Decision].")
    use_case = _make_use_case(chunks, llm)

    result = use_case.execute("why pgvector?")

    assert result.answer == "We use pgvector [ADR-0009 > Decision]."
    assert result.chunks == chunks


def test_execute_sends_the_llm_a_prompt_built_from_the_retrieved_chunks() -> None:
    chunks = [_chunk("ADR-0009")]
    llm = _FakeLLM()
    use_case = _make_use_case(chunks, llm)

    use_case.execute("why pgvector?")

    assert len(llm.received_prompts) == 1
    system_prompt, user_prompt = llm.received_prompts[0]
    assert "DATO" in system_prompt
    assert "[ADR-0009 > Decision]" in user_prompt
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
    assert llm.received_prompts == []


def test_execute_calls_the_llm_at_or_above_threshold() -> None:
    chunks = [_chunk("ADR-0001", similarity=0.57)]
    llm = _FakeLLM(answer="An answer.")
    use_case = _make_use_case(chunks, llm, min_similarity=0.57)

    result = use_case.execute("query")

    assert result.answer == "An answer."
    assert result.below_similarity_threshold is False
    assert len(llm.received_prompts) == 1
