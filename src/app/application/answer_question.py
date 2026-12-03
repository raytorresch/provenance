"""RAG use case: retrieve chunks for a question, then ask an LLM to answer
citing only those chunks.

Composes RetrieveChunksUseCase rather than taking an embedder/repository of
its own -- the retrieval wiring (model, ChunkingConfig, NoChunksForConfigurationError)
already lives there, and duplicating it here is exactly the kind of drift
app.bootstrap was introduced to prevent.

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

from dataclasses import dataclass

from app.application.answer_prompt import build_answer_prompt
from app.application.retrieve import RetrieveChunksUseCase
from app.domain.entities import RetrievedChunk
from app.domain.ports import LLMPort

DEFAULT_MIN_SIMILARITY = 0.57

# Returned without calling the LLM when the top-1 chunk is below
# min_similarity. Not language-matched to the question (unlike the LLM's
# own "No lo sé"): there's no model call here to infer the language from.
NO_ANSWER_MESSAGE = "No lo sé."


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    chunks: list[RetrievedChunk]
    # True when layer 1 (the similarity threshold) rejected the question
    # before the LLM was ever called; False when the LLM generated the
    # answer, including when the LLM itself said "No lo sé" (layer 2).
    below_similarity_threshold: bool = False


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
        answer = self._llm.generate(prompt.system, prompt.user)
        return AnswerResult(answer=answer, chunks=chunks)
