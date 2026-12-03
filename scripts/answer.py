from __future__ import annotations

import argparse
from pathlib import Path

from _eval_questions import DEFAULT_QUESTIONS_PATH, EvalQuestion, load_questions

from app.application.answer_question import (
    DEFAULT_MIN_SIMILARITY,
    AnswerQuestionUseCase,
    AnswerResult,
)
from app.application.answer_response import AnswerCoverage
from app.application.retrieve import NoChunksForConfigurationError
from app.bootstrap import answer_question_use_case
from app.domain.chunking import DEFAULT_MAX_CHARS, ChunkingConfig
from app.domain.entities import RetrievedChunk


def _print_chunks(header: str, chunks: list[RetrievedChunk]) -> None:
    print(header)
    for chunk in chunks:
        print(
            f"  [{chunk.adr_code} > {chunk.heading_path}] similarity={chunk.similarity:.4f}"
        )


def print_answer(result: AnswerResult) -> None:
    """"Sources" means "the chunks the answer actually cites", never "the
    chunks retrieval happened to return" -- printing all `result.chunks`
    under that header would make an unsupported or refused answer look
    backed by sources it never used. Chunks that were merely retrieved
    (layer 1 never reaching the LLM, or the LLM citing nothing) get their
    own, differently labeled section instead."""
    print(result.answer)

    if result.below_similarity_threshold:
        print("(layer 1: top-1 similarity below threshold, LLM was not called)")
        _print_chunks("Fragmentos consultados (no citados, el LLM no los vio):", result.chunks)
        return

    if not result.citations_valid:
        print(
            f"WARNING: citation check failed -- invalid ids {result.invalid_citations} "
            "(or the LLM's response wasn't the expected JSON at all)"
        )

    if result.coverage is AnswerCoverage.PARTIAL:
        print("(partial answer: the retrieved context only covered part of the question)")

    if result.cited_chunks:
        _print_chunks("Sources:", result.cited_chunks)
    else:
        _print_chunks(
            "Fragmentos consultados (ninguno citado en la respuesta):", result.chunks
        )


def run_single_query(use_case: AnswerQuestionUseCase, query: str, top_k: int) -> None:
    print_answer(use_case.execute(query, top_k=top_k))


def run_question_set(
    use_case: AnswerQuestionUseCase, questions: list[EvalQuestion], top_k: int
) -> None:
    """Loops the seed question set through AnswerQuestionUseCase, printing
    each generated answer and its sources -- a way to eyeball both
    "no sé" layers (the similarity threshold and the LLM's own refusal)
    across the same questions scripts/retrieve.py and
    scripts/retrieval_eval.py score at the retrieval level."""
    for index, eval_question in enumerate(questions, start=1):
        expected = "+".join(eval_question.expected_adr_codes) or "none"
        print(
            f"\n[{index}/{len(questions)}] "
            f"({eval_question.type}/{eval_question.language}, expected={expected}) "
            f"{eval_question.question}"
        )
        print_answer(use_case.execute(eval_question.question, top_k=top_k))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer a question (or a seed question set) from retrieved ADR chunks."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="A single question to answer. Omit when using --questions.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        nargs="?",
        const=DEFAULT_QUESTIONS_PATH,
        default=None,
        help=(
            "Answer every question in a questions JSON file (eval/questions.json "
            f"format) instead of a single QUERY. Bare --questions defaults to "
            f"{DEFAULT_QUESTIONS_PATH}. Mutually exclusive with QUERY."
        ),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument(
        "--contextual-header",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Must match the strategy used at ingestion time, or nothing matches.",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=DEFAULT_MIN_SIMILARITY,
        help=(
            "Layer 1: top-1 similarity below this skips the LLM call and "
            f"returns a fixed no-answer message. Default {DEFAULT_MIN_SIMILARITY} "
            "is provisional -- see app.application.answer_question."
        ),
    )
    args = parser.parse_args()

    if (args.query is None) == (args.questions is None):
        parser.error("Provide exactly one of QUERY or --questions.")

    chunking = ChunkingConfig(
        max_chars=args.max_chars, contextual_header=args.contextual_header
    )

    try:
        with answer_question_use_case(
            chunking, min_similarity=args.min_similarity
        ) as use_case:
            if args.questions is not None:
                run_question_set(use_case, load_questions(args.questions), args.top_k)
            else:
                run_single_query(use_case, args.query, args.top_k)
    except NoChunksForConfigurationError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
