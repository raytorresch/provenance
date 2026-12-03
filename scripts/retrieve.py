from __future__ import annotations

import argparse
from pathlib import Path

from _eval_questions import (
    DEFAULT_QUESTIONS_PATH,
    EvalQuestion,
    QuestionScore,
    load_questions,
    score_question,
)

from app.application.retrieve import (
    NoChunksForConfigurationError,
    RetrieveChunksUseCase,
)
from app.bootstrap import retrieve_use_case
from app.domain.chunking import DEFAULT_MAX_CHARS, ChunkingConfig
from app.domain.entities import RetrievedChunk


def print_top_chunks(chunks: list[RetrievedChunk]) -> None:
    if not chunks:
        # Only reachable with --top-k 0: any real configuration mismatch
        # is raised as NoChunksForConfigurationError before we get here.
        print("(top_k=0: no chunks requested)")
        return

    header = f"{'#':<3} {'adr_code':<12} {'similarity':<10} heading_path"
    print(header)
    print("-" * len(header))
    for rank, chunk in enumerate(chunks, start=1):
        print(
            f"{rank:<3} {chunk.adr_code:<12} {chunk.similarity:<10.4f} {chunk.heading_path}"
        )


def run_single_query(use_case: RetrieveChunksUseCase, query: str, top_k: int) -> None:
    print_top_chunks(use_case.execute(query, top_k=top_k))


def format_score(score: QuestionScore) -> str:
    if score.top1_correct == "n/a":
        return "Score: n/a (no expected ADR for this question)"
    verdict = "correct" if score.top1_correct else "miss"
    return (
        f"Score: top-1 {verdict} | first_hit_rank={score.first_hit_rank} "
        f"| recall@1={score.recall_at_1:.0%} | recall@3={score.recall_at_3:.0%} "
        f"| RR={score.reciprocal_rank:.2f}"
    )


def run_question_set(
    use_case: RetrieveChunksUseCase, questions: list[EvalQuestion], top_k: int
) -> None:
    """Loops the seed question set through retrieval, printing each top-k
    list plus a one-line score against expected_adr_codes -- the same
    scoring retrieval_eval.py uses, just inline and per-question instead of
    aggregated into a CSV/recall@k/MRR report."""
    for index, eval_question in enumerate(questions, start=1):
        expected = "+".join(eval_question.expected_adr_codes) or "none"
        print(
            f"\n[{index}/{len(questions)}] "
            f"({eval_question.type}/{eval_question.language}, expected={expected}) "
            f"{eval_question.question}"
        )
        chunks = use_case.execute(eval_question.question, top_k=top_k)
        print_top_chunks(chunks)
        print(format_score(score_question(chunks, eval_question.expected_adr_codes)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve the most similar ADR chunks for a question."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="A single question to retrieve chunks for. Omit when using --questions.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        nargs="?",
        const=DEFAULT_QUESTIONS_PATH,
        default=None,
        help=(
            "Run retrieval for every question in a questions JSON file "
            "(eval/questions.json format) instead of a single QUERY. Bare "
            f"--questions defaults to {DEFAULT_QUESTIONS_PATH}. Mutually "
            "exclusive with QUERY."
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
    args = parser.parse_args()

    if (args.query is None) == (args.questions is None):
        parser.error("Provide exactly one of QUERY or --questions.")

    chunking = ChunkingConfig(
        max_chars=args.max_chars, contextual_header=args.contextual_header
    )

    try:
        with retrieve_use_case(chunking) as use_case:
            if args.questions is not None:
                run_question_set(use_case, load_questions(args.questions), args.top_k)
            else:
                run_single_query(use_case, args.query, args.top_k)
    except NoChunksForConfigurationError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
