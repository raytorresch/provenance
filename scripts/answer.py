from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from _eval_questions import (
    DEFAULT_QUESTIONS_PATH,
    EVAL_DIR,
    EvalQuestion,
    load_questions,
    sanitize_for_filename,
)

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

# Columns for the --questions CSV. "run" isn't optional: without `temperature`
# (see app.adapters.outbound.llm.anthropic_llm) repeated calls for the same
# question aren't guaranteed to agree, so a raw results file needs to say
# which repeat each row came from for a reader to recompute consistency
# (e.g. "refused 2/3") from the file itself, not just trust the printed
# summary.
_RESULTS_FIELDNAMES = [
    "question",
    "type",
    "language",
    "expected_adr_codes",
    "notes",
    "run",
    "layer",
    "refused",
    "coverage",
    "cited_adrs",
    "citations_valid",
    "failure",
    "answer_language_ok",
    "stop_reason",
]

# Cheap heuristic, not a real language detector: in this project's answers,
# Spanish text reliably contains at least one of these accented letters or
# punctuation marks (qué, cómo, está, ¿..?), while English prose about the
# same ADRs essentially never does. Good enough to catch the specific
# regression this column guards against (an answer ignoring the question's
# language) across dozens of runs without a real NLP dependency; not meant
# to classify arbitrary text.
_SPANISH_MARKERS = set("áéíóúñÁÉÍÓÚÑ¿¡")


def _looks_spanish(text: str) -> bool:
    return any(char in _SPANISH_MARKERS for char in text)


def _answer_language_ok(answer: str, language: str) -> bool:
    is_spanish = _looks_spanish(answer)
    return is_spanish if language == "es" else not is_spanish


def _is_refused(result: AnswerResult) -> bool:
    return result.below_similarity_threshold or result.coverage is AnswerCoverage.NONE


def _cited_adrs(result: AnswerResult) -> str:
    seen = dict.fromkeys(chunk.adr_code for chunk in result.cited_chunks)
    return "+".join(seen) if seen else "none"


def _stop_reason(result: AnswerResult) -> str:
    """Derived, not the literal value Anthropic's SDK reports -- LLMPort
    and AnswerResult intentionally don't leak that (a different provider
    wouldn't share Anthropic's exact vocabulary for it). The only
    distinction this adapter's contract actually surfaces is "did
    generate() hit its max_tokens budget", which is already
    failure="truncated"; every other completion is reported as the
    adapter's normal stop ("end_turn" for Anthropic)."""
    if result.below_similarity_threshold:
        return "n/a"
    return "max_tokens" if result.failure == "truncated" else "end_turn"


def _result_row(
    eval_question: EvalQuestion, run: int, result: AnswerResult
) -> dict[str, object]:
    return {
        "question": eval_question.question,
        "type": eval_question.type,
        "language": eval_question.language,
        "expected_adr_codes": "+".join(eval_question.expected_adr_codes) or "none",
        "notes": eval_question.notes,
        "run": run,
        "layer": "1" if result.below_similarity_threshold else "2",
        "refused": _is_refused(result),
        "coverage": result.coverage.value if result.coverage is not None else "n/a",
        "cited_adrs": _cited_adrs(result),
        "citations_valid": result.citations_valid,
        "failure": result.failure or "none",
        "answer_language_ok": _answer_language_ok(result.answer, eval_question.language),
        "stop_reason": _stop_reason(result),
    }


def default_results_path(
    chunking: ChunkingConfig,
    embedding_model: str,
    llm_model: str,
    top_k: int,
    repeat: int,
) -> Path:
    """Names the results file after the exact config that produced it
    (chunking strategy, embedding model, LLM model, top-k, repeat count),
    so sweeping any of those doesn't have one run silently overwrite
    another -- same reasoning as retrieval_eval.default_results_path."""
    strategy_part = sanitize_for_filename(chunking.strategy_label)
    embedding_part = sanitize_for_filename(embedding_model)
    llm_part = sanitize_for_filename(llm_model)
    filename = f"answers__{strategy_part}__{embedding_part}__{llm_part}__k{top_k}__x{repeat}.csv"
    return EVAL_DIR / "results" / filename


def save_results_table(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=_RESULTS_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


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
    (layer 1 never reaching the LLM, or the LLM citing nothing, including
    a coverage="none" response that cited something anyway -- see
    app.application.answer_question's contract-violation handling) get
    their own, differently labeled section instead.

    The three AnswerResult.failure modes (truncated/empty/malformed) are
    reported with distinct messages, not one generic "invalid ids (or...)"
    -- see app.application.answer_question for why each has a different
    likely fix."""
    if result.below_similarity_threshold:
        print(result.answer)
        print("(layer 1: top-1 similarity below threshold, LLM was not called)")
        _print_chunks("Fragmentos consultados (no citados, el LLM no los vio):", result.chunks)
        return

    if result.failure == "truncated":
        print("ERROR: LLM response was truncated (hit max_tokens before finishing).")
        print("-> raise LLM_MAX_TOKENS in .env, or shorten the prompt/context.")
        if result.answer:
            print(f"Partial text received: {result.answer!r}")
        _print_chunks("Fragmentos consultados (respuesta truncada):", result.chunks)
        return

    if result.failure == "empty":
        print("ERROR: LLM returned no text content at all.")
        print("-> check content block types (e.g. all-reasoning, no \"text\" block).")
        _print_chunks("Fragmentos consultados (el LLM no devolvió texto):", result.chunks)
        return

    if result.failure == "malformed":
        print(f"ERROR: LLM response wasn't the expected JSON: {result.answer!r}")
        _print_chunks("Fragmentos consultados (respuesta no parseable):", result.chunks)
        return

    print(result.answer)

    if not result.citations_valid:
        print(f"WARNING: citation check failed -- invalid ids {result.invalid_citations}")

    if result.coverage is AnswerCoverage.PARTIAL:
        print("(partial answer: the retrieved context only covered part of the question)")

    if result.cited_chunks:
        _print_chunks("Sources:", result.cited_chunks)
    else:
        _print_chunks(
            "Fragmentos consultados (ninguno citado en la respuesta):", result.chunks
        )


def run_single_query(
    use_case: AnswerQuestionUseCase, query: str, top_k: int, repeat: int
) -> None:
    for run in range(1, repeat + 1):
        if repeat > 1:
            print(f"\n-- run {run}/{repeat} --")
        print_answer(use_case.execute(query, top_k=top_k))


def print_consistency_summary(
    index: int,
    total: int,
    eval_question: EvalQuestion,
    rows: list[dict[str, object]],
) -> None:
    """One compact line per question instead of the full answer/sources
    dump repeated `repeat` times -- with repeat=3 across 27 questions
    that's 81 full answers, unreadable as a terminal transcript. The CSV
    (see save_results_table) still has every individual run if one needs
    inspecting."""
    n = len(rows)
    refused_n = sum(1 for row in rows if row["refused"])
    valid_n = sum(1 for row in rows if row["citations_valid"])
    lang_ok_n = sum(1 for row in rows if row["answer_language_ok"])
    coverage_counts = dict(Counter(row["coverage"] for row in rows))
    failure_counts = dict(Counter(row["failure"] for row in rows))
    expected = "+".join(eval_question.expected_adr_codes) or "none"

    print(
        f"\n[{index}/{total}] ({eval_question.type}/{eval_question.language}, "
        f"expected={expected}) {eval_question.question}"
    )
    if eval_question.notes:
        print(f"  note: {eval_question.notes}")
    print(
        f"  refused {refused_n}/{n} | coverage {coverage_counts} | "
        f"citations_valid {valid_n}/{n} | lang_ok {lang_ok_n}/{n} | failure {failure_counts}"
    )


def run_question_set(
    use_case: AnswerQuestionUseCase,
    questions: list[EvalQuestion],
    top_k: int,
    repeat: int,
) -> list[dict[str, object]]:
    """Runs every question `repeat` times (see main()'s --repeat for why),
    prints a per-question consistency summary, and returns every
    individual run as a flat list of CSV rows for save_results_table."""
    all_rows: list[dict[str, object]] = []
    for index, eval_question in enumerate(questions, start=1):
        rows = [
            _result_row(eval_question, run, use_case.execute(eval_question.question, top_k=top_k))
            for run in range(1, repeat + 1)
        ]
        print_consistency_summary(index, len(questions), eval_question, rows)
        all_rows.extend(rows)
    return all_rows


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
            f"{DEFAULT_QUESTIONS_PATH}. Mutually exclusive with QUERY. Always "
            "saves a CSV (see --output)."
        ),
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help=(
            "Run each question this many times. Without `temperature` "
            "(see app.adapters.outbound.llm.anthropic_llm) a single run can't "
            "tell a flaky answer from a reliable one -- default 3."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Only used with --questions. Defaults to "
            "eval/results/answers__<strategy>__<embed-model>__<llm-model>__"
            "k<top_k>__x<repeat>.csv."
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
                questions = load_questions(args.questions)
                rows = run_question_set(use_case, questions, args.top_k, args.repeat)
                output_path = args.output or default_results_path(
                    chunking,
                    use_case.embedding_model_name,
                    use_case.llm_model_name,
                    args.top_k,
                    args.repeat,
                )
                save_results_table(rows, output_path)
                print(f"\nResults saved to {output_path}")
            else:
                run_single_query(use_case, args.query, args.top_k, args.repeat)
    except NoChunksForConfigurationError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
