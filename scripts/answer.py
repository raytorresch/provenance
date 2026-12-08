from __future__ import annotations

import argparse
import csv
import logging
import time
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
    "llm_model",
    "answer",
    "layer",
    "refused",
    "coverage",
    "cited_adrs",
    "cited_ids",
    "citations_valid",
    "contract_violation",
    "failure",
    "answer_language_ok",
    "input_tokens",
    "output_tokens",
    "latency_ms",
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
    seen = dict.fromkeys(chunk.adr_code for _, chunk in result.cited_chunks)
    return "+".join(seen) if seen else "none"


def _enable_llm_debug_logging() -> None:
    """Turns on just AnthropicLLM's own debug line (stop_reason,
    output_tokens, content block types -- see
    app.adapters.outbound.llm.anthropic_llm.generate) for --verbose.

    Deliberately not logging.basicConfig(level=logging.DEBUG): that would
    also enable the anthropic/httpx SDK's own request/response debug
    logging, which dumps the full prompt and response body on every call
    and buries the one line --verbose exists to show."""
    logger = logging.getLogger("app.adapters.outbound.llm.anthropic_llm")
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def _result_row(
    eval_question: EvalQuestion,
    run: int,
    result: AnswerResult,
    llm_model: str,
    latency_ms: float,
) -> dict[str, object]:
    return {
        "question": eval_question.question,
        "type": eval_question.type,
        "language": eval_question.language,
        "expected_adr_codes": "+".join(eval_question.expected_adr_codes) or "none",
        "notes": eval_question.notes,
        "run": run,
        "llm_model": llm_model,
        "answer": result.answer,
        "layer": "1" if result.below_similarity_threshold else "2",
        "refused": _is_refused(result),
        "coverage": result.coverage.value if result.coverage is not None else "n/a",
        "cited_adrs": _cited_adrs(result),
        "cited_ids": "+".join(str(i) for i in result.cited_ids) or "none",
        "citations_valid": result.citations_valid,
        "contract_violation": result.contract_violation,
        "failure": result.failure or "none",
        "answer_language_ok": _answer_language_ok(
            result.answer, eval_question.language
        ),
        # Both None only on a layer-1 refusal (below_similarity_threshold),
        # where the LLM was never called -- see AnswerResult.input_tokens /
        # .output_tokens. eval_report.py relies on "n/a" (not 0) here to
        # exclude those rows from cost/token stats instead of treating a
        # free, un-called request as a zero-token one.
        "input_tokens": result.input_tokens
        if result.input_tokens is not None
        else "n/a",
        "output_tokens": result.output_tokens
        if result.output_tokens is not None
        else "n/a",
        "latency_ms": latency_ms,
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


def _print_cited_chunks(
    header: str, cited_chunks: list[tuple[int, RetrievedChunk]]
) -> None:
    """Like _print_chunks, but prefixed with the id each chunk was cited
    under -- the same id `answer`'s inline "[n]" markers use. Without it,
    matching a printed line back to "[n]" in the answer means assuming
    position == id, which breaks the moment the model skips an id (see
    AnswerResult.cited_chunks)."""
    print(header)
    for chunk_id, chunk in cited_chunks:
        print(
            f"  [{chunk_id}] [{chunk.adr_code} > {chunk.heading_path}] "
            f"similarity={chunk.similarity:.4f}"
        )


def print_answer(result: AnswerResult) -> None:
    """ "Sources" means "the chunks a real answer actually cites", never
    "the chunks retrieval happened to return" or "whatever a refusal
    happened to cite" -- printing either of those under that header would
    make an unsupported or refused answer look backed by sources it
    doesn't have. Chunks that were merely retrieved (layer 1 never
    reaching the LLM, or the LLM citing nothing) get their own,
    differently labeled section; a contract_violation (coverage="none"
    with non-empty "cited" -- see app.application.answer_question) gets
    its own label too, since citing a real, in-range fragment while
    explaining a refusal is informative, not a citation-integrity bug
    (that's citations_valid, checked and reported independently below).

    The three AnswerResult.failure modes (truncated/empty/malformed) are
    reported with distinct messages, not one generic "invalid ids (or...)"
    -- see app.application.answer_question for why each has a different
    likely fix."""
    if result.below_similarity_threshold:
        print(result.answer)
        print("(layer 1: top-1 similarity below threshold, LLM was not called)")
        _print_chunks(
            "Fragmentos consultados (no citados, el LLM no los vio):", result.chunks
        )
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
        print('-> check content block types (e.g. all-reasoning, no "text" block).')
        _print_chunks(
            "Fragmentos consultados (el LLM no devolvió texto):", result.chunks
        )
        return

    if result.failure == "malformed":
        print(f"ERROR: LLM response wasn't the expected JSON: {result.answer!r}")
        _print_chunks("Fragmentos consultados (respuesta no parseable):", result.chunks)
        return

    print(result.answer)

    if not result.citations_valid:
        print(
            f"WARNING: citation check failed -- invalid ids {result.invalid_citations}"
        )

    if result.coverage is AnswerCoverage.PARTIAL:
        print(
            "(partial answer: the retrieved context only covered part of the question)"
        )

    if result.contract_violation:
        print(
            '(contract violation: coverage="none" but the model still cited '
            "fragment(s) below -- not necessarily a hallucinated reference, "
            "see citations_valid/WARNING above for that; build_answer_prompt "
            'rule 3 says "cited" should have been empty here)'
        )

    if result.contract_violation and result.cited_chunks:
        # cited_chunks can still be empty here if every cited id was also
        # out of range -- citations_valid/the WARNING above already
        # covers that case, so it falls through to the plain "nothing
        # valid was cited" branch below instead of an empty list here.
        _print_cited_chunks("Fragmentos citados en el rechazo:", result.cited_chunks)
    elif result.cited_chunks:
        _print_cited_chunks("Sources:", result.cited_chunks)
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
    inspecting.

    refused/coverage/citations_valid/answer_language_ok are computed only
    over rows with failure == "none" (ok_rows below). A run that
    truncated, came back empty, or didn't parse never produced a real
    judgment about the question -- its "refused" is just a byproduct of
    _is_refused's definition (False, since below_similarity_threshold is
    False and coverage is None, not AnswerCoverage.NONE), not evidence it
    answered. Folding that into the refusal rate would make a
    negativa_dificil question that happened to truncate 1 of 3 times read
    as "didn't refuse" on that run, i.e. as a hallucination, when it
    actually just crashed. Failures get their own count instead."""
    n = len(rows)
    ok_rows = [row for row in rows if row["failure"] == "none"]
    n_ok = len(ok_rows)
    failure_counts = dict(
        Counter(row["failure"] for row in rows if row["failure"] != "none")
    )
    expected = "+".join(eval_question.expected_adr_codes) or "none"

    print(
        f"\n[{index}/{total}] ({eval_question.type}/{eval_question.language}, "
        f"expected={expected}) {eval_question.question}"
    )
    if eval_question.notes:
        print(f"  note: {eval_question.notes}")
    if failure_counts:
        print(
            f"  failures {failure_counts} (excluded from rates below, {n_ok}/{n} runs usable)"
        )
    if not ok_rows:
        print("  all runs failed -- no usable result to report rates on")
        return

    refused_n = sum(1 for row in ok_rows if row["refused"])
    valid_n = sum(1 for row in ok_rows if row["citations_valid"])
    lang_ok_n = sum(1 for row in ok_rows if row["answer_language_ok"])
    contract_violation_n = sum(1 for row in ok_rows if row["contract_violation"])
    coverage_counts = dict(Counter(row["coverage"] for row in ok_rows))
    print(
        f"  refused {refused_n}/{n_ok} | coverage {coverage_counts} | "
        f"citations_valid {valid_n}/{n_ok} | lang_ok {lang_ok_n}/{n_ok} | "
        f"contract_violation {contract_violation_n}/{n_ok}"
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
        rows = []
        for run in range(1, repeat + 1):
            started_at = time.perf_counter()
            result = use_case.execute(eval_question.question, top_k=top_k)
            latency_ms = round((time.perf_counter() - started_at) * 1000, 1)
            rows.append(
                _result_row(
                    eval_question, run, result, use_case.llm_model_name, latency_ms
                )
            )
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
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=(
            "Print stop_reason, output_tokens and content block types for "
            "every LLM call -- see AnthropicLLM.generate. Useful for "
            "diagnosing a truncated/empty answer (failure=truncated/empty)."
        ),
    )
    args = parser.parse_args()

    if (args.query is None) == (args.questions is None):
        parser.error("Provide exactly one of QUERY or --questions.")

    if args.verbose:
        _enable_llm_debug_logging()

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
