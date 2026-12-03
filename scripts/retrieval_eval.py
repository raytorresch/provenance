from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from _eval_questions import EVAL_DIR, EvalQuestion, load_questions, score_question

from app.application.retrieve import (
    NoChunksForConfigurationError,
    RetrieveChunksUseCase,
)
from app.bootstrap import retrieve_use_case
from app.domain.chunking import DEFAULT_MAX_CHARS, ChunkingConfig

_FIELDNAMES = [
    "question",
    "type",
    "language",
    "expected_adr_codes",
    "top1_correct",
    "first_hit_rank",
    "top1_similarity",
    "top1_adr_code",
    "top1_heading_path",
]

_NO_EXPECTED_ADR = "none"


def _sanitize_for_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")


def default_results_path(chunking: ChunkingConfig, model_name: str, top_k: int) -> Path:
    """Names the results file after the exact config that produced it
    (chunking strategy, embedding model, top_k), so sweeping configs during
    chunking experiments doesn't have one run silently overwrite another."""
    strategy_part = _sanitize_for_filename(chunking.strategy_label)
    model_part = _sanitize_for_filename(model_name)
    filename = f"{strategy_part}__{model_part}__k{top_k}.csv"
    return EVAL_DIR / "results" / filename


def build_results_table(
    use_case: RetrieveChunksUseCase, questions: list[EvalQuestion], top_k: int
) -> list[dict[str, object]]:
    """Runs every seed question through retrieval and reports, per question,
    whether the expected ADR(s) landed in the top-1 and at what rank the
    first one appeared in the top-k, so threshold decisions aren't made by
    eye. A question may expect several ADRs (multi_adr type), in which case
    recall_at_1/recall_at_3 are the fraction of expected ADRs covered."""
    rows = []
    for eval_question in questions:
        chunks = use_case.execute(eval_question.question, top_k=top_k)
        top1 = chunks[0] if chunks else None
        score = score_question(chunks, eval_question.expected_adr_codes)

        rows.append(
            {
                "question": eval_question.question,
                "type": eval_question.type,
                "language": eval_question.language,
                "expected_adr_codes": (
                    "+".join(eval_question.expected_adr_codes)
                    if eval_question.expected_adr_codes
                    else _NO_EXPECTED_ADR
                ),
                "top1_correct": score.top1_correct,
                "first_hit_rank": score.first_hit_rank,
                "top1_similarity": (
                    round(top1.similarity, 4) if top1 is not None else None
                ),
                "top1_adr_code": top1.adr_code if top1 is not None else None,
                "top1_heading_path": top1.heading_path if top1 is not None else None,
                "_recall_at_1": score.recall_at_1,
                "_recall_at_3": score.recall_at_3,
                "_rr": score.reciprocal_rank,
            }
        )
    return rows


def print_results_table(rows: list[dict[str, object]]) -> None:
    widths = {
        "question": 55,
        "type": 16,
        "language": 8,
        "expected_adr_codes": 20,
        "top1_correct": 9,
    }
    header = (
        f"{'Question':<{widths['question']}} {'Type':<{widths['type']}} "
        f"{'Lang':<{widths['language']}} "
        f"{'Expected ADR(s)':<{widths['expected_adr_codes']}} "
        f"{'Top-1 OK':<{widths['top1_correct']}} {'Rank':<8} "
        f"{'Top1 sim':<9} {'Top1 ADR':<10} Top1 heading"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        question = row["question"]
        if len(question) > widths["question"]:
            question = question[: widths["question"] - 3] + "..."
        print(
            f"{question:<{widths['question']}} {row['type']:<{widths['type']}} "
            f"{row['language']:<{widths['language']}} "
            f"{row['expected_adr_codes']:<{widths['expected_adr_codes']}} "
            f"{row['top1_correct']!s:<{widths['top1_correct']}} "
            f"{row['first_hit_rank']!s:<8} "
            f"{row['top1_similarity']!s:<9} "
            f"{row['top1_adr_code']!s:<10} {row['top1_heading_path']}"
        )


def print_similarity_overlap(rows: list[dict[str, object]]) -> None:
    answered = [
        row["top1_similarity"]
        for row in rows
        if row["expected_adr_codes"] != _NO_EXPECTED_ADR
        and row["top1_similarity"] is not None
    ]
    unanswered = [
        row["top1_similarity"]
        for row in rows
        if row["expected_adr_codes"] == _NO_EXPECTED_ADR
        and row["top1_similarity"] is not None
    ]

    print()
    if answered:
        print(
            f"Questions with an expected answer ({len(answered)}): "
            f"top-1 similarity between {min(answered):.4f} and {max(answered):.4f}"
        )
    if unanswered:
        print(
            f"Questions with no expected answer ({len(unanswered)}): "
            f"top-1 similarity between {min(unanswered):.4f} and {max(unanswered):.4f}"
        )
    if answered and unanswered and min(answered) <= max(unanswered):
        print(
            "Overlap: no fixed similarity threshold separates unanswerable "
            "questions from ones that do have an answer."
        )


def _aggregate_metrics(rows: list[dict[str, object]]) -> dict[str, float] | None:
    """Averages recall@1, recall@3 and MRR over questions that have at
    least one expected ADR; returns None when none qualify."""
    scored = [row for row in rows if row["_recall_at_1"] is not None]
    if not scored:
        return None
    n = len(scored)
    return {
        "n": n,
        "recall@1": sum(row["_recall_at_1"] for row in scored) / n,
        "recall@3": sum(row["_recall_at_3"] for row in scored) / n,
        "mrr": sum(row["_rr"] for row in scored) / n,
    }


def print_summary(rows: list[dict[str, object]]) -> None:
    print("\n=== Summary ===")
    overall = _aggregate_metrics(rows)
    if overall is None:
        print("No questions with an expected ADR to score.")
    else:
        print(
            f"Overall (n={overall['n']}): "
            f"recall@1={overall['recall@1']:.2%}  "
            f"recall@3={overall['recall@3']:.2%}  "
            f"MRR={overall['mrr']:.4f}"
        )

    languages = sorted({row["language"] for row in rows})
    for language in languages:
        subset = [row for row in rows if row["language"] == language]
        metrics = _aggregate_metrics(subset)
        if metrics is not None:
            print(
                f"  language={language} (n={metrics['n']}): "
                f"recall@1={metrics['recall@1']:.2%}  "
                f"recall@3={metrics['recall@3']:.2%}  "
                f"MRR={metrics['mrr']:.4f}"
            )

    negative_rows = [
        row for row in rows if row["expected_adr_codes"] == _NO_EXPECTED_ADR
    ]
    if negative_rows:
        print(f"\nQuestions with no expected answer (n={len(negative_rows)}):")
        for row in negative_rows:
            print(
                f"  [{row['type']}] top1_similarity={row['top1_similarity']} "
                f"-> returned {row['top1_adr_code']} ({row['top1_heading_path']})"
            )


def save_results_table(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=_FIELDNAMES, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the retrieval eval seed questions and report accuracy."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=EVAL_DIR / "questions.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Defaults to eval/results/<strategy>__<model>__k<top_k>.csv, "
            "so results from different chunking experiments never overwrite "
            "each other."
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

    questions = load_questions(args.questions)
    chunking = ChunkingConfig(
        max_chars=args.max_chars, contextual_header=args.contextual_header
    )

    try:
        with retrieve_use_case(chunking) as use_case:
            rows = build_results_table(use_case, questions, args.top_k)
            model_name = use_case.model_name
    except NoChunksForConfigurationError as exc:
        raise SystemExit(str(exc)) from exc

    print_results_table(rows)
    print_similarity_overlap(rows)
    print_summary(rows)

    output_path = args.output or default_results_path(chunking, model_name, args.top_k)
    save_results_table(rows, output_path)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
