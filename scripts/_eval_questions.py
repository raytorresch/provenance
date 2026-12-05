"""Shared question-set loading and scoring for the CLI scripts under
scripts/.

retrieve.py (ad-hoc lookups, with an optional score line per question),
retrieval_eval.py (scored retrieval runs with recall@k/MRR and a CSV) and
answer.py (full RAG runs, with a per-question consistency summary and a
CSV) all read the same eval/questions.json format and, where applicable,
score a question's retrieved chunks against its expected_adr_codes the
same way; this is the one place that knows both, so the scripts can't
drift apart on either.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
DEFAULT_QUESTIONS_PATH = EVAL_DIR / "questions.json"


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    type: str
    language: str
    expected_adr_codes: list[str]
    # Free-text context on a question that looks like it should be
    # answerable/unanswerable one way but is genuinely ambiguous given how
    # the ADRs overlap (e.g. two ADRs cover adjacent parts of the same
    # mechanism, or one ADR's *planned* migration note technically touches
    # a question meant to have no real answer). Documents a known, real
    # ambiguity in the domain so a near-miss or an unexpected-but-defensible
    # answer isn't misread as a retrieval or prompt bug. "" when there's
    # nothing to flag.
    notes: str = ""


def load_questions(path: Path) -> list[EvalQuestion]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalQuestion(
            item["question"],
            item["type"],
            item["language"],
            list(item["expected_adr_codes"]),
            item.get("notes", ""),
        )
        for item in raw
    ]


def sanitize_for_filename(value: str) -> str:
    """Shared by retrieval_eval.py and answer.py so their result CSVs,
    named after the exact config that produced them, sanitize that name
    the same way."""
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")


class _HasAdrCode(Protocol):
    adr_code: str


@dataclass(frozen=True)
class QuestionScore:
    """Scores one question's retrieval against its (possibly multi-ADR)
    expected labels. A question with no expected ADR (a no-answer or hard
    negative question) gets top1_correct/first_hit_rank = "n/a" and
    recall_at_1/recall_at_3/reciprocal_rank = None, since there is nothing
    correct to rank -- callers must exclude these from any recall/MRR
    average, not treat them as zero."""

    top1_correct: bool | str
    first_hit_rank: int | str
    recall_at_1: float | None
    recall_at_3: float | None
    reciprocal_rank: float | None


def score_question(
    chunks: list[_HasAdrCode], expected_adr_codes: list[str]
) -> QuestionScore:
    expected = set(expected_adr_codes)
    retrieved_codes = [chunk.adr_code for chunk in chunks]

    if not expected:
        return QuestionScore(
            top1_correct="n/a",
            first_hit_rank="n/a",
            recall_at_1=None,
            recall_at_3=None,
            reciprocal_rank=None,
        )

    top1_correct = bool(chunks) and chunks[0].adr_code in expected
    first_rank = next(
        (
            rank
            for rank, code in enumerate(retrieved_codes, start=1)
            if code in expected
        ),
        None,
    )

    found_in_top1 = set(retrieved_codes[:1]) & expected
    found_in_top3 = set(retrieved_codes[:3]) & expected

    return QuestionScore(
        top1_correct=top1_correct,
        first_hit_rank=first_rank if first_rank is not None else "not_found",
        recall_at_1=len(found_in_top1) / len(expected),
        recall_at_3=len(found_in_top3) / len(expected),
        reciprocal_rank=(1.0 / first_rank) if first_rank is not None else 0.0,
    )
