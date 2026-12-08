"""Summarizes an answer.py results CSV (see scripts/answer.py) into a
per-question-type markdown table: latency and token cost, not retrieval
accuracy (that's retrieval_eval.py's job).

Cost needs a price per million input/output tokens for whichever LLM
produced the CSV. That price is never hardcoded here: it's looked up in
eval/pricing.json, which carries its own source URL and retrieved_on date
-- Anthropic revises pricing without notice, so a number baked into this
script would go stale silently, while a config file at least lets a
reader (or a future run) see how old it is.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from _eval_questions import EVAL_DIR

DEFAULT_PRICING_PATH = EVAL_DIR / "pricing.json"


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (numpy's default method) -- no
    extra dependency for one number. With the handful of rows per
    question type this eval set produces (repeat=3 x a few questions),
    p95 is a rough signal, not a statistically solid one; it's reported
    anyway because a single slow outlier is exactly what a median hides."""
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def load_pricing(path: Path, model: str) -> tuple[float, float, str, str]:
    """Returns (input_per_million_usd, output_per_million_usd, source, retrieved_on)
    for `model`. Raises SystemExit with an actionable message if the
    config file or the model entry is missing, instead of silently
    costing every row at $0 -- a wrong report that looks like a right one
    is worse than a script that refuses to run."""
    if not path.exists():
        raise SystemExit(
            f"No pricing config at {path}. Add one with the model's current "
            "USD-per-million-token input/output price from Anthropic's "
            "pricing page (https://platform.claude.com/docs/en/about-claude/pricing), "
            "plus the date you looked it up -- see eval/pricing.json for the shape."
        )
    config = json.loads(path.read_text(encoding="utf-8"))
    models = config.get("models", {})
    if model not in models:
        source = config.get("source", "Anthropic's pricing page")
        raise SystemExit(
            f"No pricing entry for model {model!r} in {path}. "
            f"Known models: {sorted(models) or 'none'}. Add one from "
            f"{source} before re-running -- guessing a price would make "
            "the cost column silently wrong."
        )
    entry = models[model]
    return (
        entry["input_per_million_usd"],
        entry["output_per_million_usd"],
        config.get("source", "unknown"),
        config.get("retrieved_on", "unknown"),
    )


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as input_file:
        rows = list(csv.DictReader(input_file))
    if not rows:
        raise SystemExit(f"{csv_path} has no rows.")
    missing = {
        "type",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "llm_model",
    } - set(rows[0])
    if missing:
        raise SystemExit(
            f"{csv_path} is missing column(s) {sorted(missing)} -- "
            "it was likely produced before scripts/answer.py started "
            "recording latency/token data. Re-run answer.py --questions to "
            "regenerate it."
        )
    return rows


def _resolve_model(rows: list[dict[str, str]], override: str | None) -> str:
    if override is not None:
        return override
    models = {row["llm_model"] for row in rows}
    if len(models) > 1:
        raise SystemExit(
            f"CSV mixes more than one llm_model {sorted(models)} -- pass "
            "--model explicitly to pick which price list applies."
        )
    return next(iter(models))


def summarize_by_type(
    rows: list[dict[str, str]], input_price: float, output_price: float
) -> list[dict[str, object]]:
    """One row of stats per question `type`. Token/cost figures are
    computed only over the subset of rows that actually reached the LLM
    (input_tokens/output_tokens != "n/a" -- see scripts/answer.py's
    _result_row for why a layer-1 refusal has none): those are real,
    billed calls, unlike a below-similarity-threshold rejection the LLM
    never saw. The per-100-questions cost estimate then scales the
    per-call cost by what fraction of this type's questions actually
    reach the LLM, so a type that refuses half the time at layer 1 isn't
    reported as costing the same as one that never does."""
    types = sorted({row["type"] for row in rows})
    summary = []
    for question_type in types:
        type_rows = [row for row in rows if row["type"] == question_type]
        n = len(type_rows)
        latencies = [float(row["latency_ms"]) for row in type_rows]

        llm_rows = [row for row in type_rows if row["input_tokens"] != "n/a"]
        n_llm = len(llm_rows)

        stats: dict[str, object] = {
            "type": question_type,
            "n": n,
            "n_llm": n_llm,
            "median_latency_ms": round(statistics.median(latencies), 1),
            "p95_latency_ms": round(_percentile(latencies, 0.95), 1),
        }

        if n_llm == 0:
            stats.update(
                median_input_tokens=None,
                median_output_tokens=None,
                cost_per_100_input=0.0,
                cost_per_100_output=0.0,
                cost_per_100_total=0.0,
            )
            summary.append(stats)
            continue

        median_input = statistics.median(float(r["input_tokens"]) for r in llm_rows)
        median_output = statistics.median(float(r["output_tokens"]) for r in llm_rows)
        llm_call_fraction = n_llm / n

        cost_per_call_input = (median_input / 1_000_000) * input_price
        cost_per_call_output = (median_output / 1_000_000) * output_price
        cost_per_100_input = 100 * llm_call_fraction * cost_per_call_input
        cost_per_100_output = 100 * llm_call_fraction * cost_per_call_output

        stats.update(
            median_input_tokens=round(median_input),
            median_output_tokens=round(median_output),
            cost_per_100_input=cost_per_100_input,
            cost_per_100_output=cost_per_100_output,
            cost_per_100_total=cost_per_100_input + cost_per_100_output,
        )
        summary.append(stats)
    return summary


def render_markdown(
    summary: list[dict[str, object]],
    model: str,
    input_price: float,
    output_price: float,
    source: str,
    retrieved_on: str,
) -> str:
    lines = [
        (
            f"Model: `{model}` -- ${input_price:.2f}/M input, ${output_price:.2f}/M output "
            f"tokens (source: {source}, retrieved {retrieved_on})."
        ),
        "",
        (
            "| Type | N | LLM calls | Median latency (ms) | p95 latency (ms) | "
            "Median input tok | Median output tok | Cost/100 input | Cost/100 output | Cost/100 total |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary:
        median_input = row["median_input_tokens"]
        median_output = row["median_output_tokens"]
        lines.append(
            f"| {row['type']} | {row['n']} | {row['n_llm']} | "
            f"{row['median_latency_ms']} | {row['p95_latency_ms']} | "
            f"{median_input if median_input is not None else 'n/a'} | "
            f"{median_output if median_output is not None else 'n/a'} | "
            f"${row['cost_per_100_input']:.4f} | ${row['cost_per_100_output']:.4f} | "
            f"${row['cost_per_100_total']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize an answer.py results CSV into a per-question-type "
            "markdown table of latency and estimated token cost."
        )
    )
    parser.add_argument(
        "csv_path", type=Path, help="A CSV produced by answer.py --questions."
    )
    parser.add_argument(
        "--pricing",
        type=Path,
        default=DEFAULT_PRICING_PATH,
        help=f"Path to the pricing config (default {DEFAULT_PRICING_PATH}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Which pricing.json model entry to use. Defaults to the CSV's "
            "own llm_model column; only needed if that column mixes models."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the markdown table here instead of just printing it.",
    )
    args = parser.parse_args()

    rows = load_rows(args.csv_path)
    model = _resolve_model(rows, args.model)
    input_price, output_price, source, retrieved_on = load_pricing(args.pricing, model)

    summary = summarize_by_type(rows, input_price, output_price)
    markdown = render_markdown(
        summary, model, input_price, output_price, source, retrieved_on
    )

    print(markdown)
    if args.output is not None:
        args.output.write_text(markdown, encoding="utf-8")
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
