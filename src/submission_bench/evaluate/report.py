"""Metrics (vectorised pandas) and the run report: metrics.json, report.md and a chart."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless; must precede pyplot import
import matplotlib.pyplot as plt
import pandas as pd

from submission_bench.evaluate.compare import FieldResult
from submission_bench.extract.extractor import ExtractionRecord

OUTCOMES = ("correct", "wrong", "missing", "hallucinated")


def field_frame(results: list[FieldResult]) -> pd.DataFrame:
    """One row per (submission, field path)."""
    return pd.DataFrame(
        [asdict(r) for r in results],
        columns=["submission_id", "path", "field", "outcome", "truth", "pred"],
    )


def compute_metrics(
    results: list[FieldResult],
    records: list[ExtractionRecord],
    *,
    input_cost_per_mtok: float,
    output_cost_per_mtok: float,
) -> dict[str, Any]:
    """Aggregate field outcomes and call stats into a JSON-serialisable metrics dict."""
    df = field_frame(results)
    df["is_correct"] = df["outcome"].eq("correct")
    by_field = df.groupby("field")["is_correct"]
    per_field = pd.DataFrame({"accuracy": by_field.mean(), "n": by_field.size()}).sort_values(
        ["accuracy", "n"], ascending=[True, False]
    )
    per_sub = df.groupby("submission_id")["is_correct"].all()

    calls = pd.DataFrame([r.model_dump(exclude={"prediction"}) for r in records])
    calls["cost_gbp"] = (
        calls["input_tokens"] * input_cost_per_mtok + calls["output_tokens"] * output_cost_per_mtok
    ) / 1e6
    counts = df["outcome"].value_counts().reindex(OUTCOMES, fill_value=0)
    return {
        "n_submissions": int(per_sub.size),
        "n_fields": len(df),
        "overall_field_accuracy": round(float(df["is_correct"].mean()), 4),
        "submission_exact_match_rate": round(float(per_sub.mean()), 4),
        "outcome_counts": {k: int(v) for k, v in counts.items()},
        "extraction_status_counts": {
            str(k): int(v) for k, v in calls["status"].value_counts().items()
        },
        "mean_input_tokens": round(float(calls["input_tokens"].mean()), 1),
        "mean_output_tokens": round(float(calls["output_tokens"].mean()), 1),
        "mean_latency_s": round(float(calls["latency_s"].mean()), 2),
        "mean_paid_tier_cost_gbp": round(float(calls["cost_gbp"].mean()), 6),
        "total_paid_tier_cost_gbp": round(float(calls["cost_gbp"].sum()), 4),
        "per_field_accuracy": per_field.round({"accuracy": 4}).to_dict("index"),
    }


def plot_field_accuracy(metrics: dict[str, Any], out: Path) -> None:
    """Horizontal bar chart of accuracy per field, worst at the top."""
    per_field: dict[str, dict[str, float]] = metrics["per_field_accuracy"]
    names = list(per_field)
    acc = [per_field[n]["accuracy"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(names))))
    ax.barh(names, acc, color="#3b6ea5")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Field accuracy (%)")
    ax.set_title("Accuracy per field")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def render_markdown(run_id: str, model: str, prompt_version: str, metrics: dict[str, Any]) -> str:
    """The human-readable report."""
    oc = metrics["outcome_counts"]
    worst = list(metrics["per_field_accuracy"].items())[:10]
    lines = [
        f"# Run `{run_id}`",
        "",
        f"Model `{model}`, prompt `{prompt_version}`, {metrics['n_submissions']} submissions, "
        f"{metrics['n_fields']} scored fields.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Overall field accuracy | {metrics['overall_field_accuracy']:.1%} |",
        f"| Submission exact-match rate | {metrics['submission_exact_match_rate']:.1%} |",
        f"| Correct / wrong / missing / hallucinated | {oc['correct']} / {oc['wrong']} / "
        f"{oc['missing']} / {oc['hallucinated']} |",
        "| Extraction status | "
        + ", ".join(f"{k}: {v}" for k, v in metrics["extraction_status_counts"].items())
        + " |",
        f"| Mean input / output tokens | {metrics['mean_input_tokens']:.0f} / "
        f"{metrics['mean_output_tokens']:.0f} |",
        f"| Mean latency | {metrics['mean_latency_s']:.2f} s |",
        f"| Would cost on the paid tier | £{metrics['mean_paid_tier_cost_gbp']:.4f} per "
        f"submission (£{metrics['total_paid_tier_cost_gbp']:.2f} total; actual spend £0) |",
        "",
        "## 10 worst fields",
        "",
        "| Field | Accuracy | n |",
        "|---|---|---|",
        *[f"| `{name}` | {v['accuracy']:.1%} | {v['n']} |" for name, v in worst],
        "",
        "## Accuracy per field",
        "",
        "![Accuracy per field](accuracy_by_field.png)",
        "",
    ]
    return "\n".join(lines)


def write_report(
    run_dir: Path,
    run_id: str,
    model: str,
    prompt_version: str,
    results: list[FieldResult],
    metrics: dict[str, Any],
) -> None:
    """Write metrics.json, field_results.csv, report.md and accuracy_by_field.png."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    field_frame(results).to_csv(run_dir / "field_results.csv", index=False)
    plot_field_accuracy(metrics, run_dir / "accuracy_by_field.png")
    (run_dir / "report.md").write_text(
        render_markdown(run_id, model, prompt_version, metrics), encoding="utf-8"
    )
