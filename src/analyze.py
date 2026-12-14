"""Aggregate results/runs/*.jsonl into tables and figures.

    python src/analyze.py            # writes results/summary.csv + figures/*.pdf
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scaffolds import DIAGNOSTIC

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"


def load_runs() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for path in sorted(RUNS_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            usage = record.get("usage") or {}
            rows.append({
                "id": record["id"],
                "dataset": record["dataset"],
                "scaffold": record["scaffold"],
                "seed": record["seed"],
                "model": record.get("model", ""),
                "temperature": record.get("temperature", 0.0),
                "params": json.dumps(record.get("params") or {}, sort_keys=True),
                "primary": record["primary"],
                "secondary": record["secondary"],
                "prediction": record.get("prediction", ""),
                "calls": record["calls"],
                "wall_s": record.get("wall_s", 0.0),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "cost_cny": usage.get("cost_cny", 0.0),
                "error": bool(record.get("error")),
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    # A retried item appends a second line; keep the last attempt for each cell.
    frame = frame.drop_duplicates(
        subset=["dataset", "scaffold", "seed", "params", "model", "temperature", "id"], keep="last"
    ).reset_index(drop=True)
    return frame


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["tokens"] = frame["prompt_tokens"] + frame["completion_tokens"]
    keys = ["dataset", "scaffold", "params", "model", "temperature"]
    per_seed = frame.groupby(keys + ["seed"], dropna=False).agg(
        n=("primary", "size"),
        accuracy=("primary", "mean"),
        f1=("secondary", "mean"),
        tokens=("tokens", "mean"),
        cost_cny=("cost_cny", "mean"),
        calls=("calls", "mean"),
        wall_s=("wall_s", "mean"),
        errors=("error", "sum"),
    ).reset_index()
    summary = per_seed.groupby(keys, dropna=False).agg(
        n=("n", "sum"),
        seeds=("seed", "nunique"),
        accuracy=("accuracy", "mean"),
        f1=("f1", "mean"),
        tokens=("tokens", "mean"),
        cost_cny=("cost_cny", "mean"),
        calls=("calls", "mean"),
        wall_s=("wall_s", "mean"),
        errors=("errors", "sum"),
        seed_std=("accuracy", "std"),
    ).reset_index()
    summary["seed_std"] = summary["seed_std"].fillna(0.0)
    return summary.sort_values(["dataset", "scaffold"]).reset_index(drop=True)


def pareto_front(summary: pd.DataFrame, dataset: str) -> pd.DataFrame:
    subset = summary[(summary["dataset"] == dataset) & (summary["params"] == "{}")
                     & (~summary["scaffold"].isin(DIAGNOSTIC))]
    subset = subset.sort_values("cost_cny")
    best = -1.0
    keep = []
    for _, row in subset.iterrows():
        if row["accuracy"] > best:
            keep.append(row)
            best = row["accuracy"]
    return pd.DataFrame(keep)


def plot_cost_accuracy(summary: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = summary[~summary["scaffold"].isin(DIAGNOSTIC)]
    datasets = sorted(summary["dataset"].unique())
    figure, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.4), squeeze=False)
    for index, dataset in enumerate(datasets):
        axis = axes[0][index]
        subset = summary[(summary["dataset"] == dataset) & (summary["params"] == "{}")]
        for _, row in subset.iterrows():
            axis.scatter(row["cost_cny"] * 1000, row["accuracy"] * 100, s=42)
            axis.annotate(row["scaffold"], (row["cost_cny"] * 1000, row["accuracy"] * 100),
                          textcoords="offset points", xytext=(5, 4), fontsize=7)
        front = pareto_front(summary, dataset)
        if len(front) > 1:
            axis.plot(front["cost_cny"] * 1000, front["accuracy"] * 100,
                      linestyle="--", linewidth=1, color="grey")
        axis.set_title(dataset)
        axis.set_xlabel("cost per 1000 questions (CNY)")
        axis.set_ylabel("accuracy (%)")
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "cost_accuracy.pdf")
    plt.close(figure)


def plot_scaffold_bars(summary: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    subset = summary[(summary["params"] == "{}") & (~summary["scaffold"].isin(DIAGNOSTIC))]
    pivot = subset.pivot_table(index="scaffold", columns="dataset", values="accuracy")
    axis = pivot.plot(kind="bar", figsize=(7, 3.6), rot=20)
    axis.set_ylabel("accuracy")
    axis.set_title("Accuracy by scaffold and dataset")
    axis.grid(axis="y", alpha=0.3)
    axis.figure.tight_layout()
    axis.figure.savefig(FIG_DIR / "scaffold_accuracy.pdf")
    plt.close(axis.figure)


def write_totals(frame: pd.DataFrame) -> None:
    """Aggregate counters behind the totals quoted in the paper (Section 4.3)."""
    totals = pd.DataFrame([{
        "runs": len(frame),
        "errors": int(frame["error"].sum()),
        "calls": int(frame["calls"].sum()),
        "prompt_tokens": int(frame["prompt_tokens"].sum()),
        "completion_tokens": int(frame["completion_tokens"].sum()),
        "cost_cny": round(float(frame["cost_cny"].sum()), 3),
        "wall_hours": round(float(frame["wall_s"].sum()) / 3600, 2),
    }])
    totals.to_csv(RESULTS_DIR / "totals.csv", index=False)


def write_cost_spread(frame: pd.DataFrame) -> None:
    """Seed-to-seed variation of mean per-question cost in the T=0.7 sweep.

    Cost is a deterministic function of the provider's token counts, so the only
    source of variation is sampling. This bounds how much the cost ratios quoted
    in the paper can move between seeds.
    """
    subset = frame[(frame["params"] == '{"temperature": 0.7}') & (~frame["error"])]
    if subset.empty:
        return
    per_seed = subset.groupby(["dataset", "scaffold", "seed"])["cost_cny"].mean().reset_index()
    spread = per_seed.groupby(["dataset", "scaffold"])["cost_cny"].agg(["mean", "std"]).reset_index()
    spread["std"] = spread["std"].fillna(0.0)
    spread["cv_pct"] = (spread["std"] / spread["mean"] * 100).round(2)
    spread.to_csv(RESULTS_DIR / "cost_spread.csv", index=False)


def write_seed_independence(frame: pd.DataFrame) -> None:
    """Evidence that the seeds of the T=0.7 sweep are independent samples.

    A cell whose accuracy is identical across seeds is a coincidence, not a
    cache artefact, if the predictions and the token counts differ.
    """
    subset = frame[(frame["params"] == '{"temperature": 0.7}') & (~frame["error"])]
    if subset.empty:
        return
    rows = []
    for (dataset, scaffold), cell in subset.groupby(["dataset", "scaffold"]):
        seeds = sorted(cell["seed"].unique())
        if len(seeds) < 2:
            continue
        pivot = cell.pivot_table(index="id", columns="seed", values="prediction", aggfunc="last")
        tokens = cell.groupby("seed")["prompt_tokens"].sum()
        entry = {"dataset": dataset, "scaffold": scaffold, "n": len(pivot)}
        for seed in seeds[1:]:
            entry[f"diff_s{seed}_vs_s{seeds[0]}"] = int((pivot[seed] != pivot[seeds[0]]).sum())
        for seed in seeds:
            entry[f"tokens_s{seed}"] = int(tokens.get(seed, 0))
        rows.append(entry)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "seed_independence.csv", index=False)


def main() -> None:
    frame = load_runs()
    if frame.empty:
        print("no runs found")
        return
    errors = int(frame["error"].sum())
    clean = frame[~frame["error"]]
    summary = summarise(clean)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    write_totals(frame)
    write_cost_spread(frame)
    write_seed_independence(frame)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\ntotal runs={len(frame)} scored={len(clean)} errors={errors} "
          f"total cost=¥{frame['cost_cny'].sum():.3f}")
    plot_cost_accuracy(summary)
    plot_scaffold_bars(summary)
    print(f"wrote {RESULTS_DIR / 'summary.csv'} and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
