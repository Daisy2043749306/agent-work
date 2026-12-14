"""Generate LaTeX tables from the run files, so every number in the paper is
reproducible from results/runs/*.jsonl.

    python src/make_tables.py     # writes paper/tables/*.tex
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from analyze import load_runs, summarise
from scaffolds import DIAGNOSTIC

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "paper" / "tables"
RESULTS_DIR = ROOT / "results"

NAMES = {
    "direct_full": "Direct (full context)",
    "cot_full": "CoT (full context)",
    "retrieve_cot": "Retrieve$\\rightarrow$CoT",
    "react": "ReAct",
    "plan_execute": "Plan-and-Execute",
    "self_consistency": "Self-Consistency",
    "reflexion": "Reflexion",
}
ORDER = ["direct_full", "cot_full", "retrieve_cot", "react", "plan_execute",
         "self_consistency", "reflexion"]
DATASETS = ["hotpotqa", "2wiki", "gsm8k"]
DATASET_NAMES = {"hotpotqa": "HotpotQA", "2wiki": "2Wiki", "gsm8k": "GSM8K"}


def _main_table(summary: pd.DataFrame) -> str:
    subset = summary[(summary["params"] == "{}") & (~summary["scaffold"].isin(DIAGNOSTIC))]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(DATASETS) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DATASET_NAMES[d]}}}" for d in DATASETS) + " \\\\",
        "\\cmidrule(lr){" + "2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        "Scaffold & EM & CNY/1k & EM & CNY/1k & EM & CNY/1k \\\\",
        "\\midrule",
    ]
    best = {d: subset[subset["dataset"] == d]["accuracy"].max() for d in DATASETS}
    for scaffold in ORDER:
        cells: List[str] = []
        for dataset in DATASETS:
            row = subset[(subset["dataset"] == dataset) & (subset["scaffold"] == scaffold)]
            if row.empty:
                cells += ["--", "--"]
                continue
            accuracy = float(row.iloc[0]["accuracy"])
            cost = float(row.iloc[0]["cost_cny"]) * 1000  # ¥ per 1000 questions
            marker = "\\textbf{" if accuracy >= best[dataset] - 1e-9 else ""
            close = "}" if marker else ""
            cells += [f"{marker}{accuracy * 100:.1f}{close}", f"{cost:.2f}"]
        lines.append(f"{NAMES[scaffold]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _ablation_table(summary: pd.DataFrame, scaffold: str, key: str,
                    main_value: str, label: str, values: List[str]) -> str:
    rows = []
    for value in values:
        params = "{}" if value == main_value else json.dumps({key: int(value)}, sort_keys=True)
        for dataset in ["hotpotqa", "2wiki"]:
            row = summary[(summary["dataset"] == dataset) & (summary["scaffold"] == scaffold)
                          & (summary["params"] == params)]
            if row.empty:
                continue
            rows.append({
                "value": value,
                "dataset": dataset,
                "accuracy": float(row.iloc[0]["accuracy"]),
                "cost": float(row.iloc[0]["cost_cny"]) * 1000,
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return ""
    pivot_acc = frame.pivot_table(index="value", columns="dataset", values="accuracy")
    pivot_cost = frame.pivot_table(index="value", columns="dataset", values="cost")
    wanted = [d for d in ["hotpotqa", "2wiki"] if d in pivot_acc.columns]
    pivot_acc, pivot_cost = pivot_acc[wanted], pivot_cost[wanted]
    ordered = [v for v in values if v in pivot_acc.index]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(pivot_acc.columns) + "}",
        "\\toprule",
        f"{label} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DATASET_NAMES[d]}}}"
                                   for d in pivot_acc.columns) + " \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        " & EM & CNY/1k & EM & CNY/1k \\\\",
        "\\midrule",
    ]
    for value in ordered:
        cells = []
        for dataset in pivot_acc.columns:
            cells += [f"{pivot_acc.loc[value, dataset] * 100:.1f}",
                      f"{pivot_cost.loc[value, dataset]:.2f}"]
        marker = "\\textbf{" if value == main_value else ""
        close = "}" if marker else ""
        lines.append(f"{marker}{value}{close} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _robustness_table(summary: pd.DataFrame) -> str:
    subset = summary[summary["params"] == '{"temperature": 0.7}']
    if subset.empty:
        return ""
    datasets = [d for d in ["hotpotqa", "2wiki"] if d in set(subset["dataset"])]
    lines = [
        "\\begin{tabular}{l" + "r" * len(datasets) + "}",
        "\\toprule",
        "Scaffold & " + " & ".join(DATASET_NAMES[d] for d in datasets) + " \\\\",
        "\\midrule",
    ]
    for scaffold in ORDER:
        cells = []
        present = False
        for dataset in datasets:
            row = subset[(subset["dataset"] == dataset) & (subset["scaffold"] == scaffold)]
            if row.empty:
                cells.append("--")
                continue
            present = True
            mean = float(row.iloc[0]["accuracy"]) * 100
            std = float(row.iloc[0]["seed_std"]) * 100
            cells.append(f"{mean:.1f} $\\pm$ {std:.1f}")
        if present:
            lines.append(f"{NAMES[scaffold]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


EVIDENCE = {
    "direct_full": "all paragraphs",
    "cot_full": "all paragraphs",
    "retrieve_cot": "search, top-2",
    "react": "titles + search/read",
    "plan_execute": "search per sub-question",
    "self_consistency": "all paragraphs",
    "reflexion": "all paragraphs",
}


def _scaffold_table(summary: pd.DataFrame) -> str:
    datasets = ["hotpotqa", "2wiki", "gsm8k"]
    lines = [
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Calls/q} & \\\\",
        "\\cmidrule(lr){3-5}",
        "Scaffold & Evidence & H & 2W & G & $T$ \\\\",
        "\\midrule",
    ]
    for scaffold in ORDER:
        cells = []
        temperature = ""
        for dataset in datasets:
            row = summary[(summary["dataset"] == dataset) & (summary["scaffold"] == scaffold)
                          & (summary["params"] == "{}")]
            if row.empty:
                cells.append("--")
                continue
            cells.append(f"{float(row.iloc[0]['calls']):.2f}")
            temperature = f"{float(row.iloc[0]['temperature']):g}"
        lines.append(f"{NAMES[scaffold]} & {EVIDENCE[scaffold]} & "
                     + " & ".join(cells) + f" & {temperature} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _ablation_combined(summary: pd.DataFrame) -> str:
    """All five ablations in one table: setting, EM and cost per dataset."""
    specs = [
        ("ReAct", "react", "max_steps", "5", ["2", "3", "5", "8"], "steps"),
        ("Reflexion", "reflexion", "rounds", "1", ["1", "2", "3"], "rounds"),
        ("Self-Consistency", "self_consistency", "samples", "5", ["3", "5", "10"], "samples"),
        ("Retrieve$\\rightarrow$CoT", "retrieve_cot", "top_k", "2", ["1", "2", "4"], "top-$k$"),
        ("Plan-and-Execute", "plan_execute", "max_subquestions", "3", ["1", "2", "3"], "sub-q"),
    ]
    datasets = ["hotpotqa", "2wiki"]
    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{HotpotQA} & \\multicolumn{2}{c}{2Wiki} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
        "Scaffold & Setting & EM & CNY/1k & EM & CNY/1k \\\\",
        "\\midrule",
    ]
    for index, (name, scaffold, key, main_value, values, unit) in enumerate(specs):
        if index:
            lines.append("\\midrule")
        for value in values:
            params = "{}" if value == main_value else json.dumps({key: int(value)}, sort_keys=True)
            cells = []
            for dataset in datasets:
                row = summary[(summary["dataset"] == dataset) & (summary["scaffold"] == scaffold)
                              & (summary["params"] == params)]
                if row.empty:
                    cells += ["--", "--"]
                    continue
                cells += [f"{float(row.iloc[0]['accuracy']) * 100:.1f}",
                          f"{float(row.iloc[0]['cost_cny']) * 1000:.2f}"]
            label = name if value == values[0] else ""
            unit_label = unit[:-1] if (value == "1" and unit.endswith("s")) else unit
            setting = f"{value} {unit_label}" if unit != "top-$k$" else f"top-{value}"
            marker = "\\textbf{" if value == main_value else ""
            close = "}" if marker else ""
            lines.append(f"{label} & {marker}{setting}{close} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _recall_table() -> str:
    path = RESULTS_DIR / "recall.csv"
    if not path.exists():
        return ""
    frame = pd.read_csv(path)
    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Dataset & top-$k$ & Recall \\% & Complete \\% & EM$_{\\uparrow}$ & EM$_{\\downarrow}$ \\\\",
        "\\midrule",
    ]
    previous = None
    for _, row in frame.iterrows():
        dataset = DATASET_NAMES[row["dataset"]]
        label = dataset if dataset != previous else ""
        previous = dataset
        found = ("--" if int(row["n_gold_found"]) == 0
                 else f"{float(row['em_gold_found']) * 100:.1f}")
        if 0 < int(row["n_gold_found"]) < 10:
            found += "$^{\\dagger}$"
        lines.append(
            f"{label} & {int(row['k'])} & {float(row['gold_recall']) * 100:.1f} & "
            f"{float(row['all_gold_rate']) * 100:.1f} & {found} & "
            f"{float(row['em_gold_missing']) * 100:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _rank_table() -> str:
    path = RESULTS_DIR / "recall_ranks.csv"
    if not path.exists():
        return ""
    frame = pd.read_csv(path)
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Dataset & Best gold & Worst gold & Worst $>4$ (\\%) & Unranked (\\%) \\\\",
        "\\midrule",
    ]
    for _, row in frame.iterrows():
        lines.append(
            f"{DATASET_NAMES[row['dataset']]} & {float(row['mean_rank_best']):.2f} & "
            f"{float(row['mean_rank_worst']):.2f} & "
            f"{float(row['frac_worst_outside_top4']) * 100:.1f} & "
            f"{float(row['frac_worst_unranked']) * 100:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _react_budget_table(frame: pd.DataFrame) -> str:
    """Mean calls and budget-exhaustion rate per ReAct step budget.

    An item exhausts its budget when the loop needed the extra forced-answer
    call, i.e. when the number of calls exceeds the step budget.
    """
    subset = frame[(frame["scaffold"] == "react") & (frame["temperature"] == 0.0)
                   & (frame["seed"] == 0) & (~frame["error"])]
    if subset.empty:
        return ""
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{HotpotQA} & \\multicolumn{2}{c}{2Wiki} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "Step budget & Calls/q & Exhausted (\\%) & Calls/q & Exhausted (\\%) \\\\",
        "\\midrule",
    ]
    for steps in [2, 3, 5, 8]:
        params = "{}" if steps == 5 else json.dumps({"max_steps": steps}, sort_keys=True)
        cells = []
        for dataset in ["hotpotqa", "2wiki"]:
            cell = subset[(subset["dataset"] == dataset) & (subset["params"] == params)]
            if cell.empty:
                cells += ["--", "--"]
                continue
            cells += [f"{float(cell['calls'].mean()):.2f}",
                      f"{float((cell['calls'] > steps).mean()) * 100:.1f}"]
        marker = "\\textbf{" if steps == 5 else ""
        close = "}" if marker else ""
        lines.append(f"{marker}{steps}{close} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _oracle_table(summary: pd.DataFrame) -> str:
    datasets = ["hotpotqa", "2wiki"]
    conditions = [
        ("CoT, full candidate set", "cot_full"),
        ("CoT, lexical top-2", "retrieve_cot"),
        ("CoT, gold paragraphs (oracle)", "cot_oracle"),
    ]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(datasets) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DATASET_NAMES[d]}}}" for d in datasets) + " \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "Evidence given to CoT & EM & CNY/1k & EM & CNY/1k \\\\",
        "\\midrule",
    ]
    present = False
    for label, scaffold in conditions:
        cells = []
        for dataset in datasets:
            row = summary[(summary["dataset"] == dataset) & (summary["scaffold"] == scaffold)
                          & (summary["params"] == "{}")]
            if row.empty:
                cells += ["--", "--"]
                continue
            present = True
            cells += [f"{float(row.iloc[0]['accuracy']) * 100:.1f}",
                      f"{float(row.iloc[0]['cost_cny']) * 1000:.2f}"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    if not present:
        return ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    frame = load_runs()
    if frame.empty:
        print("no runs")
        return
    summary = summarise(frame[~frame["error"]])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    (TABLE_DIR / "main.tex").write_text(_main_table(summary) + "\n", encoding="utf-8")
    (TABLE_DIR / "scaffolds.tex").write_text(_scaffold_table(summary) + "\n", encoding="utf-8")
    written = ["main.tex", "scaffolds.tex"]

    specs = [
        ("react", "max_steps", "5", "ReAct steps", ["2", "3", "5", "8"], "ablation_react.tex"),
        ("reflexion", "rounds", "1", "Reflexion rounds", ["1", "2", "3"], "ablation_reflexion.tex"),
        ("self_consistency", "samples", "5", "SC samples", ["3", "5", "10"], "ablation_sc.tex"),
        ("retrieve_cot", "top_k", "2", "Retrieval top-$k$", ["1", "2", "4"], "ablation_topk.tex"),
        ("plan_execute", "max_subquestions", "3", "Sub-questions", ["1", "2", "3"], "ablation_plan.tex"),
    ]
    for scaffold, key, main_value, label, values, filename in specs:
        table = _ablation_table(summary, scaffold, key, main_value, label, values)
        if table:
            (TABLE_DIR / filename).write_text(table + "\n", encoding="utf-8")
            written.append(filename)

    robustness = _robustness_table(summary)
    if robustness:
        (TABLE_DIR / "robustness.tex").write_text(robustness + "\n", encoding="utf-8")
        written.append("robustness.tex")

    for name, table in [("recall.tex", _recall_table()),
                        ("gold_rank.tex", _rank_table()),
                        ("oracle.tex", _oracle_table(summary)),
                        ("react_budget.tex", _react_budget_table(frame)),
                        ("ablations.tex", _ablation_combined(summary))]:
        if table:
            (TABLE_DIR / name).write_text(table + "\n", encoding="utf-8")
            written.append(name)

    print("wrote:", ", ".join(written))
    print(f"total runs={len(frame)} cost=¥{frame['cost_cny'].sum():.3f}")


if __name__ == "__main__":
    main()
