# ARIS-style independent review — round 1

Reviewer: `Qwen/Qwen3.5-397B-A17B` (ModelScope), a model family different from
the executor `DeepSeek-V4.1-Flash`. Transport: the MCP `codex` tool of
`reviewer-bridge/server.py`, which implements the ARIS reviewer contract
(`codex` / `codex-reply`, result shaped `{threadId, content}`).

Thread: `aris-rv-c932ed8be8354951`

The reviewer was given the paper sources, generated tables, result CSVs and
core experiment code, and was asked to verify every quantitative claim against
the artifacts.

---

CRITICAL (factual errors / unsupported claims; location + corrected value)

1. **Section 5.3 (paper/sec/5_results.tex, paragraph on ReAct step budget)**: The claim "With a five-step budget the agent uses 2.6 calls on HotpotQA and 3.6 on 2Wiki, and exhausts the budget on only 0.5% and 5.0% of questions" contains unsupported exhaustion rates. The average calls (2.6, 3.6) are supported by results/summary.csv (2.635, 3.56), but the exhaustion percentages (0.5%, 5.0%) are not present in any provided CSV or table. Similarly, "at eight steps exhaustion drops to 0.0% and 1.0%" is unsupported. These specific percentages cannot be verified from the artifacts.

2. **Section 4.3 (paper/sec/4_setup.tex, subsection Totals)**: The aggregate statistics "36,128 API calls, 29.2M input tokens and 1.4M output tokens, CNY 35.45 in total" cannot be directly verified from the provided CSVs without external summation across all rows. While individual row data appears internally consistent, these totals are asserted without a verifiable breakdown in the artifacts.

MAJOR (design or presentation problems a reviewer would raise)

1. **Unsupported mechanistic claim (Section 5.2, paper/sec/5_results.tex)**: The paper states "a lexical overlap score ranks the second hop of a bridge question far below the first" as the explanation for why increasing k doesn't fully close the gap. However, no evidence for this specific ranking behavior is provided in the artifacts—the recall.csv shows aggregate recall rates but not per-hop analysis or ranking positions of gold paragraphs. This is an interpretive claim presented as a measured finding.

2. **Trace data not provided**: The paper repeatedly references trace analysis ("The reason is visible in the traces" in Section 5.3; "The traces rule out the obvious explanation" in Section 6), but the trace files (individual run records in results/runs/*.jsonl mentioned in the task description) are not included in the provided artifacts. Claims derived from trace analysis cannot be independently verified.

3. **Robustness sweep scope**: Section 5.4 and Table robustness.tex cover only 5 scaffolds (Direct, CoT, ReAct, Self-Consistency, Reflexion), excluding Retrieve→CoT and Plan-and-Execute. The abstract claims "The ranking is unchanged at temperature 0.7 across three seeds" without qualifying that two scaffolds were not tested under these conditions. This should be explicitly scoped.

4. **Cost ratio claims lack uncertainty bounds**: The paper reports cost ratios (e.g., "2.1–3.0×" for Reflexion) as precise ranges, but the underlying cost measurements depend on peak/off-peak timing which varies per call. No confidence intervals or sensitivity analysis is provided for cost ratios, even though accuracy differences have bootstrap CIs.

MINOR (wording, typos, formatting)

1. **Table recall.tex column header ambiguity**: The "Complete" column shows values like 19.0, 3.0, 42.5 without a "%" symbol or explicit note that these are percentages. While context makes this clear, it's inconsistent with the "Recall" column which uses the same scale but could be clearer.

2. **Abstract phrasing**: "reflection and self-consistency match it at 2.1–3.0× and 1.2–5× the cost" — the ranges are given in different orders (Reflexion: low-to-high; Self-consistency: low-to-high), but the actual computed ranges from Table main.tex are approximately 2.1–3.0× and 1.17–4.95×. The rounding to 1.2 and 5.0 is acceptable but slightly asymmetric.

3. **Section 5.1**: "Plan-and-Execute loses 2.5 points there (p=0.014)" — the significance.csv shows p_value=0.0136, which rounds to 0.014, but the paper uses two significant figures elsewhere for p-values (e.g., "p=0.023"). Minor inconsistency in precision.

4. **Table scaffolds.tex**: The "$T$" column header uses math mode but the values (0, 0.7) are not consistently formatted—some tables use $0$ while this one uses plain 0.

VERDICT (weak reject)

This paper presents a well-structured controlled comparison of agent scaffolds with internally consistent accuracy and cost data. The core finding—that retrieval-driven scaffolds underperform single-pass CoT when evidence fits in context—is supported by the provided CSVs and tables. However, several specific quantitative claims (ReAct budget exhaustion rates, aggregate token/cost totals, mechanistic explanations for retrieval failure) are not verifiable from the provided artifacts. The reliance on trace analysis that is not included in the submission is particularly problematic for reproducibility. The experimental design is sound and the limitations section is appropriately scoped, but the unsupported numerical claims and missing trace data prevent full verification of the paper's assertions. I recommend revision to either include the trace-derived statistics in the provided artifacts or remove the specific percentages that cannot be verified from the summary data.

---

## Fixes applied (executor)

- Added `paper/tables/react_budget.tex` and `results/...` support for ReAct calls/exhaustion.
- Added `results/totals.csv` (runs, calls, tokens, cost, wall clock).
- Replaced the interpretive hop-ranking claim with measurements in
  `paper/tables/gold_rank.tex` and `results/recall_ranks.csv`.
- Added a data-availability pointer to `results/runs/*.jsonl` and replaced
  "visible in the traces" with a table reference.
- Extended the robustness sweep to all seven scaffolds (1,200 new runs).
- Added `results/cost_spread.csv` for the cost-ratio uncertainty.
