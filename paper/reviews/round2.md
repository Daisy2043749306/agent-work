# ARIS-style independent review — round 2

Reviewer: `Qwen/Qwen3.5-397B-A17B` (ModelScope), executor:
`DeepSeek-V4.1-Flash`. Transport: MCP `codex` tool of
`reviewer-bridge/server.py`.

Thread: `aris-rv-61d548502e154d74`

The reviewer was explicitly asked to check whether the six round-1 concerns
were resolved, then to repeat the full factual/design/presentation check.

---

RESOLVED

(a) ReAct budget-exhaustion rates now in tables/react_budget.tex with explicit "Exhausted (%)" column matching text claims.
(b) Aggregate totals now in results/totals.csv (13200 runs, 0 errors, 39424 calls, 37.241 CNY, 7.98 hours) matching sec/4_setup.
(c) Second-hop ranking now measured in tables/gold_rank.tex and results/recall_ranks.csv with mean_rank_worst and frac_worst_outside_top4.
(d) Trace-derived claims now point to results/runs/*.jsonl in sec/4_setup.
(e) Robustness sweep now covers all seven scaffolds in tables/robustness.tex.
(f) Cost uncertainty now bounded in results/cost_spread.csv with cv_pct column (max 5.69%, median ~1.3%).

CRITICAL

none

MAJOR

1. Zero standard deviation for Reflexion at T=0.7 on HotpotQA (tables/robustness.tex shows 62.0 ± 0.0) is suspicious—three independent seeds producing identical accuracy to one decimal place suggests either an artifact of small sample size (100 questions) or potential caching/reuse issues. The summary.csv confirms seed_std=0.0 for this cell.

2. The claim that ReAct "degenerates to a single call" on GSM8K (sec/5.1) is slightly misleading: tables/scaffolds.tex shows ReAct uses 1.00 calls/q on GSM8K, but src/scaffolds.py shows the loop still runs (it just gets "(no documents available)" observations). The accuracy loss is attributed to "action grammar and two-line reply format displacing reasoning," which is plausible but not directly measured—the paper does not isolate format overhead from loop overhead.

3. The robustness sweep uses 100 questions (a subset) rather than the full 200, which reduces statistical power for those comparisons. The paper acknowledges this but the absolute values in tables/robustness.tex differ from tables/main.tex partly due to subset effects, making direct comparison harder.

MINOR

1. Abstract rounds "59.5% and 91.5%" to "60% and 92%" while sec/5.2 gives precise values—acceptable but slightly inconsistent presentation.

2. Section 5.1: "Plan-and-Execute loses 11.0 and 17.0" omits dataset names mid-sentence; context clarifies but explicit labeling would improve readability.

3. Section 6 Discussion: "3.8× cheaper" for oracle on HotpotQA (3.15/0.82=3.84) is rounded down; consistent with other rounding but worth noting.

4. Table tab:recall uses EM↑ and EM↓ notation defined in caption but not referenced in main text—readers must scan caption to understand.

VERDICT

weak accept

The authors have systematically addressed all six concerns from the previous review round with concrete artifacts. Every quantitative claim in the paper text now matches the CSV data and generated tables within acceptable rounding. The experimental design is sound for its stated scope: same model, same evidence, paired comparisons, and transparent cost accounting. The conclusions are appropriately limited to the regime of small candidate sets with weak retrieval, and limitations are honestly acknowledged. The main remaining concern is the suspiciously zero variance in one robustness cell and the inherent narrowness of the evaluation regime—but these do not invalidate the core finding that scaffolds do not pay for themselves when all evidence fits in context. The paper makes a valuable, reproducible contribution by measuring cost and accuracy jointly rather than reporting accuracy alone.

---

## Fixes applied (executor)

- Verified the zero-variance cell is not a cache artefact: the three seeds
  disagree on 12 and 13 of the 100 predictions and their token totals differ
  (432,771 / 432,569 / 433,178). Evidence written to
  `results/seed_independence.csv` and reported in Sec. 5.4.
- Reworded the GSM8K ReAct sentence and stated explicitly that the loop and
  format overhead were not separated.
- Stated in Sec. 5.4 that the 100-question sweep has about half the power of
  the main comparison and is used to check the grouping.
- Made the abstract and Sec. 5.1 numbers consistent with the tables.
