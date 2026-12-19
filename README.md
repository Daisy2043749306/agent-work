# Do Agent Scaffolds Pay for Themselves? A Controlled Cost–Accuracy Study

Paper: [`paper/main.pdf`](paper/main.pdf) (8 pages, CVPR 2026 template).

We evaluate seven agent scaffolds — Direct, chain-of-thought (CoT),
Retrieve→CoT, ReAct, Plan-and-Execute, Self-Consistency, Reflexion — under a
single model (DeepSeek-V4.1-Flash, thinking mode disabled), a single
environment (document titles plus a deterministic lexical `search`/`read`), and
a single item set, on HotpotQA (distractor), 2WikiMultihopQA and GSM8K, 200
questions each. 13,200 runs, 39,424 API calls, CNY 37.24.

Headline result: nothing beats one CoT call over the full evidence. Reflexion
and Self-Consistency match it with no significant difference at 2.1–3.0× and
1.2–5× the cost; every retrieval-driven scaffold is significantly worse (up to
−23.5 EM points). The cause is retrieval recall, not reasoning: at the default
depth the search returns all gold paragraphs for 19% of HotpotQA and 3% of
2Wiki questions, while an oracle that supplies the gold paragraphs matches the
full-context accuracy at 26–50% of its cost.

## Layout

```
src/            experiment code (see below)
data/           HotpotQA distractor dev, 2WikiMultihopQA dev, GSM8K test (parquet)
results/runs/   one JSONL per (dataset, scaffold, seed, params) — raw per-item records
results/        summary.csv, significance.csv, significance_oracle.csv, recall.csv, usage.jsonl
figures/        cost_accuracy.pdf, scaffold_accuracy.pdf (generated)
paper/          CVPR 2026 template, sections in paper/sec/, tables in paper/tables/
```

## Reproducing

Requires Python 3.12 and `pip install -r requirements.txt`. The API key is read
from the environment and is never stored in the repository.

```bash
export DEEPSEEK_API_KEY=...          # required
export ARIS_THINKING=disabled        # default: thinking mode off
```

Every call is cached on disk under a hash of (model, messages, temperature,
output cap, thinking mode, sampling variant), so re-running a command costs
nothing and an interrupted sweep resumes exactly where it stopped.

```bash
# main comparison: 7 scaffolds x 3 datasets x 200 questions
python src/run.py --datasets hotpotqa,2wiki,gsm8k --limit 200 --workers 12

# ablations (200 questions, HotpotQA + 2Wiki)
python src/run.py --datasets hotpotqa,2wiki --scaffolds react \
    --params '{"max_steps":2}' --limit 200           # also 3, 8
python src/run.py --datasets hotpotqa,2wiki --scaffolds reflexion \
    --params '{"rounds":2}' --limit 200              # also 3
python src/run.py --datasets hotpotqa,2wiki --scaffolds self_consistency \
    --params '{"samples":3}' --limit 200             # also 10
python src/run.py --datasets hotpotqa,2wiki --scaffolds retrieve_cot \
    --params '{"top_k":1}' --limit 200               # also 4
python src/run.py --datasets hotpotqa,2wiki --scaffolds plan_execute \
    --params '{"max_subquestions":1}' --limit 200    # also 2

# robustness: all 7 scaffolds x 2 datasets x 3 seeds x 100 questions at T=0.7
python src/run.py --datasets hotpotqa,2wiki \
    --scaffolds direct_full,cot_full,retrieve_cot,react,plan_execute,self_consistency,reflexion \
    --limit 100 --seeds 0,1,2 --params '{"temperature":0.7}' --tag t07

# retrieval diagnostic: CoT over the gold supporting paragraphs
python src/run.py --datasets hotpotqa,2wiki --scaffolds cot_oracle --limit 200

# analysis (no API calls)
python src/recall.py        # results/recall.csv
python src/analyze.py       # results/summary.csv + figures/*.pdf
python src/stats.py --scaffolds direct_full,retrieve_cot,react,plan_execute,self_consistency,reflexion
python src/stats.py --scaffolds cot_oracle --datasets hotpotqa,2wiki --out significance_oracle.csv
python src/make_tables.py   # paper/tables/*.tex
```

Build the paper (TeX Live 2022 or newer):

```bash
cd paper && latexmk -pdf main.tex
```

## Code map

| file | role |
| --- | --- |
| `src/llm.py` | chat client, on-disk cache, token/cost accounting (CNY, peak-hour aware) |
| `src/data.py` | loaders producing one item schema for the three benchmarks |
| `src/scaffolds.py` | the seven scaffolds, the `search`/`read` tools, and the `cot_oracle` diagnostic |
| `src/metrics.py` | SQuAD-style EM/F1 and numeric match |
| `src/run.py` | concurrent, resumable sweep runner |
| `src/analyze.py` | aggregation, `results/summary.csv`, figures |
| `src/stats.py` | paired bootstrap significance tests |
| `src/recall.py` | offline retrieval-recall diagnostic (no API calls) |
| `src/make_tables.py` | generates every LaTeX table in `paper/tables/` |

## ARIS workflow

This paper was developed with the ARIS (Auto-Research-In-Sleep) executor +
independent cross-model reviewer loop:

- The official `dsh-aris@0.1.1` plugin was installed into the DeepSeek Harness
  web profile (`aris-skills`, `aris-scope-limits`, `aris-codex`).
- ARIS rejects self-review by the executor's model family, so the reviewer role
  is served by `Qwen/Qwen3.5-397B-A17B` through
  `../aris-paper/reviewer-bridge/server.py`, an MCP server implementing the
  ARIS reviewer contract (`codex` / `codex-reply`, result shaped
  `{threadId, content}`).
- Two cross-model review rounds were run against the paper sources, generated
  tables and result CSVs. Round 1 returned **weak reject** with 2 critical and
  4 major issues; round 2 returned **weak accept** with no critical issues.
  The verbatim reviews and the fixes applied are preserved in
  `paper/reviews/round1.md` and `paper/reviews/round2.md`.
- Every fix from the reviews is backed by a generated artifact in `results/`
  (`totals.csv`, `cost_spread.csv`, `recall_ranks.csv`,
  `seed_independence.csv`) or a generated table in `paper/tables/`
  (`gold_rank.tex`, `react_budget.tex`).

## Notes

- Costs are CNY per 1000 questions at the provider's published off-peak prices
  (input CNY 1.00/M uncached, CNY 0.02/M cached, output CNY 4.00/M), doubled in
  the provider's peak hours.
- `results/pilot*` are earlier debugging sweeps and are not used in the paper.
- 中文速览：论文在 `paper/main.pdf`；实验代码在 `src/`；原始结果在
  `results/runs/`；表格由 `python src/make_tables.py` 从结果文件生成。
