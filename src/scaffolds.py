"""Agent scaffolds.

All scaffolds answer the same question under the same environment: the agent
sees the question plus the *titles* of the documents it may consult, and can
pull document text through a deterministic lexical search (`search`) or a
direct read (`read`). Scaffolds differ in how they spend calls and tokens:

  direct_full       one call, all documents in context, no reasoning
  cot_full          one call, all documents in context, chain-of-thought
  retrieve_cot      lexical search with the question, then one CoT call
  react             iterative thought/action loop over search/read/finish
  plan_execute      plan sub-questions, answer each with retrieval, synthesize
  self_consistency  n sampled CoT answers, majority vote
  reflexion         CoT answer, critique, revise (r rounds)

On GSM8K there is no corpus, so the retrieval tools return nothing and the
scaffolds reduce to their reasoning part — which is exactly the overhead we
want to measure.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from llm import Usage, chat

_TOKEN = re.compile(r"[a-z0-9]+")
_ANSWER = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)
_ACTION = re.compile(r"action\s*:\s*(search|read|finish)\s*\[(.*?)\]", re.IGNORECASE | re.DOTALL)

ANSWER_INSTRUCTION = (
    "End your reply with a final line of the form 'Answer: <answer>'. "
    "The answer must be as short as possible: a name, an entity, a number, or yes/no."
)


# ─── retrieval ───────────────────────────────────────────────────────────────

def _tokens(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


def search(query: str, paragraphs: List[Dict[str, str]], k: int = 2) -> List[Dict[str, str]]:
    """Deterministic lexical search: query-term overlap, length-normalised."""
    if not paragraphs:
        return []
    query_terms = Counter(_tokens(query))
    scored: List[Tuple[float, int, Dict[str, str]]] = []
    for index, paragraph in enumerate(paragraphs):
        doc_terms = Counter(_tokens(paragraph["title"] + " " + paragraph["text"]))
        overlap = sum(min(count, doc_terms[term]) for term, count in query_terms.items())
        if overlap == 0:
            continue
        score = overlap / math.sqrt(max(sum(doc_terms.values()), 1))
        scored.append((score, -index, paragraph))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [paragraph for _, _, paragraph in scored[:k]]


def read(title: str, paragraphs: List[Dict[str, str]]) -> Optional[Dict[str, str]]:
    wanted = title.strip().lower()
    for paragraph in paragraphs:
        if paragraph["title"].strip().lower() == wanted:
            return paragraph
    for paragraph in paragraphs:
        if wanted and wanted in paragraph["title"].strip().lower():
            return paragraph
    return None


def render(paragraphs: List[Dict[str, str]]) -> str:
    if not paragraphs:
        return "(no documents available)"
    return "\n\n".join(f"[{p['title']}]\n{p['text']}" for p in paragraphs)


def titles_block(paragraphs: List[Dict[str, str]]) -> str:
    if not paragraphs:
        return "(no documents available)"
    return "\n".join(f"- {p['title']}" for p in paragraphs)


def context_text(item: Dict[str, Any], mode: str) -> str:
    if mode == "full":
        return render(item["paragraphs"])
    return f"Documents you may consult:\n{titles_block(item['paragraphs'])}"


# ─── answer parsing ──────────────────────────────────────────────────────────

def extract_answer(text: str) -> str:
    matches = _ANSWER.findall(text or "")
    if matches:
        return matches[-1].strip().strip('"').strip()
    lines = [line.strip() for line in (text or "").strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _call(messages: List[Dict[str, str]], usage: Usage, temperature: float,
          max_tokens: int, model: str, variant: str = "") -> str:
    return chat(messages, model=model, temperature=temperature, max_tokens=max_tokens,
                usage=usage, variant=variant)


# ─── scaffolds ───────────────────────────────────────────────────────────────

def direct_full(item, usage, model, temperature=0.0, **_) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": "You answer questions from the given documents. " + ANSWER_INSTRUCTION},
        {"role": "user", "content": f"{context_text(item, 'full')}\n\nQuestion: {item['question']}\n\n"
                                    f"Reply with the final line only."},
    ]
    text = _call(messages, usage, temperature, 96, model)
    return {"prediction": extract_answer(text), "calls": 1, "trace": []}


def cot_full(item, usage, model, temperature=0.0, **_) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": "You answer questions from the given documents. "
                                      "Reason step by step, then finish. " + ANSWER_INSTRUCTION},
        {"role": "user", "content": f"{context_text(item, 'full')}\n\nQuestion: {item['question']}"},
    ]
    text = _call(messages, usage, temperature, 512, model)
    return {"prediction": extract_answer(text), "calls": 1, "trace": []}


def retrieve_cot(item, usage, model, temperature=0.0, top_k=2, **_) -> Dict[str, Any]:
    hits = search(item["question"], item["paragraphs"], k=top_k)
    messages = [
        {"role": "system", "content": "You answer questions from the retrieved documents. "
                                      "Reason step by step, then finish. " + ANSWER_INSTRUCTION},
        {"role": "user", "content": f"{render(hits)}\n\nQuestion: {item['question']}"},
    ]
    text = _call(messages, usage, temperature, 512, model)
    return {"prediction": extract_answer(text), "calls": 1, "trace": [h["title"] for h in hits]}


REACT_SYSTEM = (
    "You answer a question by consulting a small document collection, one action per turn.\n"
    "Available actions:\n"
    "  search[query]   - returns the two most relevant documents\n"
    "  read[title]     - returns the full text of one document\n"
    "  finish[answer]  - give the final answer and stop\n"
    "Reply with exactly two lines:\n"
    "Thought: <one sentence>\n"
    "Action: <action>\n"
    "Use finish[] as soon as you can answer."
)


def react(item, usage, model, temperature=0.0, max_steps=5, **_) -> Dict[str, Any]:
    transcript: List[str] = []
    trace: List[str] = []
    messages = [
        {"role": "system", "content": REACT_SYSTEM},
        {"role": "user", "content": f"{context_text(item, 'retrieval')}\n\nQuestion: {item['question']}"},
    ]
    calls = 0
    for _ in range(max_steps):
        text = _call(messages, usage, temperature, 256, model)
        calls += 1
        transcript.append(text)
        match = _ACTION.search(text)
        if not match:
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": "Reply with Thought: then Action: finish[answer]."})
            continue
        action, argument = match.group(1).lower(), match.group(2).strip()
        if action == "finish":
            return {"prediction": argument, "calls": calls, "trace": trace}
        if action == "search":
            hits = search(argument, item["paragraphs"], k=2)
            observation = render(hits) if hits else "(no matching documents)"
            trace.append(f"search:{argument}")
        else:
            paragraph = read(argument, item["paragraphs"])
            observation = render([paragraph]) if paragraph else f"(no document titled '{argument}')"
            trace.append(f"read:{argument}")
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": f"Observation:\n{observation}"})

    messages.append({"role": "user", "content": "You are out of steps. " + ANSWER_INSTRUCTION})
    text = _call(messages, usage, temperature, 256, model)
    calls += 1
    return {"prediction": extract_answer(text), "calls": calls, "trace": trace}


def plan_execute(item, usage, model, temperature=0.0, top_k=2, max_subquestions=3, **_) -> Dict[str, Any]:
    plan_messages = [
        {"role": "system", "content": "You decompose a question into the minimum number of "
                                      "sub-questions needed to answer it. Output a numbered list, "
                                      f"at most {max_subquestions} lines, no extra text."},
        {"role": "user", "content": item["question"]},
    ]
    plan_text = _call(plan_messages, usage, temperature, 256, model)
    subquestions = []
    for line in plan_text.splitlines():
        cleaned = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
        if cleaned and len(subquestions) < max_subquestions:
            subquestions.append(cleaned)
    if not subquestions:
        subquestions = [item["question"]]

    findings = []
    trace = []
    calls = 1
    for sub in subquestions:
        hits = search(sub, item["paragraphs"], k=top_k)
        trace.append(f"search:{sub}")
        messages = [
            {"role": "system", "content": "Answer the sub-question from the retrieved documents. "
                                          "Be concise and factual."},
            {"role": "user", "content": f"{render(hits)}\n\nSub-question: {sub}"},
        ]
        answer = _call(messages, usage, temperature, 256, model)
        calls += 1
        findings.append(f"Q: {sub}\nA: {answer.strip()}")

    messages = [
        {"role": "system", "content": "You answer the original question from the sub-answers. " + ANSWER_INSTRUCTION},
        {"role": "user", "content": f"Question: {item['question']}\n\nFindings:\n" + "\n\n".join(findings)},
    ]
    text = _call(messages, usage, temperature, 256, model)
    calls += 1
    return {"prediction": extract_answer(text), "calls": calls, "trace": trace}


def self_consistency(item, usage, model, temperature=0.7, samples=5, **_) -> Dict[str, Any]:
    answers = []
    for index in range(samples):
        messages = [
            {"role": "system", "content": "You answer questions from the given documents. "
                                          "Reason step by step, then finish. " + ANSWER_INSTRUCTION},
            {"role": "user", "content": f"{context_text(item, 'full')}\n\nQuestion: {item['question']}"},
        ]
        # Each sample must be a distinct request: without the variant tag the
        # on-disk cache would return the first sample for all n of them and the
        # vote would silently collapse to a single sample.
        text = _call(messages, usage, temperature, 512, model, variant=f"sc-{index}")
        answers.append(extract_answer(text))
    counts = Counter(answers)
    best = counts.most_common(1)[0][0] if counts else ""
    return {"prediction": best, "calls": samples, "trace": answers}


def reflexion(item, usage, model, temperature=0.0, rounds=1, **_) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": "You answer questions from the given documents. "
                                      "Reason step by step, then finish. " + ANSWER_INSTRUCTION},
        {"role": "user", "content": f"{context_text(item, 'full')}\n\nQuestion: {item['question']}"},
    ]
    text = _call(messages, usage, temperature, 512, model)
    prediction = extract_answer(text)
    calls = 1
    trace = [prediction]
    for _ in range(rounds):
        critique_messages = [
            {"role": "system", "content": "You are a strict reviewer. Find concrete errors, missing "
                                          "evidence, or unsupported steps in the candidate answer. "
                                          "If it is correct, say so in one line."},
            {"role": "user", "content": f"{context_text(item, 'full')}\n\nQuestion: {item['question']}\n\n"
                                        f"Candidate answer and reasoning:\n{text}"},
        ]
        critique = _call(critique_messages, usage, temperature, 384, model)
        calls += 1
        revise_messages = [
            {"role": "system", "content": "Revise the answer using the critique. " + ANSWER_INSTRUCTION},
            {"role": "user", "content": f"{context_text(item, 'full')}\n\nQuestion: {item['question']}\n\n"
                                        f"Previous attempt:\n{text}\n\nCritique:\n{critique}"},
        ]
        text = _call(revise_messages, usage, temperature, 512, model)
        calls += 1
        prediction = extract_answer(text)
        trace.append(prediction)
    return {"prediction": prediction, "calls": calls, "trace": trace}


def cot_oracle(item, usage, model, temperature=0.0, **_) -> Dict[str, Any]:
    """Diagnostic upper bound, not part of the scaffold comparison.

    Identical to `cot_full` except that the context is the gold supporting
    paragraphs instead of the full candidate set. It isolates how much of the
    retrieval-driven scaffolds' loss is attributable to retrieval: whatever this
    scores is what perfect retrieval would buy. Falls back to the full candidate
    set when the item carries no supporting-fact annotation.
    """
    support = {title.strip().lower() for title in item["meta"].get("support_titles", [])}
    paragraphs = [p for p in item["paragraphs"] if p["title"].strip().lower() in support]
    if not paragraphs:
        paragraphs = item["paragraphs"]
    messages = [
        {"role": "system", "content": "You answer questions from the given documents. "
                                      "Reason step by step, then finish. " + ANSWER_INSTRUCTION},
        {"role": "user", "content": f"{render(paragraphs)}\n\nQuestion: {item['question']}"},
    ]
    text = _call(messages, usage, temperature, 512, model)
    return {"prediction": extract_answer(text), "calls": 1,
            "trace": [p["title"] for p in paragraphs]}


SCAFFOLDS = {
    "direct_full": direct_full,
    "cot_full": cot_full,
    "retrieve_cot": retrieve_cot,
    "react": react,
    "plan_execute": plan_execute,
    "self_consistency": self_consistency,
    "reflexion": reflexion,
    "cot_oracle": cot_oracle,
}

# Scaffolds whose output is deterministic at temperature 0 need a single seed.
DETERMINISTIC = {"direct_full", "cot_full", "retrieve_cot", "react", "plan_execute",
                 "reflexion", "cot_oracle"}

# Diagnostic conditions that are not part of the scaffold comparison.
DIAGNOSTIC = {"cot_oracle"}
