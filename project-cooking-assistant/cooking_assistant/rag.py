"""RAG flow: (optional) query rewrite -> hybrid search -> (optional) LLM rerank -> answer."""

import time

from .llm import chat, parse_json
from .search import SEARCHERS

REWRITE_PROMPT = """Rewrite the user's cooking question into a short search query for a recipe
database. Keep dish names, ingredients, cuisines and constraints (vegan, quick,
breakfast...). Translate to English if needed. Return only the query.

Question: {question}"""

RERANK_PROMPT = """Here are candidate recipes for the question below. Return a JSON list of the
ids ordered from most to least useful for answering it. Return only JSON.

Question: {question}

Candidates:
{candidates}"""

PROMPTS = {
    # v1: minimal instruction
    "basic": """Answer the question using the recipes below.

QUESTION: {question}

RECIPES:
{context}""",
    # v2: role, grounding rules, format guidance. Chosen by evaluation/evaluate_rag.py
    "structured": """You are a friendly home-cooking assistant. Answer the QUESTION using ONLY
the facts in RECIPES. Mention the dish name(s) you rely on. If the recipes do
not contain the answer, say so and suggest the closest recipe. Be concise:
a short paragraph or a short numbered list. Answer in the language of the question.

QUESTION: {question}

RECIPES:
{context}""",
}

FIELDS = ["dish", "cuisine", "meal_type", "main_ingredients", "cook_time_min", "difficulty", "steps", "tips"]


def format_doc(d):
    return "\n".join(f"{f}: {d[f]}" for f in FIELDS)


def rewrite_query(question):
    q, usage = chat(REWRITE_PROMPT.format(question=question))
    return q.strip().strip('"'), usage


def rerank(question, docs, k):
    cands = "\n\n".join(f"id: {d['id']}\n{format_doc(d)}" for d in docs)
    text, usage = chat(RERANK_PROMPT.format(question=question, candidates=cands))
    try:
        order = [str(i) for i in parse_json(text)]
    except Exception:
        return docs[:k], usage
    by_id = {d["id"]: d for d in docs}
    ranked = [by_id[i] for i in order if i in by_id]
    ranked += [d for d in docs if d not in ranked]
    return ranked[:k], usage


def _add(total, usage):
    for key, v in usage.items():
        total[key] = total.get(key, 0) + v


def answer(idx, question, search="hybrid", prompt="structured",
           use_rewrite=True, use_rerank=False, k=5):
    t0 = time.time()
    usage = {}
    query = question
    if use_rewrite:
        query, u = rewrite_query(question)
        _add(usage, u)

    docs = SEARCHERS[search](idx, query, k=10 if use_rerank else k)
    if use_rerank:
        docs, u = rerank(question, docs, k)
        _add(usage, u)

    context = "\n\n".join(format_doc(d) for d in docs)
    text, u = chat(PROMPTS[prompt].format(question=question, context=context))
    _add(usage, u)

    return {
        "answer": text,
        "rewritten_query": query,
        "sources": [{"id": d["id"], "dish": d["dish"]} for d in docs],
        "response_time": time.time() - t0,
        **usage,
    }


JUDGE_PROMPT = """You evaluate a cooking assistant. Classify how well the ANSWER addresses the
QUESTION as RELEVANT, PARTLY_RELEVANT or NON_RELEVANT.
Return JSON only: {{"relevance": "...", "explanation": "..."}}

QUESTION: {question}
ANSWER: {answer}"""


def judge(question, answer_text):
    text, usage = chat(JUDGE_PROMPT.format(question=question, answer=answer_text))
    try:
        return parse_json(text).get("relevance", "UNKNOWN"), usage
    except Exception:
        return "UNKNOWN", usage
