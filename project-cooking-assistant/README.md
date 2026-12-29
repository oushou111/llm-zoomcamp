# Home Cooking Assistant

A RAG application that answers home-cooking questions — ingredients, steps,
tips, quick or vegan ideas — from a curated set of 50 recipes, using DeepSeek
as the LLM. Questions can be asked in any language (e.g. Chinese or English).

## Problem

Recipe websites are long, ad-heavy and hard to search for the one thing you
need ("why do my eggs get tough?", "something vegan in 30 minutes?"). A plain
LLM answers fluently but may invent steps. This assistant retrieves the
relevant recipes first and answers **only from them**, naming the dish it used.

## Dataset

[`data/recipes.csv`](data/recipes.csv): 50 recipes written for this project
(Chinese, Italian, Indian, Thai, Japanese, Korean, Mexican, Middle Eastern,
American, French). Columns: `dish, cuisine, meal_type, main_ingredients,
cook_time_min, difficulty, steps, tips`.

[`data/ground_truth.csv`](data/ground_truth.csv): 250 evaluation questions
(5 per recipe) generated with the LLM by
[`evaluation/generate_ground_truth.py`](evaluation/generate_ground_truth.py).

## How it works

```
question ─► query rewrite (LLM: normalize + translate to English)
         ─► hybrid search: minsearch text search + LSA vector search, fused with RRF
         ─► prompt with top-5 recipes ─► DeepSeek answer
         ─► LLM judge rates relevance ─► logged to PostgreSQL ─► Grafana
```

| Component | File |
|---|---|
| Ingestion (CSV → text index + vector index) | [`cooking_assistant/ingest.py`](cooking_assistant/ingest.py) |
| Retrieval: text / vector / hybrid | [`cooking_assistant/search.py`](cooking_assistant/search.py) |
| RAG flow, rewrite, rerank, judge | [`cooking_assistant/rag.py`](cooking_assistant/rag.py) |
| API + web UI | [`cooking_assistant/app.py`](cooking_assistant/app.py) |
| Logging (Postgres, SQLite fallback) | [`cooking_assistant/db.py`](cooking_assistant/db.py) |

Vectors are TF-IDF + truncated SVD (latent semantic analysis, scikit-learn),
so no embedding API is needed.

## Evaluation

### Retrieval (250 questions, top-5) — `python -m evaluation.evaluate_retrieval`

| Approach | Hit rate | MRR |
|---|---|---|
| text, no boost | 0.980 | 0.909 |
| text, hand-tuned field boosts | 0.960 | 0.824 |
| vector (LSA) | 0.968 | **0.924** |
| **hybrid (RRF)** — used | **0.984** | 0.898 |

Field boosting hurt, so it was dropped. Hybrid search gives the best hit rate;
since all 5 retrieved recipes go to the LLM, hit rate matters most.

### RAG answers (50 sampled questions, LLM-as-a-judge) — `python -m evaluation.evaluate_rag`

| Configuration | RELEVANT | PARTLY | NON | Avg cost (USD) | Avg time (s) |
|---|---|---|---|---|---|
| basic prompt | 1.00 | 0 | 0 | 0.00021 | 0.7 |
| **structured prompt** — used | 1.00 | 0 | 0 | 0.00023 | 0.7 |
| structured + rewrite + LLM rerank | 0.96 | 0.02 | 0.02 | 0.00062 | 1.7 |

Both prompts scored the same on these English questions. The structured
prompt is used because it forces grounding, names the source dish and replies
in the user's language. LLM re-ranking cost ~3x more without improving
quality, so it is off by default (`use_rerank=True` enables it).

**Query rewriting** is kept: the recipes are in English, so the Chinese
question `番茄炒蛋怎么让鸡蛋更嫩？` retrieves **nothing** without rewriting,
and *Tomato and Egg Stir-Fry* first with it.

## Monitoring

Every answer is logged with response time, tokens, cost and an LLM-judge
relevance label; 👍/👎 feedback from the UI goes to a `feedback` table.
Grafana (provisioned automatically) shows 7 panels: response time, relevance
distribution, user feedback, cost over time, tokens over time, questions per
hour, and recent conversations.

## Running it

### With Docker (everything: app + PostgreSQL + Grafana)

```bash
cp .env.example .env        # put your DeepSeek API key in it
docker compose up --build
```

- App: http://localhost:8000
- Grafana: http://localhost:3000 (admin / admin) → dashboard "Home Cooking Assistant"

### Locally without Docker (logs to SQLite)

Requires [uv](https://docs.astral.sh/uv/). Python 3.12; versions pinned in `uv.lock` / `requirements.txt`.

```bash
uv sync
uv run uvicorn cooking_assistant.app:app --port 8000
```

### API

```bash
curl -X POST localhost:8000/question -H "Content-Type: application/json" \
     -d '{"question": "Something vegan with chickpeas for dinner?"}'
curl -X POST localhost:8000/feedback -H "Content-Type: application/json" \
     -d '{"conversation_id": "<id from above>", "feedback": 1}'
```

### Re-run the evaluation

```bash
uv run python -m evaluation.generate_ground_truth   # regenerates data/ground_truth.csv
uv run python -m evaluation.evaluate_retrieval
uv run python -m evaluation.evaluate_rag
```

## Evaluation criteria checklist

| Criterion | Where |
|---|---|
| Problem description | [Problem](#problem) |
| Retrieval flow (KB + LLM) | [How it works](#how-it-works) |
| Retrieval evaluation (4 approaches) | [Evaluation](#evaluation) |
| LLM evaluation (3 configurations) | [Evaluation](#evaluation) |
| Interface (FastAPI + web UI) | `cooking_assistant/app.py` |
| Ingestion (Python script) | `cooking_assistant/ingest.py` |
| Monitoring (feedback + 7-panel dashboard) | [Monitoring](#monitoring) |
| Containerization (docker-compose) | `docker-compose.yml` |
| Reproducibility | [Running it](#running-it) |
| Best practices: hybrid search, re-ranking, query rewriting | `search.py`, `rag.py` |
