"""FastAPI app: POST /question, POST /feedback, and a small web page at /."""

import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import db, rag
from .ingest import load_indexes

app = FastAPI(title="Home Cooking Assistant")
idx = load_indexes()
db.init_db()


class Question(BaseModel):
    question: str


class Feedback(BaseModel):
    conversation_id: str
    feedback: int  # +1 or -1


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.post("/question")
def question(q: Question):
    if not q.question.strip():
        raise HTTPException(400, "Empty question")
    result = rag.answer(idx, q.question)
    relevance, usage = rag.judge(q.question, result["answer"])
    result["relevance"] = relevance
    for k in ("prompt_tokens", "completion_tokens", "cost"):
        result[k] += usage[k]
    cid = str(uuid.uuid4())
    db.save_conversation(cid, q.question, result)
    return {"conversation_id": cid, **result}


@app.post("/feedback")
def feedback(f: Feedback):
    if f.feedback not in (1, -1):
        raise HTTPException(400, "feedback must be 1 or -1")
    db.save_feedback(f.conversation_id, f.feedback)
    return {"status": "ok"}
