"""Logging of conversations and feedback.

Uses PostgreSQL when POSTGRES_HOST is set (docker-compose), else a local
SQLite file so the app also runs without Docker.
"""

import os
import sqlite3
from datetime import datetime, timezone

USE_PG = bool(os.getenv("POSTGRES_HOST"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    rewritten_query TEXT,
    sources TEXT,
    response_time REAL,
    relevance TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost REAL,
    timestamp TIMESTAMP NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    conversation_id TEXT REFERENCES conversations(id),
    feedback INTEGER NOT NULL,
    timestamp TIMESTAMP NOT NULL
);
"""


def connect():
    if USE_PG:
        import psycopg
        return psycopg.connect(
            host=os.environ["POSTGRES_HOST"], dbname=os.getenv("POSTGRES_DB", "cooking"),
            user=os.getenv("POSTGRES_USER", "postgres"), password=os.getenv("POSTGRES_PASSWORD", "postgres"),
        )
    return sqlite3.connect(os.getenv("SQLITE_PATH", "cooking.db"))


def _ph(sql):
    return sql.replace("?", "%s") if USE_PG else sql


def init_db():
    with connect() as conn:
        for stmt in SCHEMA.split(";"):
            if stmt.strip():
                conn.execute(stmt)


def save_conversation(cid, question, r):
    with connect() as conn:
        conn.execute(_ph(
            "INSERT INTO conversations VALUES (?,?,?,?,?,?,?,?,?,?,?)"),
            (cid, question, r["answer"], r["rewritten_query"],
             ", ".join(s["dish"] for s in r["sources"]), r["response_time"], r.get("relevance"),
             r.get("prompt_tokens", 0), r.get("completion_tokens", 0), r.get("cost", 0.0),
             datetime.now(timezone.utc)),
        )


def save_feedback(cid, feedback):
    with connect() as conn:
        conn.execute(_ph("INSERT INTO feedback VALUES (?,?,?)"), (cid, feedback, datetime.now(timezone.utc)))
