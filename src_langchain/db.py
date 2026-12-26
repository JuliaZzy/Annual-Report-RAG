"""网页、命令行和迁移共用同一个 PostgreSQL 数据库。"""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")


def connect():
    url = os.getenv("RAG_DATABASE_URL")
    if url:
        return psycopg.connect(url, connect_timeout=5)
    password = os.getenv("RAG_DB_PASSWORD")
    if not password:
        raise RuntimeError("请在 .env 配置 RAG_DB_PASSWORD，并运行 docker compose up -d --wait postgres")
    return psycopg.connect(
        host="127.0.0.1", port=os.getenv("RAG_DB_PORT", "55432"),
        dbname="annual_report", user="annual_report", password=password, connect_timeout=5,
    )


def ensure_schema():
    with connect() as conn:
        # 避免首次启动的应用和建库命令并发执行 DDL。
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('annual_report_rag_schema'))")
        conn.execute((HERE / "schema.sql").read_text(encoding="utf-8"))
