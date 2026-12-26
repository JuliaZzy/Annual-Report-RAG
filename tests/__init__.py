"""PostgreSQL 集成测试只在显式启用时运行，每次使用独立的临时 schema。"""

import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch
from uuid import uuid4


@contextmanager
def isolated_database():
    if os.getenv("RAG_TEST_DB") != "1":
        raise unittest.SkipTest("设置 RAG_TEST_DB=1 并启动项目 PostgreSQL 后运行")
    from src_langchain import db

    name = "rag_test_" + uuid4().hex
    with db.connect() as conn:
        conn.execute(f"CREATE SCHEMA {name}")
    try:
        with patch.dict(os.environ, {"PGOPTIONS": f"-c search_path={name},public"}):
            with db.connect() as conn:
                if conn.execute("SELECT current_schema()").fetchone()[0] != name:
                    raise RuntimeError("测试 schema 未生效")
            db.ensure_schema()
            yield
    finally:
        with db.connect() as conn:
            conn.execute(f"DROP SCHEMA {name} CASCADE")
