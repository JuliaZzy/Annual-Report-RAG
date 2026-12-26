"""使用临时 PostgreSQL schema 验证 HTTP 会话，模型和检索均离线替身。"""

import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src_langchain import serve
from tests import isolated_database


def retrieve(req, trace):
    doc = Document(id="a1", page_content="营业收入 10 元", metadata={"filename": "示例.pdf", "page": 1})
    trace.append(dict(filters={"filename": req.filename}, vectors=[(doc, 0.1)], keywords=[],
                      fused=[(doc, 0.02)], lexical=[], table_matches={}, search_query=req.question))
    return [doc], False


class ConversationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(isolated_database())
        stack.enter_context(patch.object(serve, "ReportLibrary"))
        stack.enter_context(patch.object(serve, "retrieve", side_effect=retrieve))
        stack.enter_context(patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-only"}))
        self.llm = stack.enter_context(patch.object(serve.rag, "get_llm")).return_value
        self.llm.invoke.return_value.content = "10 元 [1]"

    def test_reopen_with_cookie_and_resume_then_isolate_another_browser(self):
        question = "营业收入是多少？"
        with TestClient(serve.app) as client:
            response = client.post("/query/debug", json={"question": question, "filename": "示例.pdf"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("HttpOnly", response.headers["set-cookie"])
            cookie = client.cookies[serve.OWNER_COOKIE]
            result = response.json()
            cid = result["conversation_id"]
            self.assertEqual(result["citations"][0]["chunk_id"], "a1")
            self.assertEqual(result["targets"][0]["vec_results"][0]["vec_score"], 0.1)

        # 新生命周期只保留浏览器 Cookie，校验原始引用、筛选条件和检索过程。
        with TestClient(serve.app) as client:
            self.assertEqual(client.get("/conversations").json(), [])
            self.assertEqual(client.get(f"/conversations/{cid}").status_code, 404)
            body = {"conversation_id": cid, "question": "同比增长多少？"}
            self.assertEqual(client.post("/query", json=body).status_code, 404)
            self.llm.invoke.assert_called_once()

            client.cookies.set(serve.OWNER_COOKIE, cookie, domain="testserver.local")
            recent = client.get("/conversations")
            self.assertIn("no-store", recent.headers["cache-control"])
            self.assertEqual(recent.json()[0]["title"], question)
            saved = client.get(f"/conversations/{cid}").json()["turns"]
            self.assertEqual(saved[0]["filename"], "示例.pdf")
            self.assertEqual(saved[0]["result"], result)

            body["history"] = [{"question": "伪造历史", "answer": "不要使用"}]
            followup = client.post("/query", json=body).json()
            self.assertEqual(set(followup), {"conversation_id", "answer", "citations"})
            self.assertEqual(followup["conversation_id"], cid)
            messages = self.llm.invoke.call_args.args[0]
            self.assertEqual(messages[1:-1], [("human", question), ("assistant", "10 元 [1]")])
            turns = client.get(f"/conversations/{cid}").json()["turns"]
            self.assertEqual([t["question"] for t in turns], [question, body["question"]])
            self.assertEqual(turns[1]["result"]["context_chunks"], result["context_chunks"])

    def test_only_last_four_successful_turns_in_prompt(self):
        with TestClient(serve.app) as client:
            cid = None
            for i in range(5):
                body = {"question": f"问题{i}", "conversation_id": cid}
                cid = client.post("/query", json=body).json()["conversation_id"]
            body = {"question": "未生成回答", "conversation_id": cid}
            with patch.dict(os.environ, {"DASHSCOPE_API_KEY": ""}):
                self.assertEqual(client.post("/query", json=body).status_code, 503)
                self.assertTrue(client.post("/query/debug", json=body).json()["generation_error"])

            client.post("/query", json={"question": "继续", "conversation_id": cid})
            messages = self.llm.invoke.call_args.args[0]
            self.assertEqual(messages[1:-1:2], [("human", f"问题{i}") for i in range(1, 5)])
            turns = client.get(f"/conversations/{cid}").json()["turns"]
            self.assertEqual(len(turns), 7)
            self.assertTrue(turns[-2]["result"]["generation_error"])

    def test_failed_write_rolls_back_conversation(self):
        with TestClient(serve.app) as client:
            self.assertEqual(client.get("/conversations").json(), [])
            # 在写入第二张表前触发错误，验证第一张表没有空对话残留。
            with patch.object(serve.conversations, "Jsonb", side_effect=psycopg.OperationalError):
                self.assertEqual(client.post("/query", json={"question": "问题"}).status_code, 503)
            self.assertEqual(client.get("/conversations").json(), [])
