"""按浏览器隔离对话，保留答复生成当时的引用和检索过程。"""

from uuid import UUID

from fastapi import HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src_langchain.db import connect


def list_conversations(owner_id: UUID):
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """SELECT id, title, updated_at FROM conversations
               WHERE owner_id = %s ORDER BY updated_at DESC, id""",
            (owner_id,),
        ).fetchall()


def _get_conversation(cur, owner_id, conversation_id):
    row = cur.execute(
        "SELECT id, title FROM conversations WHERE owner_id = %s AND id = %s",
        (owner_id, conversation_id),
    ).fetchone()
    if not row:
        raise HTTPException(404, "未找到该对话")
    return row


def load_conversation(owner_id: UUID, conversation_id: UUID):
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        conversation = _get_conversation(cur, owner_id, conversation_id)
        conversation["turns"] = cur.execute(
            """SELECT question, filename, stock_code, year, result
               FROM conversation_turns WHERE conversation_id = %s ORDER BY id""",
            (conversation_id,),
        ).fetchall()
        return conversation


def recent_history(owner_id: UUID, conversation_id: UUID):
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        _get_conversation(cur, owner_id, conversation_id)
        turns = cur.execute(
            """SELECT question, result->>'answer' AS answer
               FROM conversation_turns
               WHERE conversation_id = %s AND result->>'answer' <> ''
                 AND result->>'generation_error' IS NULL
               ORDER BY id DESC LIMIT 4""",
            (conversation_id,),
        ).fetchall()
        return turns[::-1]


def save_turn(owner_id: UUID, req, result):
    """生成结束后再开启事务，首轮与对话一起写入，避免生成时占用连接。"""
    with connect() as conn:
        if req.conversation_id is None:
            conn.execute(
                "INSERT INTO conversations (id, owner_id, title) VALUES (%s, %s, %s)",
                (result.conversation_id, owner_id, req.question.strip()[:80]),
            )
        else:
            updated = conn.execute(
                """UPDATE conversations SET updated_at = clock_timestamp()
                   WHERE id = %s AND owner_id = %s""",
                (req.conversation_id, owner_id),
            )
            if not updated.rowcount:
                raise HTTPException(404, "未找到该对话")
        conn.execute(
            """INSERT INTO conversation_turns
               (conversation_id, question, filename, stock_code, year, result)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (result.conversation_id, req.question, req.filename, req.stock_code,
             req.year, Jsonb(result.model_dump(mode="json"))),
        )
