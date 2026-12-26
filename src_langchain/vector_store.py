"""PostgreSQL 存储年报原文、元数据和 BGE 向量。写入按解析版本原子发布。"""

from contextlib import contextmanager
from uuid import uuid4

from langchain_core.documents import Document
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from .db import connect, ensure_schema
from .table_parser.pipeline import VERSION


def _revision(conn):
    row = conn.execute(
        "SELECT revision FROM report_corpus WHERE parser_version = %s", (VERSION,)
    ).fetchone()
    return row[0] if row else 0


@contextmanager
def _writer():
    """同一版本的批量重建、旧索引导入和网页上传串行发布，读请求仍能看到已提交的版本。"""
    with connect() as conn:
        conn.execute(
            "INSERT INTO report_corpus (parser_version) VALUES (%s) ON CONFLICT DO NOTHING", (VERSION,)
        )
        conn.execute(
            "SELECT revision FROM report_corpus WHERE parser_version = %s FOR UPDATE", (VERSION,)
        )
        yield conn


def _insert(conn, chunks, vectors, digests):
    register_vector(conn)
    with conn.cursor() as cur, cur.copy(
        """COPY report_chunks (parser_version, id, upload_digest, content, metadata, embedding)
           FROM STDIN WITH (FORMAT BINARY)"""
    ) as copy:
        copy.set_types(["text", "text", "text", "text", "jsonb", "vector"])
        for doc, vector, digest in zip(chunks, vectors, digests, strict=True):
            copy.write_row((VERSION, doc.id or str(uuid4()), digest, doc.page_content,
                            Jsonb(doc.metadata), Vector(vector)))
    conn.execute("UPDATE report_corpus SET revision = revision + 1 WHERE parser_version = %s", (VERSION,))


def import_snapshot(chunks, vectors, upload_digests):
    """一次性导入已有向量，绝不覆盖已经在用的语料库。"""
    if not chunks:
        raise ValueError("没有可导入的分块")
    ensure_schema()
    with _writer() as conn:
        if conn.execute("SELECT 1 FROM report_chunks WHERE parser_version = %s LIMIT 1", (VERSION,)).fetchone():
            return False
        _insert(conn, chunks, vectors, upload_digests)
    return True


def replace_builtin(chunks, vectors):
    """重建内置报告，网页已确认的同名版本始终优先。"""
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("请检查分块和向量数量")
    with _writer() as conn:
        uploaded = {row[0] for row in conn.execute(
            """SELECT DISTINCT metadata->>'filename' FROM report_chunks
               WHERE parser_version = %s AND upload_digest IS NOT NULL""", (VERSION,)
        )}
        keep = [i for i, doc in enumerate(chunks) if doc.metadata["filename"] not in uploaded]
        conn.execute("DELETE FROM report_chunks WHERE parser_version = %s AND upload_digest IS NULL", (VERSION,))
        _insert(conn, (chunks[i] for i in keep), (vectors[i] for i in keep), [None] * len(keep))


class FilenameConflict(ValueError):
    pass


def _existing_upload(conn, chunks, digest, matches_builtin):
    filename = chunks[0].metadata["filename"]
    stored = [
        Document(id=key, page_content=content, metadata=meta)
        for key, content, meta in conn.execute(
            """SELECT id, content, metadata FROM report_chunks
               WHERE parser_version = %s AND upload_digest = %s ORDER BY position""", (VERSION, digest)
        )
    ]
    if stored:
        original_name = stored[0].metadata["filename"]
        if original_name != filename or stored == chunks:
            return {"filename": original_name, "count": len(stored), "existing": True}
    else:
        conflict = conn.execute(
            """SELECT upload_digest FROM report_chunks
               WHERE parser_version = %s AND metadata @> %s LIMIT 1""",
            (VERSION, Jsonb({"filename": filename})),
        ).fetchone()
        if conflict and (conflict[0] or not matches_builtin):
            raise FilenameConflict("知识库中已有同名文件，请重命名后重新上传")


def save_upload(chunks, digest, embeddings, *, matches_builtin):
    """先去重，向量化期间不占数据库连接，发布前在写锁下复核冲突。"""
    with connect() as conn:
        existing = _existing_upload(conn, chunks, digest, matches_builtin)
        if existing:
            return existing
    vectors = embeddings.embed_documents([doc.page_content for doc in chunks])
    filename = chunks[0].metadata["filename"]
    with _writer() as conn:
        existing = _existing_upload(conn, chunks, digest, matches_builtin)
        if existing:
            return existing
        conn.execute(
            """DELETE FROM report_chunks
               WHERE parser_version = %s AND metadata @> %s
                 AND (upload_digest IS NULL OR upload_digest = %s)""",
            (VERSION, Jsonb({"filename": filename}), digest),
        )
        _insert(conn, chunks, vectors, [digest] * len(chunks))
    return {"filename": filename, "count": len(chunks), "existing": False}


class PostgresVectorStore:
    """仅缓存 BM25、报表行和路由所需的文档，向量检索由数据库执行。"""

    def __init__(self, embeddings):
        self.embeddings = embeddings
        with connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            self.revision = _revision(conn)
            self.documents = [
                Document(id=key, page_content=content, metadata=meta)
                for key, content, meta in conn.execute(
                    """SELECT id, content, metadata FROM report_chunks
                       WHERE parser_version = %s ORDER BY position""", (VERSION,)
                )
            ]

    def is_current(self):
        with connect() as conn:
            return self.revision == _revision(conn)

    def similarity_search_with_score(self, query, *, k, filter=None):
        if not self.documents or k <= 0:
            return []
        vector = Vector(self.embeddings.embed_query(query)).to_text()
        with connect() as conn:
            rows = []
            if not filter:
                conn.execute("SET LOCAL hnsw.ef_search = 100")
                rows = conn.execute(
                    """SELECT id, content, metadata, embedding <-> %s::vector AS distance
                       FROM report_chunks WHERE parser_version = %s ORDER BY distance LIMIT %s""",
                    (vector, VERSION, k),
                ).fetchall()
            # 指定范围时先筛选再精确排序。HNSW 被其他解析版本挤占时也从当前版本精确补齐。
            if filter or len(rows) < min(k, len(self.documents)):
                rows = conn.execute(
                    """WITH scoped AS MATERIALIZED (
                           SELECT id, content, metadata, embedding, position FROM report_chunks
                           WHERE parser_version = %s AND metadata @> %s
                       )
                       SELECT id, content, metadata, embedding <-> %s::vector AS distance
                       FROM scoped ORDER BY distance, position LIMIT %s""",
                    (VERSION, Jsonb(filter or {}), vector, k),
                ).fetchall()
        # pgvector 的 <-> 为 L2 距离，保留原调试接口的平方 L2 定义。
        return [(Document(id=key, page_content=content, metadata=meta), distance ** 2)
                for key, content, meta, distance in rows]
