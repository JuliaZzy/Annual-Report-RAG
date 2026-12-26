"""与 Docker 中的 pgvector 联调，不下载模型，不写入用户语料库。"""

import unittest
from unittest.mock import Mock

import psycopg
from langchain_core.documents import Document

from src_langchain.build_index_lc import build_vectorstore
from src_langchain.vector_store import (
    FilenameConflict, PostgresVectorStore, import_snapshot, replace_builtin, save_upload,
)
from src_langchain.web_reports import ReportLibrary
from tests import isolated_database


def doc(key, file, **meta):
    return Document(id=key, page_content="分块 " + key, metadata={"filename": file, **meta})


def vector(x):
    return [x] + [0.0] * 511


class PostgresVectorTests(unittest.TestCase):
    def test_search_filters_before_limit_and_returns_squared_distance(self):
        with isolated_database():
            chunks = [doc(str(i), "别家.pdf", year="2022") for i in range(120)]
            chunks += [doc("a", "甲.pdf", year="2023", stock_code="000001"),
                       doc("b", "甲.pdf", year="2023", stock_code="000001")]
            vectors = [vector(i / 100) for i in range(120)] + [vector(3), vector(2)]
            self.assertTrue(import_snapshot(chunks, vectors, [None] * len(chunks)))
            self.assertFalse(import_snapshot(chunks, vectors, [None] * len(chunks)))
            embeddings = Mock()
            embeddings.embed_query.return_value = vector(0)
            store = PostgresVectorStore(embeddings)
            nearest = store.similarity_search_with_score("查询", k=2)
            self.assertEqual(nearest[0], (chunks[0], 0))
            self.assertEqual(len(store.similarity_search_with_score("查询", k=120)), 120)
            scoped = store.similarity_search_with_score(
                "查询", filter={"year": "2023", "stock_code": "000001"}, k=2,
            )
            self.assertEqual(scoped, [(chunks[-1], 4), (chunks[-2], 9)])
            self.assertEqual(store.similarity_search_with_score("查询", filter={"filename": "甲.pdf"}, k=1),
                             scoped[:1])
            self.assertEqual(store.similarity_search_with_score("查询", filter={"year": "2021"}, k=2), [])

    def test_rebuild_preserves_uploads_and_updates_other_readers(self):
        with isolated_database():
            other = ReportLibrary()
            embeddings = Mock()
            embeddings.embed_documents.return_value = [vector(1)]
            first = build_vectorstore([doc("1", "原件.pdf")], embeddings)
            self.assertEqual(first.documents[0].id, "1")
            upload = [doc("u", "原件.pdf", uploaded=True)]
            digest = "a" * 64
            with self.assertRaises(FilenameConflict):
                save_upload(upload, digest, embeddings, matches_builtin=False)
            self.assertFalse(save_upload(upload, digest, embeddings, matches_builtin=True)["existing"])
            self.assertTrue(save_upload(upload, digest, embeddings, matches_builtin=True)["existing"])
            with self.assertRaises(FilenameConflict):
                save_upload(upload, "b" * 64, embeddings, matches_builtin=True)
            self.assertEqual(embeddings.embed_documents.call_count, 2)
            replace_builtin([doc("2", "原件.pdf"), doc("3", "新.pdf")], [vector(2), vector(3)])
            self.assertFalse(first.is_current())
            self.assertEqual([d.id for d in other.retriever.vectorstore.documents], ["u", "3"])

    def test_updating_one_legacy_upload_keeps_another_with_the_same_name(self):
        with isolated_database():
            chunks = [doc(key, "同名.pdf", uploaded=True) for key in ("a", "b")]
            digests = ["a" * 64, "b" * 64]
            import_snapshot(chunks, [vector(0), vector(1)], digests)
            embeddings = Mock()
            embeddings.embed_documents.return_value = [vector(2)]
            updated = doc("a", "同名.pdf", uploaded=True, year="2025")
            save_upload([updated], digests[0], embeddings, matches_builtin=False)
            self.assertEqual(PostgresVectorStore(None).documents, [chunks[1], updated])

    def test_failed_write_rolls_back_deletion_and_revision(self):
        with isolated_database():
            original = doc("a", "年报.pdf")
            replace_builtin([original], [vector(2)])
            before = PostgresVectorStore(None)
            with self.assertRaises(psycopg.Error):
                replace_builtin([doc("b", "更新.pdf")], [[1.0]])
            self.assertTrue(before.is_current())
            self.assertEqual(PostgresVectorStore(None).documents, [original])
