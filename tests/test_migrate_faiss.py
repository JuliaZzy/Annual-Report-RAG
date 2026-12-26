"""用临时旧索引校验离线迁移，不调用模型或连接数据库。"""

import pickle
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from src_langchain.migrate_faiss import read_snapshot
from src_langchain.table_parser import pipeline


@unittest.skipUnless(find_spec("faiss") and find_spec("langchain_community"), "需要旧版索引依赖")
class MigrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.base = self.root / "faiss_lc_v6"
        self.base.mkdir()
        self.uploads = self.root / "web_uploads" / pipeline.VERSION
        self.uploads.mkdir(parents=True)

    def test_snapshot_preserves_alignment_and_overlays_current_uploads(self):
        import faiss
        from langchain_community.docstore.in_memory import InMemoryDocstore

        index = faiss.IndexFlatL2(512)
        index.add(np.eye(3, 512, dtype=np.float32))
        faiss.write_index(index, str(self.base / "index.faiss"))
        store = InMemoryDocstore({
            key: Document(page_content=key, metadata={"filename": filename})
            for key, filename in (("c", "保留.pdf"), ("a", "保留.pdf"), ("b", "覆盖.pdf"))
        })
        mapping = {0: "a", 1: "b", 2: "c"}
        (self.base / "index.pkl").write_bytes(pickle.dumps((store, mapping)))
        digest = "d" * 64
        upload = faiss.IndexFlatL2(512)
        upload.add(np.eye(1, 512, k=3, dtype=np.float32))
        doc = Document(page_content="证券简称：示例科技", metadata={"filename": "覆盖.pdf", "uploaded": True})
        uploaded = InMemoryDocstore({digest + "-1": doc})
        (self.uploads / (digest + ".pkl")).write_bytes(pickle.dumps((upload, uploaded, {0: digest + "-1"})))
        (self.uploads / "backup.pkl").write_bytes(b"invalid")
        (self.uploads.parent / ("e" * 64 + ".pkl")).write_bytes(b"invalid")

        docs, vectors, digests = read_snapshot(self.root)
        self.assertEqual([d.id for d in docs], ["a", "c", digest + "-1"])
        self.assertEqual(docs[-1].metadata["company_name"], "示例科技")
        self.assertEqual(digests, [None, None, digest])
        np.testing.assert_array_equal(vectors, np.eye(4, 512, dtype=np.float32)[[0, 2, 3]])

    def test_unrecognized_pickle_types_are_rejected(self):
        (self.base / "index.pkl").write_bytes(pickle.dumps(Path("unexpected")))
        with self.assertRaises(pickle.UnpicklingError):
            read_snapshot(self.root)
