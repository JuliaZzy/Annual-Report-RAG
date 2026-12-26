"""手动将本项目可信的 v6 FAISS 快照一次性导入空的 pgvector 知识库。"""

import pickle
import re

import numpy as np
from langchain_core.documents import Document

from src_langchain.build_index_lc import BASE_DIR, complete_report_metadata
from src_langchain.table_parser import pipeline


class _SnapshotReader(pickle.Unpickler):
    """仅允许旧快照用到的类型。FAISS 也读取原生二进制，仍须确认文件来源可信。"""

    def find_class(self, module, name):
        if (module, name) == ("langchain_core.documents.base", "Document"):
            return Document
        if (module, name) == ("langchain_community.docstore.in_memory", "InMemoryDocstore"):
            from langchain_community.docstore.in_memory import InMemoryDocstore

            return InMemoryDocstore
        if name == "IndexFlatL2" and module.startswith("faiss.swigfaiss"):
            import faiss

            return faiss.IndexFlatL2
        raise pickle.UnpicklingError(f"快照中含有不支持的类型 {module}.{name}")


def _read_index(path, *, uploaded):
    import faiss

    with path.open("rb") as file:
        snapshot = _SnapshotReader(file).load()
    if uploaded:
        index, store, keys = snapshot
    else:
        store, keys = snapshot
        index = faiss.read_index(str(path.with_suffix(".faiss")))
    if not isinstance(index, faiss.IndexFlatL2) or index.d != 512 or not index.ntotal:
        raise ValueError(f"{path} 不是有效的 512 维 L2 索引")
    if index.ntotal != len(keys) or set(keys.values()) != set(store._dict):
        raise ValueError(f"{path} 的文档和向量数量或 ID 不匹配")
    # FAISS 的位置映射才是向量顺序，不能依赖文档字典的插入顺序。
    docs = []
    for position in range(index.ntotal):
        key = keys[position]
        doc = store._dict[key]
        doc.id = key
        docs.append(doc)
    if uploaded:
        complete_report_metadata(docs)
    return docs, index.reconstruct_n(0, index.ntotal)


def read_snapshot(root=BASE_DIR / "vectorstore"):
    """沿用旧网页的合并规则，当前解析版本的上传覆盖同名内置报告。"""
    base, vectors = _read_index(root / "faiss_lc_v6" / "index.pkl", uploaded=False)
    uploads = []
    for path in sorted((root / "web_uploads" / pipeline.VERSION).glob("*.pkl")):
        if re.fullmatch(r"[0-9a-f]{64}", path.stem):
            docs, rows = _read_index(path, uploaded=True)
            uploads.append((path.stem, docs, rows))
    replaced = {doc.metadata["filename"] for _, docs, _ in uploads for doc in docs}
    keep = [i for i, doc in enumerate(base) if doc.metadata["filename"] not in replaced]
    chunks = [base[i] for i in keep]
    batches = [vectors[keep]]
    digests = [None] * len(chunks)
    for digest, docs, rows in uploads:
        chunks.extend(docs)
        batches.append(rows)
        digests.extend([digest] * len(docs))
    if len({doc.id for doc in chunks}) != len(chunks):
        raise ValueError("快照中有重复的分块 ID，已中止导入")
    return chunks, np.concatenate(batches), digests


def main():
    from src_langchain.vector_store import import_snapshot

    try:
        chunks, vectors, digests = read_snapshot()
    except ImportError as exc:
        raise SystemExit(f"读取旧索引需要安装 faiss-cpu 和 langchain-community（{exc}）") from exc
    except (OSError, EOFError, pickle.UnpicklingError, KeyError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"无法读取 v6 快照，请检查 vectorstore 下的文件是否完整（{exc}）") from exc
    if import_snapshot(chunks, vectors, digests):
        reports = {doc.metadata["filename"] for doc in chunks}
        print(f"已导入 {len(reports)} 份报告，{len(chunks)} 个分块（含 {sum(map(bool, digests))} 个上传分块）。")
    else:
        print("知识库已有数据，跳过导入。")


if __name__ == "__main__":
    main()
