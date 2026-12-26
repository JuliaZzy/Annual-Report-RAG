"""网页端年报预览与入库。预览保留服务端原始分块，确认时只接受预览 ID。"""

import hashlib
import logging
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path
from threading import Lock

import pymupdf
from fastapi import HTTPException, UploadFile
from langchain_core.embeddings import Embeddings

from src_langchain import rag_chain_lc as rag
from src_langchain.build_index_lc import RAW_DIR, annotate_report, split_documents
from src_langchain.vector_store import FilenameConflict, PostgresVectorStore, save_upload
from src_langchain.table_parser import pipeline
from src_langchain.table_parser.documents import documents
from src_langchain.table_parser.qwen_client import QwenClient

logger = logging.getLogger(__name__)
MAX_SIZE = 50 * 1024 * 1024
PREVIEW_TTL = 3600
PDF_LOCK = Lock()


class LocalEmbeddings(Embeddings):
    """先加载现有索引，首次检索或确认入库时再初始化 BGE。"""

    @lru_cache(maxsize=1)
    def model(self):
        return rag.get_embeddings()

    def embed_documents(self, texts):
        return self.model().embed_documents(texts)

    def embed_query(self, text):
        return self.model().embed_query(text)


def parse_upload(file: UploadFile, *, online: bool = False):
    name = Path((file.filename or "").replace("\\", "/")).name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "请选择 PDF 文件")
    content = file.file.read(MAX_SIZE + 1)
    if len(content) > MAX_SIZE:
        raise HTTPException(413, "PDF 大小不能超过 50 MB")
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(400, "文件格式无效，请选择有效的 PDF")
    digest = hashlib.sha256(content).hexdigest()
    # PyMuPDF 的页面对象不能并发使用。原件、裁图和复核结果只保留到预览生成。
    with PDF_LOCK, tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"{digest}.pdf"
        path.write_bytes(content)
        try:
            with pymupdf.open(path) as pdf:
                if pdf.needs_pass:
                    raise HTTPException(400, "请先解除 PDF 密码保护")
                pages = len(pdf)
            client = QwenClient()
            if online and not client.available:
                raise HTTPException(422, "在线识别需要配置 DASHSCOPE_API_KEY，也可以取消勾选后使用本地解析")
            item = pipeline.extract(path, path.parent, client, offline=not online)
            if item["incomplete"]:
                raise HTTPException(422, "已达到解析预算，文档未处理完，无法入库")
            docs = documents(item, path)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("PDF 解析失败")
            raise HTTPException(422, "PDF 解析失败，请检查文件是否完整") from exc
    if not docs:
        hint = "请检查 PDF 和在线识别配置" if online else "扫描件可勾选在线识别后重新上传"
        raise HTTPException(422, f"未提取到通过校验的内容，{hint}")
    review_pages = [
        page["page"] for page in item["pages"]
        if page["warnings"] or any(r["status"] == "needs_review" for r in page["regions"])
    ]
    annotate_report(docs, Path(name))
    for doc in docs:
        doc.metadata["source"] = name
        doc.metadata["uploaded"] = True
    chunks = split_documents(docs)
    chunks.sort(key=lambda doc: doc.metadata["page"])
    for i, chunk in enumerate(chunks, 1):
        chunk.id = f"{digest}-{i}"
    return digest, chunks, {
        "filename": name, "parser": pipeline.VERSION, "pages": pages, "review_pages": review_pages,
        "chunks": [
            {"page": doc.metadata["page"] + 1, "type": doc.metadata["block_type"],
             "text": doc.page_content}
            for doc in chunks
        ],
    }


class ReportLibrary:
    """预览临时保存在服务内，确认后的分块与向量以 PostgreSQL 为准。"""

    def __init__(self):
        self.embeddings = LocalEmbeddings()
        self.lock = Lock()
        self.previews = {}
        self._retriever = self.load()

    def load(self):
        store = PostgresVectorStore(self.embeddings)
        return rag.AnnualReportRetriever(store, use_rerank=rag.RERANKER_PATH.exists())

    @property
    def retriever(self):
        # 网页上传、外部重建或迁移都可能让内存中的 BM25 和报表行缓存过期。
        current = self._retriever
        if not current.vectorstore.is_current():
            with self.lock:
                if current is self._retriever:
                    self._retriever = self.load()
        return self._retriever

    def reports(self):
        reports = {}
        for doc in self.retriever.vectorstore.documents:
            meta = doc.metadata
            filename = meta.get("filename") or Path(meta["source"]).name
            reports[filename] = {
                "filename": filename, "company": meta.get("company_name", ""),
                "stock_code": meta.get("stock_code", ""), "year": meta.get("year", ""),
            }
        return list(reports.values())

    def preview(self, file, *, online=False):
        digest, chunks, data = parse_upload(file, online=online)
        preview_id = uuid.uuid4().hex
        now = time.monotonic()
        with self.lock:
            self.previews = {
                key: value for key, value in self.previews.items() if value[0] > now
            }
            self.previews[preview_id] = (now + PREVIEW_TTL, digest, chunks)
        return {"preview_id": preview_id, **data}

    def index(self, preview_id):
        with self.lock:
            preview = self.previews.get(preview_id)
            if not preview or preview[0] <= time.monotonic():
                self.previews.pop(preview_id, None)
                raise HTTPException(410, "预览已过期，请重新上传")
            _, digest, chunks = preview
        original = RAW_DIR / chunks[0].metadata["filename"]
        matches_builtin = original.is_file() and hashlib.sha256(original.read_bytes()).hexdigest() == digest
        try:
            return save_upload(chunks, digest, self.embeddings, matches_builtin=matches_builtin)
        except FilenameConflict as exc:
            raise HTTPException(409, str(exc)) from exc
