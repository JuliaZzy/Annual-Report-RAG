"""网页端年报预览与入库。预览保留服务端原始分块，确认时只接受预览 ID。"""

import hashlib
import logging
import tempfile
import time
import uuid
from functools import lru_cache
from inspect import signature
from pathlib import Path
from threading import Lock

import pymupdf
from fastapi import HTTPException, UploadFile
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src_langchain import rag_chain_lc as rag
from src_langchain.build_index_lc import RAW_DIR, annotate_report, split_documents
from src_langchain.pdf_parser import parse_pdf
from src_langchain.pdf_parser.paths import deepdoc_model_dir

logger = logging.getLogger(__name__)
UPLOAD_DIR = rag.VECTORSTORE_DIR.parent / "web_uploads"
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


def read_pdf(path: Path):
    try:
        deepdoc_model_dir()
    except FileNotFoundError:
        pass
    else:
        return "DeepDOC", parse_pdf(path)

    # 纯文本 PDF 的轻量解析路径。表格单独提取，避免同一行重复出现在正文。
    docs = []
    table_options = {}
    if "use_layout" in signature(pymupdf.table.find_tables).parameters:
        table_options["use_layout"] = False
    with pymupdf.open(path) as pdf:
        for page in pdf:
            tables = page.find_tables(**table_options).tables
            blocks = page.get_text("blocks", sort=True)
            text = "\n".join(
                block[4].strip() for block in blocks
                if block[6] == 0 and not any(
                    pymupdf.Rect(block[:4]).intersects(table.bbox) for table in tables
                )
            ).strip()
            if text:
                docs.append(Document(
                    page_content=text, metadata={"page": page.number, "block_type": "text"},
                ))
            for table in tables:
                content = table.to_markdown().strip()
                if content:
                    docs.append(Document(
                        page_content=content, metadata={"page": page.number, "block_type": "table"},
                    ))
    return "PyMuPDF", docs


def parse_upload(file: UploadFile):
    name = Path((file.filename or "").replace("\\", "/")).name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "请选择 PDF 文件")
    content = file.file.read(MAX_SIZE + 1)
    if len(content) > MAX_SIZE:
        raise HTTPException(413, "PDF 大小不能超过 50 MB")
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(400, "文件格式无效，请选择有效的 PDF")
    # PyMuPDF 的页面对象不能并发使用。
    with PDF_LOCK, tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "upload.pdf"
        path.write_bytes(content)
        try:
            with pymupdf.open(path) as pdf:
                if pdf.needs_pass:
                    raise HTTPException(400, "请先解除 PDF 密码保护")
                pages = len(pdf)
            parser, docs = read_pdf(path)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("PDF 解析失败")
            raise HTTPException(422, "PDF 解析失败，请检查文件是否完整") from exc
    if not docs:
        raise HTTPException(422, "未提取到文本，扫描件需要 DeepDOC 权重")
    annotate_report(docs, Path(name))
    for doc in docs:
        doc.metadata["source"] = name
        doc.metadata["uploaded"] = True
    chunks = split_documents(docs)
    chunks.sort(key=lambda doc: doc.metadata["page"])
    digest = hashlib.sha256(content).hexdigest()
    for i, chunk in enumerate(chunks, 1):
        chunk.id = f"{digest}-{i}"
    return digest, chunks, {
        "filename": name, "parser": parser, "pages": pages,
        "chunks": [
            {"page": doc.metadata["page"] + 1, "type": doc.metadata["block_type"],
             "text": doc.page_content}
            for doc in chunks
        ],
    }


class ReportLibrary:
    """每份上传文档单独保存，重启时合并到随仓库发布的索引。"""

    def __init__(self):
        self.embeddings = LocalEmbeddings()
        self.lock = Lock()
        self.previews = {}
        self.retriever = self.load()

    def load(self, extra=None):
        store = rag.get_vectorstore(self.embeddings)
        uploads = [
            FAISS.load_local(str(directory), self.embeddings, allow_dangerous_deserialization=True)
            for directory in sorted(UPLOAD_DIR.glob("[0-9a-f]*")) if directory.is_dir()
        ]
        if extra is not None:
            uploads.append(extra)
        # 同一份内置年报重新分块时，用新分块覆盖网页中的旧版本。
        replaced = {doc.metadata["filename"] for item in uploads
                    for doc in item.docstore._dict.values()}
        old_ids = [key for key, doc in store.docstore._dict.items()
                   if doc.metadata.get("filename") in replaced]
        if old_ids:
            store.delete(old_ids)
        for item in uploads:
            store.merge_from(item)
        return rag.AnnualReportRetriever(store, use_rerank=rag.RERANKER_PATH.exists())

    def reports(self):
        reports = {}
        for doc in self.retriever.vectorstore.docstore._dict.values():
            meta = doc.metadata
            filename = meta.get("filename") or Path(meta["source"]).name
            reports[filename] = {
                "filename": filename, "company": meta.get("company_name", ""),
                "stock_code": meta.get("stock_code", ""), "year": meta.get("year", ""),
            }
        return list(reports.values())

    def preview(self, file):
        digest, chunks, data = parse_upload(file)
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
            target = UPLOAD_DIR / digest
            filename = chunks[0].metadata["filename"]
            if target.exists():
                stored = next(doc for doc in self.retriever.vectorstore.docstore._dict.values()
                              if doc.id == f"{digest}-1")
                return {"filename": stored.metadata["filename"], "count": len(chunks), "existing": True}
            if any(report["filename"] == filename for report in self.reports()):
                original = RAW_DIR / filename
                if not original.is_file() or hashlib.sha256(original.read_bytes()).hexdigest() != digest:
                    raise HTTPException(409, "知识库中已有同名文件，请重命名后重新上传")

            # 先构建完整的新快照，再原子发布。失败后仍能用同一个预览重试。
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=UPLOAD_DIR) as directory:
                store = FAISS.from_documents(chunks, self.embeddings, ids=[doc.id for doc in chunks])
                store.save_local(directory)
                updated = self.load(store)
                Path(directory).rename(target)
                self.retriever = updated
            return {"filename": filename, "count": len(chunks), "existing": False}
