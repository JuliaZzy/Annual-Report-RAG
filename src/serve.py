"""年报问答、检索过程和上传预览。启动：uvicorn src.serve:app --port 8000"""

import logging
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# macOS 上 FAISS 与 PyTorch 各自带有 OpenMP 运行库，并行执行可能崩溃。
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

# 兼容原有的 cd src && uvicorn serve:app 启动方式。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.web_reports import ReportLibrary
from src_langchain import rag_chain_lc as rag

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.library = ReportLibrary()
    yield


app = FastAPI(title="年报 RAG 问答服务", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Turn(BaseModel):
    question: str
    answer: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    stock_code: str | None = None
    year: str | None = None
    filename: str | None = None
    history: list[Turn] = Field(default_factory=list, max_length=4)


class Citation(BaseModel):
    index: int
    source: str
    chunk_id: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]


class Hit(BaseModel):
    rank: int
    source: str
    content_preview: str
    content: str


class VecChunk(Hit):
    vec_score: float


class BM25Chunk(Hit):
    bm25_score: float


class RRFChunk(Hit):
    rrf_score: float
    vec_rank: int | None
    bm25_rank: int | None


class ContextChunk(BaseModel):
    index: int
    source: str
    content: str


class DebugResponse(QueryResponse):
    question: str
    vec_results: list[VecChunk]
    bm25_results: list[BM25Chunk]
    rrf_results: list[RRFChunk]
    context_chunks: list[ContextChunk]
    targets: list[dict]
    reranked: bool
    generation_error: str | None = None


def source(doc):
    meta = doc.metadata
    name = meta.get("company_name") or meta.get("filename", "")
    if meta.get("uploaded"):
        name = meta["filename"]
    elif meta.get("company_name") and meta.get("year"):
        name += f" {meta['year']} 年报"
    return f"{name} · 第 {int(meta.get('page', 0)) + 1} 页"


def hits(pairs, score_key):
    return [
        {"rank": i, "source": source(doc), "content": doc.page_content,
         "content_preview": doc.page_content[:150], score_key: float(score)}
        for i, (doc, score) in enumerate(pairs, 1)
    ]


def describe_target(target):
    vec = hits(target["vectors"], "vec_score")
    bm25 = hits(target["keywords"], "bm25_score")
    fused = hits(target["fused"], "rrf_score")
    vector_ranks = {rag._doc_key(doc): i for i, (doc, _) in enumerate(target["vectors"], 1)}
    keyword_ranks = {rag._doc_key(doc): i for i, (doc, _) in enumerate(target["keywords"], 1)}
    for item, (doc, _) in zip(fused, target["fused"]):
        item["vec_rank"] = vector_ranks.get(rag._doc_key(doc))
        item["bm25_rank"] = keyword_ranks.get(rag._doc_key(doc))
    return {
        "filters": target["filters"], "vec_results": vec, "bm25_results": bm25,
        "rrf_results": fused, "lexical_count": len(target["lexical"]),
    }


def retrieve(req, trace):
    question = req.question.strip()
    if not question:
        raise HTTPException(422, "请输入问题")
    retriever = app.state.library.retriever
    filters = {key: value for key in ("filename", "stock_code", "year")
               if (value := getattr(req, key))}
    # 追问省略公司或年份时，沿用上一轮的检索范围。
    if req.history and not req.filename:
        previous = req.history[-1].question
        if not rag.extract_companies(question):
            companies = rag.extract_companies(previous)
            if len(companies) == 1:
                filters.setdefault("stock_code", companies[0])
        if not re.search(r"20\d{2}", question):
            years = rag.extract_years(previous, retriever.years)
            if len(years) == 1:
                filters.setdefault("year", years[0])
    try:
        docs = retriever.retrieve(question, filters, trace)
    except Exception as exc:
        logger.exception("检索失败")
        raise HTTPException(503, "检索失败，请检查 BGE 模型和本地索引") from exc
    return docs, retriever.use_rerank


def generate(req, docs):
    if not docs:
        return "当前范围内没有匹配的年报片段。", [], None
    if not os.getenv("DASHSCOPE_API_KEY"):
        return "", [], "请配置 DASHSCOPE_API_KEY 后重启服务以生成回答。"
    messages = [("system", rag.SYSTEM_PROMPT + "\n历史对话仅用于理解追问，回答以本轮参考资料为准。")]
    for turn in req.history:
        messages.extend([("human", turn.question), ("assistant", turn.answer)])
    messages.append(("human", f"【参考资料】\n{rag.format_docs(docs)}\n\n【问题】\n{req.question}"))
    try:
        answer = rag.get_llm().invoke(messages).content
    except Exception:
        logger.exception("生成失败")
        return "", [], "回答生成失败，请检查 DashScope 配置或网络连接。"
    citations = [
        Citation(index=i, source=f"[{i}] {source(doc)}", chunk_id=doc.id or rag._doc_key(doc))
        for i, doc in enumerate(docs, 1)
    ]
    return answer, citations, None


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "pipeline_ready": True}


@app.get("/reports")
def reports():
    return app.state.library.reports()


@app.post("/reports/preview")
def preview(file: UploadFile = File(...)):
    return app.state.library.preview(file)


@app.post("/reports/{preview_id}/index")
def index_report(preview_id: str):
    try:
        return app.state.library.index(preview_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("向量化失败")
        raise HTTPException(503, "向量化失败，请检查 BGE 模型和索引目录后重试") from exc


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    docs, _ = retrieve(req, None)
    answer, citations, error = generate(req, docs)
    if error:
        raise HTTPException(503, error)
    return QueryResponse(answer=answer, citations=citations)


@app.post("/query/debug", response_model=DebugResponse)
def query_debug(req: QueryRequest):
    trace = []
    docs, reranked = retrieve(req, trace)
    answer, citations, error = generate(req, docs)
    targets = [describe_target(target) for target in trace]
    context = [
        ContextChunk(index=i, source=source(doc), content=rag.clean_page_text(doc.page_content))
        for i, doc in enumerate(docs, 1)
    ]
    return DebugResponse(
        question=req.question, answer=answer, citations=citations, generation_error=error,
        context_chunks=context, targets=targets, reranked=reranked,
        vec_results=targets[0]["vec_results"], bm25_results=targets[0]["bm25_results"],
        rrf_results=targets[0]["rrf_results"],
    )
