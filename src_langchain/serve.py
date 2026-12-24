"""
RAG 问答 HTTP 服务（FastAPI + LangChain）

提供两类接口：
  /query        — 标准问答，返回答案 + 引用
  /query/debug  — 教学调试接口，逐步返回每个检索阶段的中间结果
  /             — 教学可视化 Web 页面

启动：
  cd src_langchain
  uvicorn serve:app --host 0.0.0.0 --port 8000

依赖：
  pip install fastapi uvicorn
"""

import importlib.util
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_CHAIN_PATH = Path(__file__).parent / "rag_chain_lc.py"
_STATIC_DIR = Path(__file__).parent / "static"


def _load_chain_module():
    spec = importlib.util.spec_from_file_location("rag_chain_lc", _CHAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_module = None
retriever = None
llm = None
company_names = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _module, retriever, llm, company_names
    logger.info("服务启动，初始化 LangChain RAG 链...")
    _module = _load_chain_module()
    embeddings = _module.get_embeddings()
    vectorstore = _module.get_vectorstore(embeddings)
    retriever = _module.build_retriever(vectorstore)
    llm = _module.get_llm()
    company_names = {code: names[0] for code, names in _module.COMPANIES}
    logger.info("LangChain 链初始化完成，开始接受请求")
    yield
    logger.info("服务关闭")


app = FastAPI(
    title="年报 RAG 问答服务（LangChain）",
    description="公司/年份路由 + FAISS + BM25 + RRF + bge-reranker + DashScope qwen-plus，含教学调试接口",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., example="贵州茅台2023年营业收入是多少")
    stock_code: Optional[str] = Field(None, example="600519")
    year: Optional[str] = Field(None, example="2023")


class Citation(BaseModel):
    index: int
    source: str
    chunk_id: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]


class RouteTarget(BaseModel):
    stock_code: Optional[str]
    year: Optional[str]
    company_name: Optional[str]


class VecChunk(BaseModel):
    rank: int
    vec_score: float
    source: str
    content_preview: str


class BM25Chunk(BaseModel):
    rank: int
    bm25_score: float
    source: str
    content_preview: str


class RRFChunk(BaseModel):
    rank: int
    rrf_score: float
    vec_rank: Optional[int]
    bm25_rank: Optional[int]
    lexical: bool
    source: str
    content_preview: str


class RerankChunk(BaseModel):
    rank: int
    rerank_score: float
    source: str
    content_preview: str


class ContextChunk(BaseModel):
    index: int
    source: str
    content: str


class DebugResponse(BaseModel):
    question: str
    route_targets: list[RouteTarget]
    vec_results: list[VecChunk]
    bm25_results: list[BM25Chunk]
    rrf_results: list[RRFChunk]
    rerank_results: list[RerankChunk]
    context_chunks: list[ContextChunk]
    answer: str
    citations: list[Citation]


def _preview(text: str, n: int = 180) -> str:
    text = (text or "").strip()
    return text[:n] + "…" if len(text) > n else text


def _filters(req: QueryRequest) -> tuple[Optional[str], Optional[str]]:
    stock = req.stock_code.strip() if req.stock_code else None
    year = req.year.strip() if req.year else None
    return stock or None, year or None


def _source(doc) -> str:
    return _module.format_source(doc)


def _route_targets(targets: list) -> list[RouteTarget]:
    rows = []
    for stock_code, year in targets:
        rows.append(RouteTarget(
            stock_code=stock_code,
            year=year,
            company_name=company_names.get(stock_code) if stock_code else None,
        ))
    return rows


@app.get("/", include_in_schema=False)
def index():
    """返回教学可视化页面。"""
    return FileResponse(_STATIC_DIR / "index.html")


@app.get("/health", summary="健康检查")
def health():
    if retriever is None or llm is None:
        raise HTTPException(status_code=503, detail="Pipeline 尚未初始化")
    return {"status": "ok", "pipeline_ready": True}


@app.post("/query", response_model=QueryResponse, summary="标准问答")
def query(req: QueryRequest):
    """标准问答接口，返回最终答案和来源引用。"""
    if retriever is None or llm is None:
        raise HTTPException(status_code=503, detail="Pipeline 尚未初始化")
    stock_code, year = _filters(req)
    try:
        docs = retriever.retrieve(req.question, stock_code=stock_code, year=year)
        answer = _module.generate_answer(llm, req.question, docs)
    except Exception as e:
        logger.error(f"Pipeline 异常: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    return QueryResponse(
        answer=answer,
        citations=[Citation(**c) for c in _module.citations_from_docs(docs)],
    )


@app.post("/query/debug", response_model=DebugResponse, summary="教学调试：逐步返回中间结果")
def query_debug(req: QueryRequest):
    """
    教学专用接口，逐步执行 RAG 流水线并返回每步的中间结果：

    1. 查询路由（route_targets）：从问题或过滤条件解析公司与年份
    2. 向量检索（vec_results）：每个目标 FAISS 召回
    3. BM25 检索（bm25_results）：每个目标关键词召回
    4. RRF 融合（rrf_results）：两路合并，并标出指标词命中
    5. 重排（rerank_results）：bge-reranker 精排
    6. 输入 LLM 的上下文（context_chunks）：最终入选片段全文
    7. 生成答案（answer + citations）
    """
    if retriever is None or llm is None:
        raise HTTPException(status_code=503, detail="Pipeline 尚未初始化")

    stock_code, year = _filters(req)
    try:
        trace = retriever.retrieve_debug(req.question, stock_code=stock_code, year=year)
        final_docs = trace["final_docs"]
        answer = _module.generate_answer(llm, req.question, final_docs)
    except Exception as e:
        logger.error(f"Debug Pipeline 异常: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    return DebugResponse(
        question=req.question,
        route_targets=_route_targets(trace["targets"]),
        vec_results=[
            VecChunk(
                rank=item["rank"],
                vec_score=item["score"],
                source=_source(item["doc"]),
                content_preview=_preview(item["doc"].page_content),
            )
            for item in trace["vec_results"]
        ],
        bm25_results=[
            BM25Chunk(
                rank=item["rank"],
                bm25_score=item["score"],
                source=_source(item["doc"]),
                content_preview=_preview(item["doc"].page_content),
            )
            for item in trace["bm25_results"]
        ],
        rrf_results=[
            RRFChunk(
                rank=item["rank"],
                rrf_score=item["score"],
                vec_rank=item["vec_rank"],
                bm25_rank=item["bm25_rank"],
                lexical=item["lexical"],
                source=_source(item["doc"]),
                content_preview=_preview(item["doc"].page_content),
            )
            for item in trace["rrf_results"]
        ],
        rerank_results=[
            RerankChunk(
                rank=item["rank"],
                rerank_score=item["score"],
                source=_source(item["doc"]),
                content_preview=_preview(item["doc"].page_content),
            )
            for item in trace["rerank_results"][:8]
        ],
        context_chunks=[
            ContextChunk(
                index=i + 1,
                source=_source(doc),
                content=_module.clean_page_text(doc.page_content),
            )
            for i, doc in enumerate(final_docs)
        ],
        answer=answer,
        citations=[Citation(**c) for c in _module.citations_from_docs(final_docs)],
    )
