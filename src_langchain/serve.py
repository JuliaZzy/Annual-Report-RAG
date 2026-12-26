"""年报问答、检索过程和上传预览。启动：uvicorn src_langchain.serve:app --port 8000"""

import logging
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# 限制 macOS 上本地模型的 OpenMP 线程数。
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

# 兼容 cd src_langchain && uvicorn serve:app 启动方式。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src_langchain.web_reports import ReportLibrary
from src_langchain import conversations, rag_chain_lc as rag
from src_langchain.db import ensure_schema

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
OWNER_COOKIE = "annual_report_owner"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_schema()
    app.state.library = ReportLibrary()
    yield


app = FastAPI(title="年报 RAG 问答服务", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(psycopg.Error)
async def database_error(request: Request, exc: psycopg.Error):
    logger.error("数据库操作失败：%s", type(exc).__name__)
    return JSONResponse({"detail": "数据库读写失败，请检查 PostgreSQL 服务后重试"}, status_code=503)


class Turn(BaseModel):
    question: str
    answer: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None
    stock_code: str | None = None
    year: str | None = None
    filename: str | None = None
    history: list[Turn] = Field(default_factory=list, max_length=4)


class Citation(BaseModel):
    index: int
    source: str
    chunk_id: str


class QueryResponse(BaseModel):
    conversation_id: UUID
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
    lexical: bool
    table_matches: list[str]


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
    lexical = {rag._doc_key(doc) for doc in target["lexical"]}
    for item, (doc, _) in zip(fused, target["fused"]):
        key = rag._doc_key(doc)
        item["vec_rank"] = vector_ranks.get(key)
        item["bm25_rank"] = keyword_ranks.get(key)
        item["lexical"] = key in lexical
        item["table_matches"] = target["table_matches"].get(key, [])
    return {
        "search_query": target["search_query"],
        "filters": target["filters"], "vec_results": vec, "bm25_results": bm25,
        "rrf_results": fused, "lexical_count": len(target["lexical"]),
    }


def _is_refinement(text):
    """只将简短的口径、子项或页码提示视作省略原问题的追问。"""
    return len(text) <= 50 and re.search(
        r"其中\s*[：:]|(?:账面(?:金额|价值)|期[初末]余额|\d+\s*页)(?:是多少|多少)?[呢啊吧吗的。？！?!\s]*$",
        text,
    ) is not None


def _followup_query(question, history, retriever, filters):
    """用最近的完整用户问题补齐追问；历史回答中的数字不参与检索。"""
    if not history:
        return question
    companies = rag.extract_companies(question, retriever.companies)
    has_year = re.search(r"(?<!\d)20\d{2}(?!\d)", question)
    previous = history[-1].question
    if not companies and not has_year and _is_refinement(question):
        for turn in reversed(history):
            previous = turn.question.strip()
            topic = previous
            # 最新一轮的口径和时点优先，避免把“期初”和“期末”一起传给检索器。
            if re.search(r"母公司|合并", question):
                topic = re.sub(r"母公司|合并", "", topic)
            if re.search(r"期[初末]|年[初末]", question):
                topic = re.sub(r"期[初末]|上?年[初末]", "", topic)
            if re.search(r"账面|余额", question):
                topic = re.sub(r"本期增加|本期减少|新增|转入", "", topic)
            question = f"{topic} {question}"
            if (not _is_refinement(previous) or rag.extract_companies(previous, retriever.companies)
                    or re.search(r"20\d{2}", previous)):
                break
    if not filters.get("filename"):
        codes = rag.extract_companies(previous, retriever.companies)
        if not companies and len(codes) == 1 and not filters.get("stock_code"):
            key = "company_name" if codes[0] in retriever.names_without_code else "stock_code"
            filters.setdefault(key, codes[0])
        if not has_year and (not companies or companies == codes):
            years = rag.extract_years(previous, retriever.years)
            if len(years) == 1:
                filters.setdefault("year", years[0])
    return question


def retrieve(req, trace):
    question = req.question.strip()
    if not question:
        raise HTTPException(422, "请输入问题")
    # 向量在库中检索，BM25 在内存检索。若期间有新版本提交，丢弃混合结果并重试一次。
    for _ in range(2):
        retriever = app.state.library.retriever
        filters = {key: value for key in ("filename", "stock_code", "year")
                   if (value := getattr(req, key))}
        search = _followup_query(question, req.history, retriever, filters)
        try:
            docs = retriever.retrieve(search, filters, trace)
        except Exception as exc:
            logger.exception("检索失败")
            raise HTTPException(503, "检索失败，请检查 BGE 模型和 PostgreSQL 向量库") from exc
        if retriever is app.state.library.retriever:
            return docs, retriever.use_rerank
        if trace is not None:
            trace.clear()
    raise HTTPException(503, "年报库正在更新，请稍后重试")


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
    store = app.state.library.retriever.vectorstore
    return {"status": "ok", "pipeline_ready": bool(store.documents)}


@app.get("/reports")
def reports():
    return app.state.library.reports()


@app.post("/reports/preview")
def preview(file: UploadFile = File(...), online: bool = Form(False)):
    return app.state.library.preview(file, online=online)


@app.post("/reports/{preview_id}/index")
def index_report(preview_id: str):
    try:
        return app.state.library.index(preview_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("向量化失败")
        raise HTTPException(503, "向量化失败，请检查 BGE 模型和 PostgreSQL 向量库后重试") from exc


def _owner(request: Request, response: Response) -> UUID:
    """打开历史列表时就分配身份，首次提问途中刷新也能找回已完成的回答。"""
    try:
        owner_id = UUID(request.cookies.get(OWNER_COOKIE, ""))
    except ValueError:
        owner_id = uuid4()
    response.headers["Cache-Control"] = "private, no-store"
    response.set_cookie(
        OWNER_COOKIE, str(owner_id), max_age=365 * 24 * 60 * 60,
        httponly=True, samesite="strict", secure=request.url.scheme == "https",
    )
    return owner_id


@app.get("/conversations")
def recent_conversations(request: Request, response: Response):
    return conversations.list_conversations(_owner(request, response))


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: UUID, request: Request, response: Response):
    return conversations.load_conversation(_owner(request, response), conversation_id)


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
        conversation_id=req.conversation_id or uuid4(),
        question=req.question, answer=answer, citations=citations, generation_error=error,
        context_chunks=context, targets=targets, reranked=reranked,
        vec_results=targets[0]["vec_results"] if targets else [],
        bm25_results=targets[0]["bm25_results"] if targets else [],
        rrf_results=targets[0]["rrf_results"] if targets else [],
    )


def _ask(req: QueryRequest, request: Request, response: Response, *, debug: bool):
    owner_id = _owner(request, response)
    if req.conversation_id is not None:
        history = conversations.recent_history(owner_id, req.conversation_id)
        req.history = [Turn(**turn) for turn in history]
    result = query_debug(req)
    if result.generation_error and not debug:
        raise HTTPException(503, result.generation_error)
    conversations.save_turn(owner_id, req, result)
    return result


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request, response: Response):
    return _ask(req, request, response, debug=False)


@app.post("/query/debug", response_model=DebugResponse)
def query_debug_http(req: QueryRequest, request: Request, response: Response):
    return _ask(req, request, response, debug=True)
