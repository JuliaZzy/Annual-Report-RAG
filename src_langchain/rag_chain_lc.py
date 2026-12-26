"""
RAG 问答链（LangChain LCEL 版）

检索链路：公司/年份路由 → pgvector + BM25 混合召回 → RRF 融合 → bge-reranker 重排 → LLM 生成。

LCEL（LangChain Expression Language）核心概念：
  - 所有组件都是 Runnable（有 .invoke() / .stream() / .batch() 接口）
  - | 操作符串联 Runnable，上一个的输出是下一个的输入
  - RunnablePassthrough() 透传当前输入（用于多变量 context）
  - 整条链本身也是 Runnable，可以直接 chain.invoke(question)

使用方式：
  python rag_chain_lc.py                        # 交互式
  python rag_chain_lc.py --query "茅台2023营收"
  python rag_chain_lc.py --query "..." --with-sources  # 附带来源

依赖：
  pip install -r requirements.txt
  export DASHSCOPE_API_KEY="sk-xxx"
"""

import os
import sys
import re
import argparse
import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src_langchain.statement_rows import balance_sheet_rows, match_rows

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR        = Path(__file__).parent.parent
MODELS_DIR      = BASE_DIR / "models"
BGE_MODEL_PATH  = MODELS_DIR / "bge-small-zh-v1.5"


RERANKER_PATH   = MODELS_DIR / "bge-reranker-base"
# bge 中文检索的官方 query 指令。只加在查询侧，文档向量建库时不加。
BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

# 内置语料的公司别名和年份。检索器加载时还会读入上传报告的公司和年份。
COMPANIES = (
    ("600519", ("贵州茅台", "茅台")),
    ("000858", ("五粮液",)),
    ("601318", ("中国平安",)),
    ("300750", ("宁德时代", "宁德")),
    ("002415", ("海康威视", "海康")),
)
CORPUS_YEARS = range(2021, 2024)

TOP_K_EACH = 20          # 每个目标的单路召回数和融合候选数
RERANK_BATCH_SIZE = 24  # 所有候选分批打分
TOP_K_SINGLE = 10        # 单目标的上下文条数
MIN_PER_TARGET = 2      # 多目标查询按组选择，候选不足时保留实际数量
MAX_PER_TARGET = 5
RRF_K        = 60

# 问题里出现这些词时，优先召回正文里真正写了该指标的块。
# 按更具体的词放前面：「销售毛利率」要先于「毛利率」。
SPECIFIC_TERMS = (
    "基本每股收益",
    "销售毛利率",
    "毛利率",
    "研发费用率",
    "研发费用",
    "研发投入",
    "保险业务收入",
    "归属于上市公司股东的净利润",
    "归属于母公司股东的净利润",
    "净利润",
    "营业总收入",
    "营业收入",
)


load_dotenv(BASE_DIR / ".env")

DASHSCOPE_URL   = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_MODEL       = "qwen-plus"

SYSTEM_PROMPT = """你是一个专业的财务分析助手，专门回答关于中国上市公司年度报告的问题。

回答规则：
1. 只使用【参考资料】里已经写明的数字和表述。不要把万元自行换算成亿元，不要补充资料中没有的同比、比例或排名。
2. 问题指定了公司或年份时，只用该公司、该年份的资料。多年份或多家公司要分开写，不要把不同年份的数字混在一起。
3. 资料不足以回答时，直接说"根据提供的资料无法回答此问题"。
4. 不回答实时股价、买卖建议和个人财富。年报没有写明的未来计划，不要当成确定事实。
5. 同一张表经常并列本年和上年。只取问题所问年份、或标注为「本期」的数字；「上期」「上年」「调整前」的数字不要当成答案。
6. 每个数据结论后紧跟本轮支持它的资料编号，如[1]。同一结论有多份依据时连续标注，如[1][2]。不得编造编号。
7. 询问研发费用时，若已指定口径，只回答该口径。未指定且资料同时支持合并和母公司口径时，分列两项并各自引用。仅有一种时标明该口径。不得把合并数当作子公司单体数，也不得将研发投入直接当作研发费用。回答简洁。
8. 询问资产负债表中多个项目下的同名子项时，按主项目逐一核对紧随的“其中”行。未指定口径时优先合并报表，写明口径。账面价值默认取期末余额。不得借用主项目合计、期初余额、本期增加额、原值或某个研发项目的数字。子项行存在但金额栏为空时写“该行未列金额”并引用该行，不推断为零。未找到对应行或列名不明时说明证据不足。"""
# ── 组件初始化 ────────────────────────────────────────────────────────────────

def get_llm():
    """
    LangChain ChatOpenAI 指向 DashScope。
    任何 OpenAI 接口兼容的服务只需改 base_url 和 model_name。
    """
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise EnvironmentError("请设置环境变量 DASHSCOPE_API_KEY")

    return ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=api_key,
        openai_api_base=DASHSCOPE_URL,
        temperature=0.1,
    )


def get_embeddings():
    """复用与 build_index_lc.py 相同的 embedding 模型（必须一致，否则向量空间不匹配）。"""
    from langchain_huggingface import HuggingFaceEmbeddings

    model_path = str(BGE_MODEL_PATH) if BGE_MODEL_PATH.exists() else "BAAI/bge-small-zh-v1.5"
    return HuggingFaceEmbeddings(
        model_name=model_path,
        cache_folder=str(MODELS_DIR),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(embeddings):
    """命令行与评估读取同一个 PostgreSQL 语料库。"""
    from src_langchain.db import ensure_schema
    from src_langchain.vector_store import PostgresVectorStore

    ensure_schema()
    store = PostgresVectorStore(embeddings)
    if not store.documents:
        raise RuntimeError("知识库为空，请先迁移可信旧索引或执行 python src_langchain/build_index_lc.py")
    return store


# ── 查询路由 / 混合检索 / 重排 ────────────────────────────────────────────────

def extract_companies(question: str, companies=COMPANIES) -> list[str]:
    """优先用股票代码标识公司，缺少代码时用已识别的公司名。"""
    found = []
    for code, aliases in companies:
        if any(alias in question for alias in aliases) or re.search(rf"(?<!\d){re.escape(code)}(?!\d)", question):
            found.append(code)
    return found


def extract_years(question: str, corpus_years=CORPUS_YEARS) -> list[str]:
    """识别单一年份，以及「2021年至2023年」这类区间。"""
    years = {int(y) for y in re.findall(r"(?<!\d)20\d{2}(?!\d)", question)}
    for match in re.finditer(r"(20\d{2})\s*年?\s*(?:至|到|—|–|-|~|～)\s*(20\d{2})", question):
        start, end = int(match.group(1)), int(match.group(2))
        years.update(range(min(start, end), max(start, end) + 1))
    return [str(year) for year in sorted(years) if year in corpus_years]


def retrieval_targets(question: str, corpus_years=CORPUS_YEARS, stock_code=None, year=None,
                      aliases=COMPANIES) -> list[tuple[Optional[str], Optional[str]]]:
    """拆分公司和年份检索目标，显式过滤条件优先。"""
    companies = [stock_code] if stock_code else extract_companies(question, aliases)
    years = [str(year)] if year else extract_years(question, corpus_years)
    if companies and years:
        return [(code, year) for code in companies for year in years]
    if companies:
        return [(code, None) for code in companies]
    if years:
        return [(None, year) for year in years]
    return [(None, None)]


def _metadata_filter(stock_code: Optional[str], year: Optional[str]):
    filt = {}
    if stock_code:
        filt["stock_code"] = stock_code
    if year:
        filt["year"] = year
    return filt or None


def _doc_key(doc) -> str:
    if getattr(doc, "id", None):
        return doc.id
    meta = doc.metadata or {}
    if meta.get("table_id"):
        return f"{meta['table_id']}|{meta.get('row_start')}|{meta.get('row_end')}"
    return f"{meta.get('source','')}|{meta.get('page','')}|{doc.page_content}"


def reciprocal_rank_fusion(*ranked_lists: list, k: int = RRF_K, scores=None) -> list:
    """按排名融合向量和关键词检索结果。"""
    computed = _rrf_score_map(*ranked_lists, k=k)
    if scores is not None:
        scores.update(computed)
    chosen = {}
    for ranked in ranked_lists:
        for doc in ranked:
            chosen.setdefault(_doc_key(doc), doc)
    return [chosen[key] for key in sorted(computed, key=lambda item: -computed[item])]



def _rrf_score_map(*ranked_lists: list, k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, 1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


def clean_page_text(text: str) -> str:
    """去掉页眉和「56 / 143」这类页码，避免模型把页码当成财务数字。"""
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"\d+\s*/\s*\d+", stripped):
            continue
        if len(stripped) <= 40 and re.search(r"年年度报告(全文)?$", stripped):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


class AnnualReportRetriever:
    """
    LangChain BaseRetriever：
      1. 从问题解析公司和年份，按目标分别检索
      2. 每个目标做 pgvector + jieba BM25，再用 RRF 融合
      3. bge-reranker-base 精排；多目标时按公司/年份配额保留，避免一边挤掉另一边
    """

    def __init__(self, vectorstore, use_rerank=True):
        from langchain_core.retrievers import BaseRetriever

        self.vectorstore = vectorstore
        self.use_rerank = use_rerank
        docs = vectorstore.documents
        aliases = {code: set(names) for code, names in COMPANIES}
        names_without_code = set()
        for doc in docs:
            code, name = doc.metadata.get("stock_code"), doc.metadata.get("company_name")
            if code and name:
                aliases.setdefault(code, set()).add(name)
            elif name:
                names_without_code.add(name)
        self.names_without_code = names_without_code
        # 同名报告只有一部分带代码时，直接按名称查全，避免重复检索。
        for names in aliases.values():
            names.difference_update(names_without_code)
        for name in sorted(names_without_code):
            aliases[name] = {name}
        self.companies = tuple(aliases.items())
        self.statement_rows = list(balance_sheet_rows(docs))
        self.years = {
            int(doc.metadata["year"]) for doc in docs
            if re.fullmatch(r"20\d{2}", str(doc.metadata.get("year", "")))
        }
        self._bm25 = None
        self._bm25_docs = docs
        self._reranker = None
        self._impl = self._build_retriever(BaseRetriever)

    def _build_retriever(self, base_cls):
        outer = self

        class _Retriever(base_cls):
            def _get_relevant_documents(self, query: str, *, run_manager=None):
                return outer.retrieve(query)

        return _Retriever()

    def invoke(self, query: str, config=None):
        return self._impl.invoke(query, config)

    def __or__(self, other):
        return self._impl | other

    def _ensure_bm25(self):
        if self._bm25 is not None:
            return
        import jieba
        from rank_bm25 import BM25Okapi

        docs = self._bm25_docs
        logger.info(f"构建 BM25 索引（{len(docs)} 个 chunk，首次提问会稍慢）...")
        tokenized = [list(jieba.cut(doc.page_content)) for doc in docs]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("BM25 索引完成")

    def _ensure_reranker(self):
        if self._reranker is not None:
            return
        from sentence_transformers import CrossEncoder

        model_name = str(RERANKER_PATH) if RERANKER_PATH.exists() else "BAAI/bge-reranker-base"
        logger.info(f"加载 Reranker: {model_name}")
        self._reranker = CrossEncoder(model_name, max_length=512)

    def _vector_search_scored(self, query: str, filt, k: int) -> list:
        pairs = self.vectorstore.similarity_search_with_score(
            BGE_QUERY_PREFIX + query, k=k, filter=filt,
        )
        return [(doc, float(score)) for doc, score in pairs]

    def _bm25_search_scored(self, query: str, filt, k: int) -> list:
        import jieba
        import numpy as np

        if not self._bm25_docs:
            return []
        self._ensure_bm25()
        scores = self._bm25.get_scores(list(jieba.cut(query)))
        order = np.argsort(scores)[::-1]
        picked = []
        for idx in order:
            if scores[idx] <= 0:
                break
            doc = self._bm25_docs[idx]
            meta = doc.metadata or {}
            if filt and any(meta.get(key) != value for key, value in filt.items()):
                continue
            picked.append((doc, float(scores[idx])))
            if len(picked) >= k:
                break
        return picked

    def _rerank_scored(self, query: str, docs: list) -> list:
        if not docs:
            return []
        if not self.use_rerank:
            return [(doc, 0.0) for doc in docs]
        self._ensure_reranker()
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self._reranker.predict(
            pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False,
        )
        return [
            (doc, float(score))
            for score, doc in sorted(zip(scores, docs), key=lambda item: -float(item[0]))
        ]

    def _rerank(self, query: str, docs: list) -> list:
        return [doc for doc, _score in self._rerank_scored(query, docs)]

    def _select(self, ranked: list, per_target: list, extra_keys: set) -> list:
        """沿用检索时的分组，未限定年份或公司时也只按提问指定的维度计数。"""
        if len(per_target) <= 1:
            return ranked[:TOP_K_SINGLE]

        group_of = {
            _doc_key(doc): index
            for index, group in enumerate(per_target)
            for doc in group
        }
        counts = [0] * len(per_target)
        selected = []
        seen = set()
        for doc in ranked:
            key = _doc_key(doc)
            group = group_of[key]
            if key in seen or counts[group] >= MAX_PER_TARGET:
                continue
            if counts[group] >= MIN_PER_TARGET and key not in extra_keys:
                continue
            seen.add(key)
            counts[group] += 1
            selected.append(doc)
        return selected

    def _matched_terms(self, query: str) -> list[str]:
        return [term for term in SPECIFIC_TERMS if term in query]

    def _lexical_hits(self, query: str, filt, k: int) -> list:
        """在该公司该年份里，找出正文包含指标原文的块，并按 BM25 排序。"""
        terms = self._matched_terms(query)
        if not terms or not self._bm25_docs:
            return []
        self._ensure_bm25()
        # 「销售毛利率」在正文里常常只写成「毛利率」，按从具体到宽泛逐个退让
        scoped = []
        for doc in self._bm25_docs:
            meta = doc.metadata or {}
            if filt and any(meta.get(key) != value for key, value in filt.items()):
                continue
            scoped.append(doc)
        matched = []
        primary = terms[0]
        for term in terms:
            matched = [doc for doc in scoped if term in doc.page_content]
            if matched:
                primary = term
                break
        if not matched:
            return []
        score_of = self._bm25_score_map(query + " " + primary)
        matched.sort(key=lambda doc: -score_of.get(id(doc), 0.0))
        return matched[:k]

    def _bm25_score_map(self, query: str) -> dict:
        import jieba

        self._ensure_bm25()
        scores = self._bm25.get_scores(list(jieba.cut(query)))
        return {id(doc): float(scores[i]) for i, doc in enumerate(self._bm25_docs)}

    def retrieve(self, query: str, filters=None, trace=None, stock_code=None, year=None) -> list:
        return self._retrieve_trace(query, filters, trace, stock_code, year)["final_docs"]

    def retrieve_debug(self, query: str, stock_code=None, year=None) -> dict:
        return self._retrieve_trace(query, stock_code=stock_code, year=year)

    def _retrieve_trace(self, query: str, filters=None, trace=None, stock_code=None, year=None) -> dict:
        filters = dict(filters or {})
        if stock_code:
            filters["stock_code"] = stock_code
        if year:
            filters["year"] = str(year)
        if filters.get("filename"):
            targets = [(None, None)]
        else:
            targets = retrieval_targets(query, self.years, filters.get("stock_code") or filters.get("company_name"),
                                        filters.get("year"), self.companies)
        terms = self._matched_terms(query)
        # 把指标词再拼一次，避免长问题把「基本每股收益」「毛利率」的权重冲掉
        base_query = query if not terms else f"{query} {terms[0]}"
        per_target = []
        vec_results = []
        bm25_results = []
        rrf_results = []
        extra_keys = set()
        table_ranks = {}
        for company, target_year in targets:
            target_code = None if company in self.names_without_code else company
            filt = _metadata_filter(target_code, target_year) or {}
            if company in self.names_without_code:
                filt["company_name"] = company
            if filters.get("filename"):
                filt["filename"] = filters["filename"]
            table_hits, rewritten = match_rows(self.statement_rows, query, filt)
            table_matches = {_doc_key(doc): labels for doc, labels in table_hits}
            table_ranks.update({key: i for i, key in enumerate(table_matches)})
            search_query = rewritten or base_query
            vector_scored = self._vector_search_scored(search_query, filt, TOP_K_EACH)
            bm25_scored = self._bm25_search_scored(search_query, filt, TOP_K_EACH)
            vector_hits = [doc for doc, _score in vector_scored]
            bm25_hits = [doc for doc, _score in bm25_scored]
            scores = {}
            fused = reciprocal_rank_fusion(vector_hits, bm25_hits, scores=scores)
            lexical = self._lexical_hits(query, filt, TOP_K_EACH)
            # 结构命中与指标命中独立于两路 top-k。先去重，再截断，保留每个主项的证据。
            merged = {_doc_key(doc): doc for doc, _ in table_hits}
            for doc in lexical + fused:
                merged.setdefault(_doc_key(doc), doc)
            selected_group = list(merged.values())[:TOP_K_EACH]
            if trace is not None:
                trace.append(dict(filters=filt, vectors=vector_scored, keywords=bm25_scored,
                                  search_query=search_query, table_matches=table_matches, lexical=lexical,
                                  fused=[(doc, scores.get(_doc_key(doc), 0.0)) for doc in selected_group]))
            per_target.append(selected_group)

            vec_rank_map = {_doc_key(doc): rank for rank, (doc, _score) in enumerate(vector_scored, 1)}
            bm25_rank_map = {_doc_key(doc): rank for rank, (doc, _score) in enumerate(bm25_scored, 1)}
            lexical_keys = {_doc_key(doc) for doc in lexical}
            # 每组前两条之外，补充表格子项、指标词或两路共同命中的候选。
            extra_keys.update(lexical_keys)
            extra_keys.update(table_matches)
            extra_keys.update(vec_rank_map.keys() & bm25_rank_map.keys())
            for rank, (doc, score) in enumerate(vector_scored, 1):
                vec_results.append({
                    "doc": doc, "rank": rank, "score": score,
                    "stock_code": target_code, "year": target_year,
                })
            for rank, (doc, score) in enumerate(bm25_scored, 1):
                bm25_results.append({
                    "doc": doc, "rank": rank, "score": score,
                    "stock_code": target_code, "year": target_year,
                })
            for rank, doc in enumerate(selected_group, 1):
                key = _doc_key(doc)
                rrf_results.append({
                    "doc": doc,
                    "rank": rank,
                    "score": scores.get(key, 0.0),
                    "vec_rank": vec_rank_map.get(key),
                    "bm25_rank": bm25_rank_map.get(key),
                    "lexical": key in lexical_keys,
                    "table_matches": table_matches.get(key, []),
                    "stock_code": target_code,
                    "year": target_year,
                })
        # 交错合并，未开启重排或分数相同时，让各组靠前的片段优先出现。
        interleaved = []
        for i in range(TOP_K_EACH):
            for group in per_target:
                if i < len(group):
                    interleaved.append(group[i])
        rerank_scored = self._rerank_scored(query, interleaved)
        rerank_score_map = {_doc_key(doc): score for doc, score in rerank_scored}
        ranked = self._prefer_current_period([doc for doc, _score in rerank_scored], query)
        if table_ranks:
            # 空白子行的语义得分常常很低，但仍是回答该项是否列金额的直接证据。
            ranked.sort(key=lambda doc: table_ranks.get(_doc_key(doc), TOP_K_EACH))
        final_docs = self._select(ranked, per_target, extra_keys)
        return {
            "targets": targets,
            "vec_results": vec_results,
            "bm25_results": bm25_results,
            "rrf_results": rrf_results,
            "rerank_results": [
                {"doc": doc, "rank": rank, "score": rerank_score_map.get(_doc_key(doc), 0.0)}
                for rank, doc in enumerate(ranked, 1)
            ],
            "final_docs": final_docs,
        }

    def _prefer_current_period(self, ranked: list, query: str) -> list:
        """
        年报表格会把本年和上年排在一起。CrossEncoder 经常把「调整前/上期」列排到前面，
        这里把不含这些对照列、且命中指标原文的片段提前。
        """
        terms = self._matched_terms(query)
        years = extract_years(query, self.years)
        if not terms or not ranked:
            return ranked

        def penalty(doc) -> int:
            text = doc.page_content
            score = 0
            if not any(term in text for term in terms):
                score += 5
            score += text.count("调整前") + text.count("上期") + text.count("上年同期")
            if years and any(year in text for year in years):
                score -= 2
            return score

        return sorted(ranked, key=penalty)


def format_source(doc) -> str:
    """把 Document metadata 格式化为可读来源字符串。"""
    meta = doc.metadata or {}
    company = meta.get("company_name", "") or meta.get("stock_code", "")
    year = meta.get("year", "")
    label = f"{company} {year}年报".strip()
    page = meta.get("page", "")
    if page != "":
        try:
            label += f" · 第{int(page) + 1}页"
        except (TypeError, ValueError):
            pass
    section = meta.get("section") or meta.get("title") or ""
    if section:
        label += f" · {section}"
    return label


def citations_from_docs(docs) -> list[dict]:
    return [
        {"index": i, "source": format_source(doc), "chunk_id": _doc_key(doc)}
        for i, doc in enumerate(docs, 1)
    ]


def format_docs(docs) -> str:
    """把 Document 列表格式化成带公司和年份的上下文。"""
    parts = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        company = meta.get("company_name", "")
        year = meta.get("year", "")
        page = meta.get("page", "")
        name = f"{company} {year}年报" if company and year else meta.get("filename", "")
        if meta.get("uploaded"):
            name = meta["filename"]
        label = f"[{i}] {name}".strip()
        if page != "":
            try:
                label += f" 第{int(page) + 1}页"
            except (TypeError, ValueError):
                pass
        parts.append(f"{label}\n{clean_page_text(doc.page_content)}")
    return "\n\n---\n\n".join(parts)


def generate_answer(llm, question: str, docs) -> str:
    """用检索到的文档生成答案，供 HTTP 调试接口复用。"""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "【参考资料】\n{context}\n\n【问题】\n{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": format_docs(docs), "question": question})


def build_retriever(vectorstore) -> AnnualReportRetriever:
    return AnnualReportRetriever(vectorstore)


def build_chain(vectorstore):
    """
    构建标准 RAG 链。

    数据流图：
                    question
                      │
           ┌──────────┴──────────┐
           │                     │
      retriever              RunnablePassthrough
    (返回 docs)            (原样透传 question)
           │                     │
      format_docs            question
           │                     │
           └──────────┬──────────┘
                      │
              {"context": ..., "question": ...}
                      │
                   prompt
                      │
                     llm
                      │
                StrOutputParser
                      │
                  answer (str)
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser

    llm = get_llm()
    retriever = build_retriever(vectorstore)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "【参考资料】\n{context}\n\n【问题】\n{question}\n\n请根据参考资料回答，标注来源文件。"),
    ])

    # LCEL 核心：用 | 串联各组件
    chain = (
        {
            "context":  retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def build_chain_with_sources(vectorstore):
    """
    返回答案 + 来源文档的版本。
    使用 RunnableParallel 同时执行检索和问题透传，然后分别处理。
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough, RunnableParallel
    from langchain_core.output_parsers import StrOutputParser

    llm = get_llm()
    retriever = build_retriever(vectorstore)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "【参考资料】\n{context}\n\n【问题】\n{question}"),
    ])

    # 并行：一路检索原始 docs，另一路用格式化 docs 生成答案
    rag_chain_from_docs = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
        | prompt | llm | StrOutputParser()
    )

    chain_with_sources = RunnableParallel(
        {
            "context":  retriever,
            "question": RunnablePassthrough(),
        }
    ).assign(answer=rag_chain_from_docs)

    return chain_with_sources


# ── 主流程 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="年报 RAG 问答（LangChain LCEL 版）")
    parser.add_argument("--query",        type=str, default=None)
    parser.add_argument("--with-sources", action="store_true", help="输出结果时附带来源文档片段")
    args = parser.parse_args()

    logger.info("加载 embedding 模型...")
    embeddings  = get_embeddings()
    logger.info("加载向量库...")
    vectorstore = get_vectorstore(embeddings)

    if args.with_sources:
        chain = build_chain_with_sources(vectorstore)
    else:
        chain, _ = build_chain(vectorstore)

    def run_query(question: str):
        print(f"\n{'='*60}")
        print(f"问题：{question}")
        print(f"{'='*60}")

        if args.with_sources:
            result  = chain.invoke(question)
            answer  = result["answer"]
            sources = result["context"]
            print(f"\n{answer}")
            print("\n── 来源文档片段 ──")
            for i, doc in enumerate(sources, 1):
                meta = doc.metadata
                print(f"[{i}] {meta.get('filename', '')} 第{meta.get('page', 0)+1}页")
                print(f"    {doc.page_content[:120]}...")
        else:
            answer = chain.invoke(question)
            print(f"\n{answer}")

    if args.query:
        run_query(args.query)
    else:
        print("年报 RAG 问答系统（LangChain LCEL 版）")
        print(f"模型：{LLM_MODEL}  |  向量库：PostgreSQL / pgvector")
        print("输入 'exit' 退出\n")
        while True:
            try:
                q = input("问题：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() == "exit":
                break
            run_query(q)


if __name__ == "__main__":
    main()
