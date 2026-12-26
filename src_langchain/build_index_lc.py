"""从 table_parser 的已校验解析结果构建 LangChain 索引。"""
import argparse
import logging
import re
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR        = Path(__file__).parent.parent
RAW_DIR         = BASE_DIR / "data" / "raw_pdf"
TABLE_DIR = BASE_DIR / "data" / "parsed_tables_v6"
MODELS_DIR      = BASE_DIR / "models"
BGE_MODEL_PATH  = MODELS_DIR / "bge-small-zh-v1.5"

if not __package__:
    sys.path.insert(0, str(BASE_DIR.resolve()))


# ── 1. 加载 PDF────────────────────────────────────────────────────

_YEAR_RE = re.compile(r"(?<!\d)20\d{2}(?!\d)")
_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def report_identity(pdf_path: Path, *, filename_fallback=True) -> tuple[str, str, str]:
    """
    从文件名得到 (股票代码, 年份, 公司名)。

    下载脚本的文件名是「代码_年份_公司_标题」，手工放入的文件常常只有公司名和年份。
    已知公司优先用代码与别名。建库时推迟文件名兜底，让原文证券信息先参与判断。
    """
    from src_langchain.rag_chain_lc import COMPANIES

    stem = pdf_path.stem
    by_code = {code: names for code, names in COMPANIES}
    aliases = sorted(
        ((alias, code, names[0]) for code, names in COMPANIES for alias in names if alias),
        key=lambda item: len(item[0]),
        reverse=True,
    )

    stock_code = next((code for code in _CODE_RE.findall(stem) if code in by_code), "")
    company_name = by_code[stock_code][0] if stock_code else ""
    if not stock_code:
        for alias, code, canonical in aliases:
            if alias in stem:
                stock_code = code
                company_name = canonical
                break
    if not stock_code:
        loose = _CODE_RE.findall(stem)
        if loose:
            stock_code = loose[0]
            logger.warning(f"{pdf_path.name} 的 6 位数字 {stock_code} 不在已知公司列表里")
    if not company_name and filename_fallback:
        company_name = _company_from_filename(pdf_path.name)

    years = list(dict.fromkeys(_YEAR_RE.findall(stem)))
    titled = re.search(r"(20\d{2})\s*年", stem)
    if titled and titled.group(1) in years:
        year = titled.group(1)
    elif years:
        year = years[-1]
    else:
        year = ""
    if len(years) > 1 and year:
        logger.info(f"{pdf_path.name} 含多个年份 {years}，采用 {year}")

    return stock_code, year, company_name


def _company_from_filename(filename: str) -> str:
    """仅接受“中文简称 + 可选年份 + 报告类型”，不把任意文件名当公司名。"""
    match = re.fullmatch(
        r"([\u4e00-\u9fff]{3,6}?)(?:[-_ ]?20\d{2}年?)?[-_ ]?"
        r"(?:年报|年度报告|半年报|半年度报告|[一三]季报|第?[一三]季度(?:报告|财报))(?:全文)?",
        Path(filename).stem,
    )
    generic = r"公司|企业|报表|年度|季度|报告|财务|合并|示例|测试|样本|最新|汇总|其他|某|.{2,}[与和].{2,}"
    if not match or re.search(generic, match[1]):
        return ""
    return match[1]


def complete_report_metadata(docs):
    """补齐同一份报告的缺失项，证券信息优先于独立简称，最后才尝试文件名。"""
    fields = ("company_name", "stock_code", "year")
    if all(all(doc.metadata.get(key) for key in fields) for doc in docs):
        return
    short_name = r"简称(?:（如有）)?[：:；;]([\w*＊-]{2,16})"
    name = rf"(?:股票|证券){short_name}"
    code = r"(?:股票|证券)代码[：:；;]([0-9]{6})"
    identities, names, years = set(), set(), set()
    for doc in docs:
        text = re.sub(r"[^\S\n]", "", doc.page_content)
        identities.update(re.findall(rf"^{name}[；;\n]?{code}$", text, re.M))
        identities.update((n, c) for c, n in re.findall(rf"^{code}[；;\n]?{name}$", text, re.M))
        names.update(re.findall(rf"^(?:股票|证券|公司的?(?:中文)?){short_name}$", text, re.M))
        years.update(re.findall(
            r"^(?:.{2,50}公司)?(20\d{2})年(?:年度|半年度|第[一三]季度)报告(?:全文)?$", text, re.M,
        ))
        years.update(re.findall(
            r"^本?报告期(?:[、，,]本?报告期)?[；;：:].*?(20\d{2})年0?1月0?1日[-至—~～]\1年12月31日$",
            text, re.M,
        ))

    company = stock = ""
    if len(identities) == 1:
        company, stock = identities.pop()
    elif not identities and len(names) == 1:
        company = names.pop()
    elif not identities and not names:
        filenames = {d.metadata.get("filename") for d in docs if d.metadata.get("filename")}
        if len(filenames) == 1:
            company = _company_from_filename(filenames.pop())

    inferred = {}
    placeholders = {"不适用", "暂无", "未披露", "公司", "本公司", "股票代码", "证券代码"}
    if re.search(r"[A-Za-z\u4e00-\u9fff]", company) and company not in placeholders and all(
        doc.metadata.get("company_name") in (None, "", company)
        and (not stock or doc.metadata.get("stock_code") in (None, "", stock))
        for doc in docs
    ):
        inferred["company_name"] = company
        if stock:
            inferred["stock_code"] = stock
    if len(years) == 1:
        year = years.pop()
        if all(doc.metadata.get("year") in (None, "", year) for doc in docs):
            inferred["year"] = year
    for doc in docs:
        for key, value in inferred.items():
            if not doc.metadata.get(key):
                doc.metadata[key] = value


def annotate_report(docs, pdf_path: Path):
    """网页上传与批量建库使用相同的年报元数据。"""
    stock_code, year, company_name = report_identity(pdf_path, filename_fallback=False)
    for doc in docs:
        doc.metadata.update(stock_code=stock_code, year=year, company_name=company_name, filename=pdf_path.name)
    complete_report_metadata(docs)
    return docs


def load_documents(parsed_dir=TABLE_DIR):
    from src_langchain.table_parser.documents import load_extraction

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError("data/raw_pdf/ 目录下没有 PDF 文件，请先运行 src_langchain/download_reports.py")

    all_docs = []
    for pdf_path in pdf_files:
        logger.info(f"加载解析结果: {pdf_path.name}")
        docs = load_extraction(pdf_path, parsed_dir)
        if not docs:
            raise ValueError(f"{pdf_path.name} 没有可索引的有效内容")
        all_docs.extend(annotate_report(docs, pdf_path))

    n_table = sum(1 for doc in all_docs if doc.metadata.get("block_type") == "table")
    logger.info(f"共解析 {len(all_docs)} 块（表格 {n_table}），来自 {len(pdf_files)} 个文件")
    return all_docs


# ── 2. 文本分块（表格保持整块）────────────────────────────────────────────────

def split_documents(docs):
    """
    正文用 RecursiveCharacterTextSplitter，按句号和换行切到约 500 字。
    每个表格 Document 对应一个单页 table_id，直接保留全部行。
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["。\n", "！\n", "？\n", "\n\n", "。", "！", "？", "；", "\n", " ", ""],
        length_function=len,
    )

    text_docs = [doc for doc in docs if doc.metadata.get("block_type") != "table"]
    table_docs = [doc for doc in docs if doc.metadata.get("block_type") == "table"]
    chunks = splitter.split_documents(text_docs)
    chunks.extend(table_docs)
    if not chunks:
        raise RuntimeError("分块结果为空")
    logger.info(
        f"分块完成：正文 {len(text_docs)} → {len(chunks) - len(table_docs)}，"
        f"表格 {len(table_docs)} 块保持原样，合计 {len(chunks)}"
    )
    logger.info(f"平均 chunk 长度：{sum(len(c.page_content) for c in chunks) // len(chunks)} 字符")
    return chunks


# ── 3. Embedding 模型（本地 BGE）──────────────────────────────────────────────

def get_embeddings():
    """
    HuggingFaceEmbeddings 封装 sentence-transformers，
    指定 cache_folder 将模型限定在项目目录内。

    BGE 模型说明：
      encode_kwargs={"normalize_embeddings": True}  保证向量 L2 归一化
      model_kwargs={"device": "cpu"}  明确指定 CPU（有 CUDA 时改为 "cuda"）

    如果模型未下载，会自动从 HuggingFace 下载（可能很慢）。
    建议先运行: python src_langchain/download_model.py
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    model_path = str(BGE_MODEL_PATH) if BGE_MODEL_PATH.exists() else "BAAI/bge-small-zh-v1.5"
    if not BGE_MODEL_PATH.exists():
        logger.warning(
            f"本地模型不存在: {BGE_MODEL_PATH}\n"
            "  将从 HuggingFace 下载（建议先运行 python src_langchain/download_model.py）"
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=model_path,
        cache_folder=str(MODELS_DIR),       # 备用缓存也在项目目录
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info(f"Embedding 模型加载完成: {model_path}")
    return embeddings


# ── 4. 构建并发布到 pgvector ──────────────────────────────────────────────

def build_vectorstore(chunks, embeddings):
    from src_langchain.db import ensure_schema
    from src_langchain.vector_store import PostgresVectorStore, replace_builtin

    ensure_schema()
    logger.info("构建向量库（%d 个分块）...", len(chunks))
    vectors = embeddings.embed_documents([doc.page_content for doc in chunks])
    replace_builtin(chunks, vectors)
    return PostgresVectorStore(embeddings)


# ── 主流程 ────────────────────────────────────────────────────────────────────

def main():
    # 步骤 1: 加载
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parsed-dir", type=Path, default=TABLE_DIR)
    args = cli.parse_args()
    docs = load_documents(args.parsed_dir)

    # 步骤 2: 分块
    chunks = split_documents(docs)

    # 步骤 3: Embedding
    embeddings = get_embeddings()

    # 步骤 4: 建库
    store = build_vectorstore(chunks, embeddings)
    print(f"PostgreSQL 向量库构建完成，共 {len(store.documents)} 个可检索分块（含网页上传）。")
    print("下一步: python src_langchain/rag_chain_lc.py")


if __name__ == "__main__":
    main()
