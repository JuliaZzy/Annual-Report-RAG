"""从 table_parser 结果或原 DeepDOC 解析器构建 LangChain 索引。"""
import argparse
import logging
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR        = Path(__file__).parent.parent
RAW_DIR         = BASE_DIR / "data" / "raw_pdf"
TABLE_DIR = BASE_DIR / "data" / "parsed_tables_v6"
TABLE_INDEX = BASE_DIR / "vectorstore" / "faiss_lc_v6"
VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "faiss_lc"
MODELS_DIR      = BASE_DIR / "models"
BGE_MODEL_PATH  = MODELS_DIR / "bge-small-zh-v1.5"


# ── 1. 加载 PDF────────────────────────────────────────────────────

_YEAR_RE = re.compile(r"20\d{2}")
_CODE_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def report_identity(pdf_path: Path) -> tuple[str, str, str]:
    """
    从文件名得到 (股票代码, 年份, 公司名)。

    下载脚本的文件名是「代码_年份_公司_标题」，手工放入的文件常常只有公司名和年份。
    代码能对上 rag_chain_lc.COMPANIES 时优先用代码；没有代码时用公司名反查。
    """
    if __package__:
        from .rag_chain_lc import COMPANIES
    else:
        from rag_chain_lc import COMPANIES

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
        else:
            logger.warning(f"文件名里没有股票代码，也没对上已知公司：{pdf_path.name}")

    years = list(dict.fromkeys(_YEAR_RE.findall(stem)))
    titled = re.search(r"(20\d{2})\s*年", stem)
    if titled and titled.group(1) in years:
        year = titled.group(1)
    elif years:
        year = years[-1]
    else:
        year = ""
        logger.warning(f"文件名里没有年份：{pdf_path.name}")
    if len(years) > 1 and year:
        logger.info(f"{pdf_path.name} 含多个年份 {years}，采用 {year}")

    return stock_code, year, company_name


def annotate_report(docs, pdf_path: Path):
    """网页上传与批量建库使用相同的年报元数据。"""
    stock_code, year, company_name = report_identity(pdf_path)
    for doc in docs:
        doc.metadata.update(stock_code=stock_code, year=year, company_name=company_name, filename=pdf_path.name)
    return docs


def choose_parser(parser, parsed_dir):
    if parser == "auto":
        return "table" if (parsed_dir / "sources").exists() else "deepdoc"
    return parser


def load_documents(parser="auto", parsed_dir=TABLE_DIR):
    parser = choose_parser(parser, parsed_dir)
    if parser == "table":
        if __package__:
            from .table_parser.documents import load_extraction
        else:
            from table_parser.documents import load_extraction
    else:
        if __package__:
            from .pdf_parser import parse_pdf
        else:
            from pdf_parser import parse_pdf

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError("data/raw_pdf/ 目录下没有 PDF 文件，请先运行 src_langchain/download_reports.py")

    all_docs = []
    for pdf_path in pdf_files:
        logger.info(f"解析: {pdf_path.name}")
        docs = load_extraction(pdf_path, parsed_dir) if parser == "table" else parse_pdf(pdf_path)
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
    表格已经是「列名：值」的行，再按字符切会把列拆开，所以原样保留。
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


# ── 4. 构建并保存 FAISS 向量库 ────────────────────────────────────────────────

def build_vectorstore(chunks, embeddings, output_dir=VECTORSTORE_DIR):
    """
    LangChain 的 FAISS.from_documents() 一行完成：
      - 提取每个 chunk 的文本
      - 批量计算 embedding
      - 构建 FAISS 索引
      - 绑定 metadata
    """
    from langchain_community.vectorstores import FAISS

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"构建向量库（{len(chunks)} 个 chunk）...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 保存到项目目录
    vectorstore.save_local(str(output_dir))
    logger.info(f"向量库已保存 → {output_dir}")
    logger.info(f"  index.faiss: {(output_dir / 'index.faiss').stat().st_size // 1024} KB")
    return vectorstore


# ── 主流程 ────────────────────────────────────────────────────────────────────

def main():
    # 步骤 1: 加载
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parser", choices=("auto", "table", "deepdoc"), default="auto")
    cli.add_argument("--parsed-dir", type=Path, default=TABLE_DIR)
    cli.add_argument("--index-dir", type=Path)
    args = cli.parse_args()
    parser = choose_parser(args.parser, args.parsed_dir)
    output_dir = args.index_dir or (TABLE_INDEX if parser == "table" else VECTORSTORE_DIR)
    docs = load_documents(parser, args.parsed_dir)

    # 步骤 2: 分块
    chunks = split_documents(docs)

    # 步骤 3: Embedding
    embeddings = get_embeddings()

    # 步骤 4: 建库
    build_vectorstore(chunks, embeddings, output_dir)

    print("\nLangChain 向量库构建完成！")
    print(f"  路径: {output_dir}")
    print(f'  下一步: python src_langchain/rag_chain_lc.py --index-dir "{output_dir}"')


if __name__ == "__main__":
    main()
