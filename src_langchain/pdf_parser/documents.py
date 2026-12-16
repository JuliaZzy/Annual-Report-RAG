"""
把 DeepDOC 的解析结果收成 LangChain Document。

表格收成「列名：值」，单独成块。页眉页脚在版面步骤里丢掉。
page 从 0 开始，和原来的 PyMuPDFLoader、rag_chain_lc 一致。
"""

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# 一次渲染的页数。3 倍分辨率的页面图留在内存里，整本年报一次读完会到数 GB。
# 每批留下最后一页，下一批从这一页重跑，跨页表格才能并到下一页。
PAGE_BATCH = 12
TEXT_PACK = 800
TABLE_PACK = 500
ZOOM = 3

_PARSER_CLS = None


def _parser_cls():
    global _PARSER_CLS
    if _PARSER_CLS is None:
        from pdf_parser.deepdoc.parser.pdf_parser import RAGFlowPdfParser
        _PARSER_CLS = RAGFlowPdfParser
    return _PARSER_CLS


def _page_count(pdf_path: Path) -> int:
    import pdfplumber
    with pdfplumber.open(str(pdf_path)) as pdf:
        return len(pdf.pages)


def _batches(n_pages: int):
    if n_pages <= 0:
        return
    if n_pages <= PAGE_BATCH:
        yield 0, n_pages
        return
    start = 0
    while start < n_pages:
        end = min(start + PAGE_BATCH, n_pages)
        yield start, end
        if end >= n_pages:
            break
        start = end - 1


def _release(parser):
    import gc
    for attr in ("page_images", "page_chars", "page_layout", "boxes", "tb_cpns"):
        if hasattr(parser, attr):
            setattr(parser, attr, [])
    pdf = getattr(parser, "pdf", None)
    close = getattr(pdf, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass
    parser.pdf = None
    # pdfplumber 的文件句柄挂在页面图上，清掉引用后要立刻回收，否则 Windows 会锁住 PDF。
    gc.collect()


def _is_noise(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 2:
        return True
    if re.fullmatch(r"\d+\s*/\s*\d+", stripped):
        return True
    if len(stripped) <= 40 and re.search(r"年度报告(全文)?$", stripped):
        return True
    return False


def _group_pieces(pieces: list[str], size: int) -> list[str]:
    groups = []
    buf = []
    length = 0
    for piece in pieces:
        extra = len(piece) + (1 if buf else 0)
        if buf and length + extra > size:
            groups.append("\n".join(buf))
            buf = []
            length = 0
        buf.append(piece)
        length += len(piece) + (1 if len(buf) > 1 else 0)
    if buf:
        groups.append("\n".join(buf))
    return groups


def _new_doc(text: str, pdf_path: Path, page: int, block_type: str):
    from langchain_core.documents import Document
    return Document(
        page_content=text,
        metadata={
            "source": str(pdf_path.resolve()),
            "filename": pdf_path.name,
            "page": int(page),
            "block_type": block_type,
        },
    )


def _pack_text(blocks: list[dict], pdf_path: Path) -> list:
    docs = []
    section = ""
    section_page = 0
    buf = []
    buf_len = 0
    buf_page = None

    def flush():
        nonlocal buf, buf_len, buf_page
        body = "\n".join(buf).strip()
        buf = []
        buf_len = 0
        page = buf_page if buf_page is not None else section_page
        buf_page = None
        if not body:
            return
        text = f"{section}\n{body}".strip() if section else body
        docs.append(_new_doc(text, pdf_path, page, "text"))

    for block in blocks:
        if block["layout"] == "title":
            flush()
            section = block["text"]
            section_page = block["page"]
            continue
        if buf and (block["page"] != buf_page or buf_len + len(block["text"]) > TEXT_PACK):
            flush()
        if not buf:
            buf_page = block["page"]
        buf.append(block["text"])
        buf_len += len(block["text"])
    flush()
    return docs


_CAPTION_TAIL = re.compile(r"\s*——来自“[^”]*”\s*$")


def _is_amount(cell: str) -> bool:
    return bool(re.fullmatch(r"[0-9,，.\-%()（）—–\-]+", cell.strip()))


_TWO_AMOUNTS = re.compile(
    r"^([0-9,，.\-%()（）—–\-]+)\s+([0-9,，.\-%()（）—–\-]+)$"
)
_NAME_THEN_AMOUNT = re.compile(r"^(\D+?)([0-9][0-9,，.\-%()（）—–\-]*)$")
_LABEL_WORDS = ("项目", "科目", "分行业", "分产品", "分地区", "销售模式", "区域", "产品")
_COLUMN_NAMES = (
    "营业收入", "营业总收入", "营业成本", "销售费用", "管理费用", "研发费用",
    "财务费用", "毛利率", "净利润", "利润总额", "营业利润", "项目", "科目",
    "分行业", "分产品", "分地区", "销售模式", "本期数", "上年同期数", "变动比例",
)


def _split_caption(piece: str) -> tuple[str, str]:
    match = _CAPTION_TAIL.search(piece)
    if not match:
        return piece.strip(), ""
    return piece[:match.start()].strip(), match.group(0).strip()


def _split_cells(piece: str) -> list[str]:
    body, _caption = _split_caption(piece)
    if not body:
        return []
    return [cell.strip() for cell in re.split(r"\s*[;；]\s*", body)]


def _header_score(text: str) -> int:
    cleaned = re.sub(r"[（(][^）)]*[）)]", "", text or "").strip()
    if not cleaned:
        return 0
    for index, name in enumerate(_COLUMN_NAMES):
        if cleaned == name or cleaned.endswith(name):
            return 200 - index
        if name in cleaned and len(cleaned) > len(name) + 2:
            return 10
    return 0


def _best_header(candidates: list[str]) -> str:
    best = ""
    best_score = 0
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue
        score = _header_score(candidate)
        if score > best_score:
            best = candidate
            best_score = score
    if best_score >= 50:
        return best
    for candidate in reversed(candidates):
        if candidate.strip():
            return candidate.strip()
    return ""


def _parse_cell(cell: str) -> tuple[str, str]:
    """把一格拉成 (列名, 值)。没有冒号时列名为空。"""
    if "：" not in cell:
        return "", cell.strip()
    parts = [part.strip() for part in cell.split("：")]
    parts = [part for part in parts if part]
    if len(parts) < 2:
        return "", cell.strip()
    if _is_amount(parts[-1]) or _TWO_AMOUNTS.fullmatch(parts[-1]):
        return _best_header(parts[:-1]), parts[-1]
    header, value = parts[0], "：".join(parts[1:]).strip()
    name_amount = _NAME_THEN_AMOUNT.fullmatch(value.strip())
    if (
        name_amount
        and _is_amount(name_amount.group(2))
        and _header_score(header) < 50
        and not re.search(r"\d", header)
    ):
        name = name_amount.group(1).strip()
        if 1 <= len(name) <= 20 and _header_score(name) >= 50:
            return name, name_amount.group(2)
    if re.search(r"\s", header) and not _is_amount(value):
        first = header.split()[0]
        if first in _LABEL_WORDS:
            return first, value
    return header, value


def _format_pairs(pairs: list[tuple[str, str]]) -> str:
    cells = []
    for header, value in pairs:
        header = header.strip()
        value = value.strip()
        if header and value:
            cells.append(f"{header}：{value}")
        elif value:
            cells.append(value)
        elif header:
            cells.append(header)
    return "; ".join(cells)


def _repair_piece(piece: str) -> str:
    """整理 DeepDOC 已经写成「列名：值」的一行。

    表头被上一行科目粘住时，冒号右边的中文才是这一行的科目。
    同一格里两个金额、下一格又不是数字时，把第二个金额挪到下一列。
    """
    body, caption = _split_caption(piece)
    cells = [cell.strip() for cell in re.split(r"\s*[;；]\s*", body) if cell.strip()]
    if not cells:
        return piece
    pairs = [_parse_cell(cell) for cell in cells]
    for index, (header, value) in enumerate(pairs):
        match = _TWO_AMOUNTS.fullmatch(value.strip())
        if not match or index + 1 >= len(pairs):
            continue
        _next_header, next_value = pairs[index + 1]
        if _is_amount(next_value):
            continue
        rescued = _best_header(cells[index + 1].split("："))
        if _header_score(rescued) < 50:
            rescued = _next_header
        pairs[index] = (header, match.group(1))
        pairs[index + 1] = (rescued, match.group(2))
    line = _format_pairs(pairs)
    if caption:
        line = f"{line} {caption}"
    return line


def _row_already_bound(cells: list[str]) -> bool:
    if not cells:
        return False
    bound = sum(1 for cell in cells if "：" in cell or ":" in cell)
    return bound >= max(1, len(cells) // 2)


def _bind_run(rows: list[list[str]], originals: list[str]) -> list[str]:
    width = len(rows[0])
    if width < 2:
        return originals

    def header_like(row: list[str]) -> bool:
        values = sum(1 for cell in row if _is_amount(cell))
        return values <= width / 2

    # 数据行后面又出现表头时，另起一段。否则「分产品」会被绑到上一张表的「分行业」上。
    sections = []
    header_index = []
    body_index = []
    for index, row in enumerate(rows):
        if header_like(row):
            if body_index:
                sections.append((header_index, body_index))
                header_index = [index]
                body_index = []
            else:
                header_index.append(index)
        else:
            body_index.append(index)
    sections.append((header_index, body_index))

    bound = []
    for header_index, body_index in sections:
        if not header_index or not body_index:
            for index in header_index + body_index:
                bound.append(originals[index])
            continue
        headers = []
        for col in range(width):
            parts = []
            for index in header_index:
                row = rows[index]
                cell = row[col].strip() if col < len(row) else ""
                if cell and cell not in parts:
                    parts.append(cell)
            headers.append("".join(parts))
        for index in body_index:
            _body, caption = _split_caption(originals[index])
            pairs = []
            for header, value in zip(headers, rows[index]):
                value = value.strip()
                if not value:
                    continue
                pairs.append(f"{header}：{value}" if header else value)
            if not pairs:
                continue
            line = "; ".join(pairs)
            if caption:
                line = f"{line} {caption}"
            bound.append(line)
    return bound or originals


def _headers_from_rows(rows: list[list[str]], indexes: list[int]) -> list[str]:
    width = len(rows[0])
    headers = []
    for col in range(width):
        parts = []
        for index in indexes:
            cell = rows[index][col].strip() if col < len(rows[index]) else ""
            if cell and cell not in parts:
                parts.append(cell)
        headers.append("".join(parts))
    return headers


def _bind_with_headers(row: list[str], original: str, headers: list[str]) -> str:
    _body, caption = _split_caption(original)
    line = _format_pairs(list(zip(headers, row)))
    if caption:
        line = f"{line} {caption}"
    return line


def _bind_mixed(rows: list[list[str]], originals: list[str]) -> list[str]:
    """同一段里有的行已经带列名、有的还是裸格子。

    段内还有表头时，用表头补裸的数据行，不改已经绑好的行，也不把表头行再贴一遍。
    没有表头时，才借用同一段里已经绑好的列名。
    """
    header_index = [
        index for index, row in enumerate(rows)
        if not _row_already_bound(row)
        and sum(_is_amount(cell) for cell in row) <= len(row) / 2
    ]
    headers = _headers_from_rows(rows, header_index) if header_index else []
    if sum(_header_score(header) >= 50 for header in headers) < 2:
        headers = []
        for piece in originals:
            cells = _split_cells(piece)
            if not _row_already_bound(cells):
                continue
            donor = [_parse_cell(cell)[0] for cell in cells]
            if sum(_header_score(header) >= 50 for header in donor) >= 2:
                headers = donor
                break
    bound = []
    for row, original in zip(rows, originals):
        if (
            not headers
            or len(headers) != len(row)
            or _row_already_bound(row)
            or not any(_is_amount(cell) for cell in row)
            or _is_amount(row[0])
        ):
            bound.append(original)
            continue
        bound.append(_bind_with_headers(row, original, headers))
    return bound


def _bind_loose_headers(pieces: list[str]) -> list[str]:
    """先整理已经贴错的列名。没贴上的，同一张表里列数相同的一段再补一次。

    一段里只要有一行已经带冒号，不再整段放弃，只补还没绑上的行。
    """
    if not pieces:
        return pieces
    pieces = [_repair_piece(piece) for piece in pieces]
    rows = [_split_cells(piece) for piece in pieces]
    bound = []
    start = 0
    while start < len(rows):
        width = len(rows[start])
        end = start + 1
        while end < len(rows) and len(rows[end]) == width:
            end += 1
        run_rows = rows[start:end]
        run_pieces = pieces[start:end]
        bound_flags = [_row_already_bound(row) for row in run_rows]
        if any(bound_flags) and not all(bound_flags):
            bound.extend(_bind_mixed(run_rows, run_pieces))
        elif any(bound_flags):
            bound.extend(run_pieces)
        else:
            bound.extend(_bind_run(run_rows, run_pieces))
        start = end
    return bound


def _header_rows(piece: str) -> list[str]:
    cells = _split_cells(piece)
    if len(cells) < 2:
        return []
    if sum(len(cell) > 40 for cell in cells) > len(cells) // 2:
        return []
    if all(not _is_amount(cell) for cell in cells):
        headers = cells
    elif _row_already_bound(cells):
        headers = [_parse_cell(cell)[0] for cell in cells]
    else:
        return []
    if sum(_header_score(header) >= 50 for header in headers) < 2:
        return []
    return headers


def _apply_remembered_headers(pieces: list[str], page: int, cache: dict) -> list[str]:
    """同一页前面的表留下的表头，补到这一张还没绑上、列数又相同的数据行。"""
    page_cache = cache.get(page, {})
    if not page_cache:
        return pieces
    applied = []
    for piece in pieces:
        cells = _split_cells(piece)
        stored = page_cache.get(len(cells))
        if (
            not cells
            or stored is None
            or _row_already_bound(cells)
            or not any(_is_amount(cell) for cell in cells)
            or _is_amount(cells[0])
        ):
            applied.append(piece)
            continue
        _quality, headers = stored
        _body, caption = _split_caption(piece)
        line = _format_pairs(list(zip(headers, cells)))
        if caption:
            line = f"{line} {caption}"
        applied.append(line)
    return applied


def _remember_headers(pieces: list[str], page: int, cache: dict) -> None:
    bucket = cache.setdefault(page, {})
    for piece in pieces:
        headers = _header_rows(piece)
        if not headers:
            continue
        quality = sum(_header_score(header) >= 50 for header in headers)
        previous = bucket.get(len(headers))
        if previous is None or quality > previous[0]:
            bucket[len(headers)] = (quality, headers)


def _table_docs(rows, poss, pdf_path: Path, page_from: int, header_cache: dict) -> list:
    if isinstance(rows, str):
        pieces = [rows.replace("\t", " ").strip()]
    else:
        pieces = []
        for row in rows or []:
            if not isinstance(row, str):
                continue
            text = row.replace("\t", " ").strip()
            if text:
                pieces.append(text)
    pieces = _bind_loose_headers([piece for piece in pieces if piece])
    if not pieces:
        return []

    pages = []
    for item in poss or []:
        try:
            pages.append(int(item[0]))
        except (TypeError, ValueError, IndexError):
            continue
    page = min(pages) if pages else page_from
    pieces = _apply_remembered_headers(pieces, page, header_cache)
    _remember_headers(pieces, page, header_cache)
    return [
        _new_doc(group, pdf_path, page, "table")
        for group in _group_pieces(pieces, TABLE_PACK)
    ]


def _keep_page(page: int, page_from: int, page_to: int, n_pages: int) -> bool:
    if page < page_from:
        return False
    if page_to >= n_pages:
        return True
    # 本批最后一页留给下一批，和后面的页拼跨页表。
    return page < page_to - 1


def _parse_range(parser, pdf_path: Path, page_from: int, page_to: int, n_pages: int) -> list:
    logger.info(f"  DeepDOC {pdf_path.name} 第 {page_from + 1}-{page_to} 页 / 共 {n_pages} 页")
    parser.__images__(str(pdf_path), ZOOM, page_from, page_to, None)
    if not getattr(parser, "page_images", None):
        raise RuntimeError(f"DeepDOC 没有读到页面：{pdf_path.name} 第 {page_from + 1}-{page_to} 页")
    parser._layouts_rec(ZOOM)
    parser._table_transformer_job(ZOOM)
    parser._text_merge()
    tables = parser._extract_table_figure(False, ZOOM, False, True)
    parser._concat_downward()

    docs = []
    text_blocks = []
    header_cache = {}
    for box in parser.boxes:
        text = (box.get("text") or "").strip()
        if not text or _is_noise(text):
            continue
        page = int(box.get("page_number", 1)) - 1 + page_from
        if not _keep_page(page, page_from, page_to, n_pages):
            continue
        layout = box.get("layout_type") or "text"
        if layout == "title":
            kind = "title"
        else:
            kind = "text"
        text_blocks.append({"page": page, "layout": kind, "text": text})
    docs.extend(_pack_text(text_blocks, pdf_path))

    title_by_page = {}
    for block in text_blocks:
        if block["layout"] == "title":
            title_by_page[block["page"]] = block["text"]

    for (image, rows), poss in tables or []:
        del image
        table_docs = _table_docs(rows, poss, pdf_path, page_from, header_cache)
        if not table_docs:
            continue
        page = table_docs[0].metadata["page"]
        if not _keep_page(page, page_from, page_to, n_pages):
            continue
        heading = title_by_page.get(page, "")
        if heading:
            for doc in table_docs:
                if not doc.page_content.startswith(heading):
                    doc.page_content = f"{heading}\n{doc.page_content}"
        docs.extend(table_docs)
    return docs


def parse_pdf(pdf_path: Path) -> list:
    """把一份年报解析成 Document。表格块的 block_type 是 table。"""
    pdf_path = Path(pdf_path)
    n_pages = _page_count(pdf_path)
    if n_pages <= 0:
        raise RuntimeError(f"PDF 没有页面：{pdf_path}")

    parser = _parser_cls()()
    docs = []
    seen = set()
    try:
        for page_from, page_to in _batches(n_pages):
            batch = _parse_range(parser, pdf_path, page_from, page_to, n_pages)
            for doc in batch:
                key = (doc.metadata["page"], doc.metadata["block_type"], doc.page_content)
                if key in seen:
                    continue
                seen.add(key)
                docs.append(doc)
            _release(parser)
    except Exception:
        _release(parser)
        raise

    docs.sort(key=lambda doc: (doc.metadata["page"], 0 if doc.metadata["block_type"] == "text" else 1))
    n_table = sum(1 for doc in docs if doc.metadata["block_type"] == "table")
    logger.info(f"  {pdf_path.name}：{n_pages} 页 → 文本 {len(docs) - n_table} 块，表格 {n_table} 块")
    if not docs:
        raise RuntimeError(f"DeepDOC 没有抽出任何文本：{pdf_path.name}")
    return docs
