"""
把通用表格解析结果，和原件 PDF 页面做成左右对照 HTML。

输出目录：data/compare/
  index.html
  manifest.js
  parsed/<code>_<year>.js
  pages/<code>_<year>/p0001.jpg
"""

from __future__ import annotations

import html
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw_pdf"
PARSED_DIR = BASE_DIR / "data" / "parsed_tables_v6" / "sources"
if not PARSED_DIR.exists():
    PARSED_DIR = BASE_DIR / "data" / "parsed_tables" / "sources"
OUT_DIR = BASE_DIR / "data" / "compare"
ZOOM = 1.35
JPEG_QUALITY = 62

sys.path.insert(0, str(BASE_DIR / "src_langchain"))
from table_parser.grid import grid_errors  # noqa: E402

HEADER_RE = re.compile(r"^## 第 (\d+) 页 · (\w+)\s*$")
FILE_RE = re.compile(r"^(\d{6})_(\d{4})_")

# 评测里已经暴露出来的页。说明写的是对照时该看什么，不是最终结论。
CASES = [
    {
        "id": "q1-q15-moutai-rev",
        "title": "茅台 2023 营业收入：主要会计数据 vs 酒类小计",
        "why": "第 1、15 题。主要会计数据在第 5 页，酒类/分产品小计在第 9、17 页。对照原件看两套数字是否都被抽出来，以及第 15 题为何会拿到 147,218,996,281.04。",
        "pages": [
            {"doc": "600519_2023", "page": 5},
            {"doc": "600519_2023", "page": 9},
            {"doc": "600519_2023", "page": 17},
        ],
    },
    {
        "id": "moutai-2023-p9-table",
        "title": "茅台 2023 第 9 页主营业务表",
        "why": "分行业、分产品叠在同一页。看列名有没有绑到数字上，营业成本和营业收入有没有进同一格，表题「来自」是否指错小节。",
        "pages": [{"doc": "600519_2023", "page": 9}],
    },
    {
        "id": "moutai-2022-margin",
        "title": "茅台 2022 第 8 页毛利率表",
        "why": "第 11 题。上一轮这里表头被拆成「入比上 / 年增减」。对照原件看现在还能不能读出 92.00%。",
        "pages": [{"doc": "600519_2022", "page": 8}],
    },
    {
        "id": "wuliangye-2022-margin",
        "title": "五粮液 2022 毛利率：第 10 页和第 13 页",
        "why": "第 11 题。第 10 页解析块标题写成「5、线上直销销售」，81.88% 那一行没有科目名。第 13 页才有分行业整体毛利率。对照原件看第 10 页到底是哪张表。",
        "pages": [
            {"doc": "000858_2022", "page": 10},
            {"doc": "000858_2022", "page": 13},
        ],
    },
    {
        "id": "catl-2021-rd",
        "title": "宁德时代 2021 研发费用：合并 vs 母公司",
        "why": "第 7 题。合并口径 769,142.76 万元在经营数据和第 113 页利润表；母公司 520,295.24 万元在第 116 页。对照原件看两张表的标题有没有写进解析块。",
        "pages": [
            {"doc": "300750_2021", "page": 21},
            {"doc": "300750_2021", "page": 113},
            {"doc": "300750_2021", "page": 116},
        ],
    },
    {
        "id": "catl-2023-is",
        "title": "宁德时代 2023 合并利润表 / 母公司利润表",
        "why": "第 12、16 题。第 119 页是合并利润表（营业收入 40,091,704.49、研发费用 1,835,610.84）。第 122 页是母公司。看列名是否粘连，以及合并营业收入有没有单独成块。",
        "pages": [
            {"doc": "300750_2023", "page": 7},
            {"doc": "300750_2023", "page": 119},
            {"doc": "300750_2023", "page": 122},
        ],
    },
    {
        "id": "hik-2023-is",
        "title": "海康威视 2023 研发费用和合并利润表被切开",
        "why": "第 12 题。研发费用在第 96、164 页；合并营业收入 89,339,856,855.68 也在第 164 页，但和研发费用不在同一解析块。对照原件看这一页表格实际是连着的。",
        "pages": [
            {"doc": "002415_2023", "page": 96},
            {"doc": "002415_2023", "page": 164},
        ],
    },
    {
        "id": "pingan-2021-unit",
        "title": "平安 2021 保险业务收入的单位",
        "why": "第 9 题。第 179 页正文写了「人民币百万元」，表格块里只有 760,843。对照原件看单位是不是印在表头上、解析时有没有跟进表格块。",
        "pages": [{"doc": "601318_2021", "page": 179}],
    },
    {
        "id": "pingan-2022-summary",
        "title": "平安 2022 第 8 页财务摘要数字粘连",
        "why": "第 2 题能答对，但解析把多个指标写进同一格：1,110,568485,90583,774。对照原件看原表是几列。",
        "pages": [{"doc": "601318_2022", "page": 8}],
    },
    {
        "id": "wuliangye-2023-eps",
        "title": "五粮液 2023 基本每股收益",
        "why": "第 5 题。第 7 页主要会计数据、第 57 页利润表。看 7.783 有没有和别的数字粘在一列。",
        "pages": [
            {"doc": "000858_2023", "page": 7},
            {"doc": "000858_2023", "page": 57},
        ],
    },
    {
        "id": "moutai-2023-audit",
        "title": "茅台 2023 审计报告阅读顺序",
        "why": "第 1 题检索到的审计程序段落，句子是交错的。对照原件看是双栏还是解析把行序打乱了。",
        "pages": [{"doc": "600519_2023", "page": 56}],
    },
]


def report_id(pdf_path: Path) -> str:
    m = FILE_RE.match(pdf_path.stem)
    if not m:
        raise ValueError(pdf_path.name)
    return f"{m.group(1)}_{m.group(2)}"


def load_extraction(pdf_name: str) -> dict | None:
    path = PARSED_DIR / pdf_name / "extraction.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def page_sizes(pdf_path: Path) -> dict[int, tuple[float, float]]:
    doc = pymupdf.open(pdf_path)
    try:
        return {i + 1: (page.rect.width, page.rect.height) for i, page in enumerate(doc)}
    finally:
        doc.close()


def overlaps_table(bbox, page_size, boxes) -> bool:
    if not bbox or len(bbox) < 4 or not page_size:
        return False
    width, height = page_size
    if width <= 0 or height <= 0:
        return False
    block = [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height]
    area = max(0.0, block[2] - block[0]) * max(0.0, block[3] - block[1])
    if area <= 0:
        return False
    for box in boxes:
        inter_w = max(0.0, min(block[2], box[2]) - max(block[0], box[0]))
        inter_h = max(0.0, min(block[3], box[3]) - max(block[1], box[1]))
        if inter_w * inter_h / area > 0.5:
            return True
    return False


def table_grid_html(table: dict) -> str:
    structure = table.get("structure") or {}
    cells = structure.get("cells") or []
    if not cells:
        issues = table.get("checks") or grid_errors(structure, complete=True) or ["empty_table"]
        return "<p class=\"empty\">这张表没有格子：" + html.escape(", ".join(str(x) for x in issues)) + "</p>"
    by_row: dict[int, list] = {}
    for cell in cells:
        by_row.setdefault(int(cell.get("row") or 0), []).append(cell)
    rows = ['<table class="grid">']
    row_count = int(structure.get("row_count") or (max(by_row) + 1 if by_row else 0))
    for row_index in range(row_count):
        rows.append("<tr>")
        for cell in sorted(by_row.get(row_index, []), key=lambda item: int(item.get("col") or 0)):
            attrs = []
            rowspan = int(cell.get("rowspan") or 1)
            colspan = int(cell.get("colspan") or 1)
            if rowspan > 1:
                attrs.append(f' rowspan="{rowspan}"')
            if colspan > 1:
                attrs.append(f' colspan="{colspan}"')
            text = cell.get("text") or ""
            if text == "":
                attrs.append(' class="empty"')
                shown = "&nbsp;"
            else:
                shown = html.escape(text).replace("\n", "<br>")
            rows.append(f"<td{''.join(attrs)}>{shown}</td>")
        rows.append("</tr>")
    rows.append("</table>")
    return "".join(rows)


def table_search_text(table: dict) -> str:
    parts = [str(table.get("title") or ""), str(table.get("note") or "")]
    for cell in (table.get("structure") or {}).get("cells") or []:
        parts.append(str(cell.get("text") or ""))
    return "\n".join(part for part in parts if part)


def extraction_to_pages(item: dict | None, sizes: dict[int, tuple[float, float]]) -> dict[int, list[dict]]:
    pages: dict[int, list[dict]] = defaultdict(list)
    if not item:
        return pages

    table_boxes: dict[int, list] = defaultdict(list)
    for page_info in item.get("pages") or []:
        page = int(page_info.get("page") or 0)
        for region in page_info.get("regions") or []:
            if region.get("kind") in ("table", "key_value") and region.get("box"):
                table_boxes[page].append(region["box"])

    tables = sorted(item.get("tables") or [], key=lambda t: (int(t.get("page") or 0), str(t.get("table_id") or "")))
    for table in tables:
        page = int(table.get("page") or 0)
        structure = table.get("structure") or {}
        pages[page].append(
            {
                "type": "table",
                "title": table.get("title") or "",
                "note": table.get("note") or "",
                "status": table.get("status") or "",
                "source": table.get("source") or "",
                "checks": table.get("checks") or [],
                "rows": structure.get("row_count") or 0,
                "cols": structure.get("col_count") or 0,
                "html": table_grid_html(table),
                "text": table_search_text(table),
            }
        )

    blocks = sorted(
        item.get("blocks") or [],
        key=lambda b: (
            int(b.get("page") or 0),
            (b.get("bbox") or [0, 0, 0, 0])[1] if b.get("bbox") else 0,
            (b.get("bbox") or [0, 0, 0, 0])[0] if b.get("bbox") else 0,
        ),
    )
    for block in blocks:
        page = int(block.get("page") or 0)
        text = (block.get("body_text",block.get("text")) or "").strip()
        if not text:
            continue
        if "body_text" not in block and block.get("source") == "pdf_layer" and overlaps_table(block.get("bbox"), sizes.get(page), table_boxes.get(page) or []):
            continue
        pages[page].append(
            {
                "type": "text",
                "text": text,
                "status": block.get("status") or "",
                "source": block.get("source") or "",
            }
        )
    return pages


def render_report(pdf_path: str, out_dir: str, n_pages: int) -> tuple[str, int]:
    pdf = Path(pdf_path)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    written = 0
    try:
        for i in range(n_pages):
            out = dest / f"p{i + 1:04d}.jpg"
            if out.exists() and out.stat().st_size > 0:
                continue
            page = doc[i]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), alpha=False)
            pix.save(out.as_posix(), jpg_quality=JPEG_QUALITY)
            written += 1
    finally:
        doc.close()
    return pdf.name, written


def extract_text_layer(pdf_path: Path) -> list[str]:
    doc = pymupdf.open(pdf_path)
    try:
        return [page.get_text("text") or "" for page in doc]
    finally:
        doc.close()


def write_js(path: Path, payload) -> None:
    path.write_text(
        "window.COMPARE = window.COMPARE || {};\n"
        + payload
        + "\n",
        encoding="utf-8",
    )


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>年报解析对照</title>
  <style>
    :root {
      --bg: #f4f1ea;
      --panel: #fffdf8;
      --ink: #1d1a16;
      --muted: #6b645b;
      --line: #ddd4c6;
      --accent: #8a3b12;
      --flag: #9b2c2c;
      --table: #1f4d3a;
      --text: #1f3d5c;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; overflow: hidden; background: var(--bg); color: var(--ink); font: 14px/1.5 "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
    body { display: grid; grid-template-columns: 300px minmax(0, 1fr); }
    aside { border-right: 1px solid var(--line); background: #efe8dc; overflow: auto; padding: 16px 14px 32px; }
    h1 { font-size: 16px; margin: 0 0 6px; }
    .sub { color: var(--muted); font-size: 12px; margin-bottom: 14px; }
    h2 { font-size: 12px; letter-spacing: .04em; color: var(--muted); margin: 16px 0 8px; text-transform: none; }
    .case, .docbtn { display: block; width: 100%; text-align: left; border: 1px solid var(--line); background: var(--panel); padding: 8px 10px; margin: 0 0 6px; cursor: pointer; }
    .case:hover, .docbtn:hover, .case.active, .docbtn.active { border-color: var(--accent); }
    .case strong, .docbtn strong { display: block; font-size: 13px; }
    .case span, .docbtn span { color: var(--muted); font-size: 12px; }
    main { display: grid; grid-template-rows: auto auto auto minmax(0, 1fr); min-width: 0; min-height: 0; height: 100%; }
    .toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; padding: 10px 14px; border-bottom: 1px solid var(--line); background: var(--panel); }
    .toolbar button, .toolbar select, .toolbar input { font: inherit; padding: 4px 8px; }
    .why { padding: 8px 14px; background: #f7efe4; border-bottom: 1px solid var(--line); color: #3d342b; }
    .why:empty { display: none; }
    .jumps { display: flex; gap: 6px; flex-wrap: wrap; padding: 0 14px 8px; background: #f7efe4; }
    .jumps:empty { display: none; }
    .jumps button { font: inherit; padding: 3px 8px; cursor: pointer; }
    .jumps button.on { border-color: var(--accent); background: #fff; }
    .split { display: grid; grid-template-columns: 1.15fr 1fr; min-height: 0; overflow: hidden; }
    .split.three { grid-template-columns: 1fr 1fr 1fr; }
    .pane { min-width: 0; overflow: auto; padding: 12px; }
    .pane + .pane { border-left: 1px solid var(--line); }
    .pane h3 { margin: 0 0 8px; font-size: 13px; color: var(--muted); font-weight: 600; }
    .pane img { width: 100%; height: auto; background: white; box-shadow: 0 0 0 1px var(--line); }
    pre.layer { white-space: pre-wrap; word-break: break-word; background: white; border: 1px solid var(--line); padding: 10px; margin: 0; font: 12px/1.45 Consolas, "Sarasa Mono SC", monospace; }
    .block { background: white; border: 1px solid var(--line); margin: 0 0 10px; }
    .block header { display: flex; justify-content: space-between; gap: 8px; padding: 6px 8px; border-bottom: 1px solid var(--line); font-size: 12px; }
    .tag { font-weight: 700; }
    .tag.table { color: var(--table); }
    .tag.text { color: var(--text); }
    .flags { color: var(--flag); }
    .block pre { margin: 0; padding: 8px; white-space: pre-wrap; word-break: break-word; font: 12px/1.5 Consolas, "Sarasa Mono SC", monospace; }
    .block .meta { margin: 0; padding: 6px 8px 0; color: var(--muted); font-size: 12px; }
    .block table.grid { border-collapse: collapse; width: max-content; min-width: 100%; margin: 8px; font-size: 12px; }
    .block table.grid td { border: 1px solid var(--line); padding: 4px 6px; vertical-align: top; background: #fff; }
    .block table.grid td.empty { background: #f7f3ec; }
    .line.flag { background: #fde8e8; }
    .empty { color: var(--muted); }
    mark { background: #ffe08a; }
  </style>
</head>
<body>
  <aside>
    <h1>解析对照原件</h1>
    <div class="sub">左边是 PDF 页面图，右边是通用表格解析的网格和正文。页码与 PDF 阅读器一致。</div>
    <h2>评测里出过问题的页</h2>
    <div id="cases"></div>
    <h2>全部年报</h2>
    <div id="docs"></div>
  </aside>
  <main>
    <div class="toolbar">
      <select id="doc"></select>
      <button id="prev" type="button">上一页</button>
      <input id="page" type="number" min="1" value="1" style="width:72px">
      <span id="pageinfo"></span>
      <button id="next" type="button">下一页</button>
      <label><input id="layer" type="checkbox"> 同时显示 PDF 文字层</label>
      <label><input id="onlyflag" type="checkbox"> 只看带标记的行</label>
      <input id="q" type="search" placeholder="在本页解析里查找" style="min-width:180px">
    </div>
    <div class="why" id="why"></div>
    <div class="jumps" id="jumps"></div>
    <div class="split" id="split">
      <section class="pane">
        <h3>原件</h3>
        <img id="img" alt="原件页面">
      </section>
      <section class="pane" id="layerpane" hidden>
        <h3>PDF 文字层（PyMuPDF 按阅读顺序抽出）</h3>
        <pre class="layer" id="layertext"></pre>
      </section>
      <section class="pane">
        <h3>解析结果（表格网格）</h3>
        <div id="parsed"></div>
      </section>
    </div>
  </main>
  <script src="manifest.js"></script>
  <script>
    const state = { doc: null, page: 1, caseId: null, loaded: {} };
    const $ = (id) => document.getElementById(id);

    function flagsFor(line) {
      const flags = [];
      if (/\d{1,3}(?:,\d{3})+(?:\.\d+)?\s+\d/.test(line) || /\d+\.\d{2}\d+\.\d{2}/.test(line) || /\d{1,3}(?:,\d{3}){2,}\d/.test(line.replace(/\s/g, ""))) flags.push("数字粘连");
      if (/营业成本：主营业务|营业收入 合计 营业成本|同比 （%） 营业成本/.test(line)) flags.push("列名错位");
      if (/利息收入的已赚保费|手续费及佣金支出的退保金|提取保险责任合同准备金/.test(line)) flags.push("利润表科目粘连");
      if (/线上直销/.test(line) && /81\.88%/.test(line) === false && /销售/.test(line)) flags.push("表题可能套错");
      if (/^[\d,.\-%;\s]+$/.test(line) && /\d/.test(line) && line.length > 12) flags.push("裸数字行");
      if (/来自“[^”]*(?:董事长致辞|火箭|运载)/.test(line)) flags.push("表题来自页眉或配图说明");
      return flags;
    }

    function loadDoc(id) {
      if (state.loaded[id]) return Promise.resolve(state.loaded[id]);
      return new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = "parsed/" + id + ".js";
        s.onload = () => { state.loaded[id] = window.COMPARE[id]; resolve(state.loaded[id]); };
        s.onerror = reject;
        document.head.appendChild(s);
      });
    }

    function currentDoc() {
      return (window.COMPARE.docs || []).find((d) => d.id === state.doc);
    }

    function renderSidebar() {
      $("cases").innerHTML = window.COMPARE.cases.map((c) =>
        `<button class="case" data-case="${c.id}"><strong>${c.title}</strong><span>${c.pages.map(p => p.doc + " p" + p.page).join(" · ")}</span></button>`
      ).join("");
      $("docs").innerHTML = window.COMPARE.docs.map((d) =>
        `<button class="docbtn" data-doc="${d.id}"><strong>${d.label}</strong><span>${d.pages} 页</span></button>`
      ).join("");
      $("doc").innerHTML = window.COMPARE.docs.map((d) => `<option value="${d.id}">${d.label}</option>`).join("");
    }

    function highlight(text, q) {
      const esc = text.replace(/[&<>]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[ch]));
      if (!q) return esc;
      const re = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
      return esc.replace(re, (m) => "<mark>" + m + "</mark>");
    }

    async function show() {
      const meta = currentDoc();
      if (!meta) return;
      const data = await loadDoc(state.doc);
      const max = meta.pages;
      state.page = Math.min(Math.max(1, state.page), max);
      $("doc").value = state.doc;
      $("page").value = state.page;
      $("pageinfo").textContent = "/ " + max;
      $("img").src = "pages/" + state.doc + "/p" + String(state.page).padStart(4, "0") + ".jpg";
      const showLayer = $("layer").checked;
      $("layerpane").hidden = !showLayer;
      $("split").classList.toggle("three", showLayer);
      $("layertext").textContent = (data.layers[state.page - 1] || "").trim() || "（这一页文字层是空的）";

      const q = $("q").value.trim();
      const only = $("onlyflag").checked;
      const blocks = data.pages[String(state.page)] || [];
      document.querySelectorAll(".pane").forEach((pane) => { pane.scrollTop = 0; });
      if (!data.ready) {
        $("parsed").innerHTML = '<p class="empty">这一份年报还没有表格解析结果。</p>';
      } else if (!blocks.length) {
        $("parsed").innerHTML = '<p class="empty">这一页没有解析块。可能被当成空白页、封面图，或整页被丢掉了。</p>';
      } else {
      $("parsed").innerHTML = blocks.map((b, i) => {
          if (b.type === "table") {
            const hay = (b.text || "") + " " + (b.title || "");
            if (q && !hay.toLowerCase().includes(q.toLowerCase())) return "";
            const checks = b.checks || [];
            if (only && !checks.length) return "";
            const mark = checks.length ? ` <span class="flags">[${checks.join("，")}]</span>` : "";
            const title = b.title ? `<p class="meta">${highlight(b.title, q)}</p>` : "";
            const note = b.note ? `<p class="meta">${highlight(b.note, q)}</p>` : "";
            const size = (b.rows || 0) + " 行 × " + (b.cols || 0) + " 列";
            return `<article class="block"><header><span class="tag table">表格 · ${size} · 块 ${i + 1}</span>${mark}</header>${title}${note}${b.html || ""}</article>`;
          }
          const lines = (b.text || "").split("\n");
          const rendered = lines.map((line) => {
            const flags = flagsFor(line);
            if (only && !flags.length) return "";
            if (q && !line.toLowerCase().includes(q.toLowerCase())) return "";
            const cls = flags.length ? "line flag" : "line";
            const mark = flags.length ? ` <span class="flags">[${flags.join("，")}]</span>` : "";
            return `<div class="${cls}">${highlight(line, q)}${mark}</div>`;
          }).join("");
          return `<article class="block"><header><span class="tag text">正文 · 块 ${i + 1}</span></header><pre>${rendered || "（本块没有匹配行）"}</pre></article>`;
        }).join("") || '<p class="empty">这一页没有匹配的解析块。</p>';
      }

      document.querySelectorAll(".case,.docbtn").forEach((el) => el.classList.remove("active"));
      const activeDoc = document.querySelector(`.docbtn[data-doc="${state.doc}"]`);
      if (activeDoc) activeDoc.classList.add("active");
      if (state.caseId) {
        const activeCase = document.querySelector(`.case[data-case="${state.caseId}"]`);
        if (activeCase) activeCase.classList.add("active");
      }
      renderJumps();
    }

    function renderJumps() {
      const c = (window.COMPARE.cases || []).find((x) => x.id === state.caseId);
      if (!c || c.pages.length < 2) { $("jumps").innerHTML = ""; return; }
      $("jumps").innerHTML = c.pages.map((p) =>
        `<button type="button" data-doc="${p.doc}" data-page="${p.page}" class="${p.doc === state.doc && p.page === state.page ? "on" : ""}">第 ${p.page} 页</button>`
      ).join("");
    }

    function jump(doc, page, caseId, why) {
      state.doc = doc;
      state.page = page;
      if (caseId !== undefined) state.caseId = caseId;
      if (why !== undefined) $("why").textContent = why || "";
      renderJumps();
      show();
    }

    renderSidebar();
    $("cases").addEventListener("click", (e) => {
      const btn = e.target.closest(".case");
      if (!btn) return;
      const c = window.COMPARE.cases.find((x) => x.id === btn.dataset.case);
      jump(c.pages[0].doc, c.pages[0].page, c.id, c.why);
    });
    $("jumps").addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      const c = window.COMPARE.cases.find((x) => x.id === state.caseId);
      jump(btn.dataset.doc, Number(btn.dataset.page), c ? c.id : null, c ? c.why : "");
    });
    $("docs").addEventListener("click", (e) => {
      const btn = e.target.closest(".docbtn");
      if (!btn) return;
      jump(btn.dataset.doc, 1, null, "");
    });
    $("doc").addEventListener("change", () => jump($("doc").value, 1, null, ""));
    $("prev").addEventListener("click", () => { state.page -= 1; show(); });
    $("next").addEventListener("click", () => { state.page += 1; show(); });
    $("page").addEventListener("change", () => { state.page = Number($("page").value) || 1; show(); });
    $("layer").addEventListener("change", show);
    $("onlyflag").addEventListener("change", show);
    $("q").addEventListener("input", show);
    document.addEventListener("keydown", (e) => {
      if (e.target.matches("input,select,textarea")) return;
      if (e.key === "ArrowLeft") { state.page -= 1; show(); }
      if (e.key === "ArrowRight") { state.page += 1; show(); }
    });

    const first = window.COMPARE.cases[0];
    jump(first.pages[0].doc, first.pages[0].page, first.id, first.why);
  </script>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "parsed").mkdir(exist_ok=True)
    (OUT_DIR / "pages").mkdir(exist_ok=True)

    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    docs_meta = []
    jobs = []

    for pdf in pdfs:
        rid = report_id(pdf)
        item = load_extraction(pdf.name)
        pages = extraction_to_pages(item, page_sizes(pdf))
        layers = extract_text_layer(pdf)
        n_pages = len(layers)
        n_tables = len((item or {}).get("tables") or [])
        payload = {
            "id": rid,
            "filename": pdf.name,
            "ready": bool(item),
            "status": (item or {}).get("status") or "",
            "pages": {str(k): v for k, v in pages.items()},
            "layers": layers,
        }
        js = OUT_DIR / "parsed" / f"{rid}.js"
        js.write_text(
            "window.COMPARE = window.COMPARE || {};\n"
            f"window.COMPARE[{json.dumps(rid)}] = {json.dumps(payload, ensure_ascii=False)};\n",
            encoding="utf-8",
        )
        label = pdf.stem
        docs_meta.append({"id": rid, "label": label, "pages": n_pages, "filename": pdf.name})
        jobs.append((str(pdf), str(OUT_DIR / "pages" / rid), n_pages))
        print(f"parsed {rid}: {n_pages} pages, {n_tables} tables, ready={bool(item)}")

    manifest = {
        "docs": docs_meta,
        "cases": CASES,
    }
    (OUT_DIR / "manifest.js").write_text(
        "window.COMPARE = "
        + json.dumps(manifest, ensure_ascii=False)
        + ";\n",
        encoding="utf-8",
    )
    (OUT_DIR / "index.html").write_text(HTML, encoding="utf-8")

    print(f"rendering {sum(j[2] for j in jobs)} pages ...")
    workers = min(6, max(1, len(jobs)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(render_report, *job) for job in jobs]
        for fut in as_completed(futs):
            name, written = fut.result()
            print(f"  {name}: wrote {written} new images")

    print(f"done -> {OUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
