"""用带文字层和边框的中文季报验证网页上传预览，离线运行。"""

import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi import HTTPException, UploadFile
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from tests import isolated_database
from src_langchain import web_reports
from src_langchain.build_index_lc import annotate_report, complete_report_metadata
from src_langchain.web_reports import parse_upload
from src_langchain.table_parser import pipeline

HEADERS = (
    "项目", "本报告期", "本报告\n期比上\n年同期\n增减变\n动幅度\n(%)",
    "年初至报告期末", "年初至报\n告期末比\n上年同期\n增减变动\n幅度(%)",
)
ROWS = (
    ("营业收入", "644,939,296.85", "36.57", "1,773,520,786.11", "19.26"),
    ("利润总额", "-13,574,034.13", "40.50", "11,465,784.95", "109.33"),
    ("归属于上市公司股东的净利\n润", "-8,941,428.91", "32.98", "-213,760.71", "99.81"),
    ("归属于上市公司股东的扣除\n非经常性损益的净利润", "-18,978,346.13", "-5.01", "-13,340,674.57", "89.08"),
)


def quarterly_report():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 48), "（一）主要会计数据和财务指标", fontname="china-s")
        page.insert_text((420, 74), "单位：元 币种：人民币", fontname="china-s")
        xs = [40, 204, 302, 362, 476, 556]
        ys = [85, 171, 195, 219, 258, 297]
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        # 不同高度的表头文字各自居中，换行处没有横线。
        for r, row in enumerate((HEADERS, *ROWS)):
            for c, cell in enumerate(row):
                lines = cell.splitlines()
                y = (ys[r] + ys[r + 1]) / 2 + 3 - 6 * (len(lines) - 1)
                for line in lines:
                    font = "helv" if line.isascii() else "china-s"
                    page.insert_text((xs[c] + 5, y), line, fontname=font, fontsize=10)
                    y += 12
        page.insert_text((40, 317), "注：“本报告期”指本季度初至本季度末3 个月期间，下同。", fontname="china-s")
        return pdf.tobytes()


class UploadPreviewTests(unittest.TestCase):
    def test_identity_from_report_instead_of_publication_date(self):
        item = {
            "incomplete": False, "pages": [], "tables": [],
            "blocks": [
                {"page": 1, "status": "ok", "text": "公告日期：2026 年4月15日"},
                {"page": 8, "status": "ok", "text": "本报告期、报告期；指；2025 年1 月1 日-2025 年12 月31 日"},
                {"page": 9, "status": "ok", "text": "股票简称；示例股份；股票代码；001234"},
            ],
        }
        file = UploadFile(filename="示例股份年报.pdf", file=io.BytesIO(quarterly_report()))
        with patch.object(pipeline, "extract", return_value=item):
            _, docs, _ = parse_upload(file)
        self.assertEqual(
            {(d.metadata["company_name"], d.metadata["stock_code"], d.metadata["year"]) for d in docs},
            {("示例股份", "001234", "2025")},
        )

    def test_legacy_upload_metadata_and_conflicting_evidence(self):
        cover = Document(page_content="示例股份有限公司2025 年第三季度报告\n证券代码：001234\n证券简称：示例股份")
        conflict = Document(page_content="2024 年年度报告\n股票简称；另一公司；股票代码；002345")
        complete_report_metadata([cover, conflict])
        self.assertEqual(cover.metadata, {})
        conflict.metadata.update(stock_code="003456", year="2023")
        complete_report_metadata([conflict])
        self.assertEqual(conflict.metadata, {"stock_code": "003456", "year": "2023"})
        complete_report_metadata([cover])
        self.assertEqual(cover.metadata, {"company_name": "示例股份", "stock_code": "001234", "year": "2025"})

    def test_company_name_without_a_code(self):
        from src_langchain.build_index_lc import report_identity

        self.assertEqual(report_identity(Path("拓尔思年报.pdf")), ("", "", "拓尔思"))
        cases = (
            ("资料.pdf", "股票简称：海蓝科技", "海蓝科技"),
            ("资料.pdf", "公司的中文简称；海蓝科技", "海蓝科技"),
            ("拓尔思年报.pdf", "资产负债表", "拓尔思"),
            ("拓尔思年报.pdf", "股票简称：海蓝科技", "海蓝科技"),
            ("海蓝科技_2025年年度报告.pdf", "资产负债表", "海蓝科技"),
            ("山东玻纤2025三季度财报.pdf", "资产负债表", "山东玻纤"),
            ("拓尔思年报.pdf", "证券简称：甲股份\n公司中文简称；乙股份", ""),
            ("上市公司年报.pdf", "股票简称：不适用", ""),
            ("上市公司年报.pdf", "资产负债表", ""),
            ("拓尔思-另一家年报.pdf", "资产负债表", ""),
        )
        for filename, text, expected in cases:
            with self.subTest(filename=filename, text=text):
                docs = [Document(page_content=text), Document(page_content="存货；1,000")]
                annotate_report(docs, Path(filename))
                self.assertEqual({d.metadata["company_name"] for d in docs}, {expected})
                self.assertEqual({d.metadata["stock_code"] for d in docs}, {""})

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": ""})
    def test_multiline_header_and_metrics(self):
        file = UploadFile(filename="600519_2023_示例季报.pdf", file=io.BytesIO(quarterly_report()))
        _, docs, preview = parse_upload(file)
        self.assertEqual(preview["parser"], pipeline.VERSION)
        self.assertEqual(preview["pages"], 1)
        self.assertEqual(preview["review_pages"], [])
        tables = [part for part in preview["chunks"] if part["type"] == "table"]
        self.assertEqual({part["page"] for part in tables}, {1})
        self.assertEqual(
            [(doc.metadata["page"], doc.page_content) for doc in docs if doc.metadata["block_type"] == "table"],
            [(0, part["text"]) for part in tables],
        )
        lines = []
        for part in tables:
            text = part["text"]
            self.assertEqual(text.count("单位：元"), 1)
            self.assertEqual(text.count("人民币"), 1)
            self.assertEqual(text.count("注：“本报告期”"), 1)
            self.assertNotIn("——来自", text)
            lines.extend(text.splitlines()[1:])
        expected = [
            "；".join(f"{key}：{value}" for key, value in zip(HEADERS, row)).replace("\n", "")
            for row in ROWS
        ]
        self.assertEqual(lines, expected)
        # 还要防止有框表的数据同时留在正文里。
        all_text = "\n".join(part["text"] for part in preview["chunks"])
        for row in ROWS:
            for value in row[1:]:
                self.assertEqual(all_text.count(value), 1, value)

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-only"})
    def test_scan_requires_opt_in_and_uses_same_table_pipeline(self):
        with pymupdf.open() as pdf, pymupdf.open(stream=quarterly_report(), filetype="pdf") as source:
            page = pdf.new_page(width=300, height=420)
            page.insert_image(page.rect, pixmap=source[0].get_pixmap())
            scan = pdf.tobytes()

        def upload():
            return UploadFile(filename="600519_2023.pdf", file=io.BytesIO(scan))

        region = {"kind": "table", "box": [0, 0, 1, 1]}
        html = ("<table><thead><tr><th>项目</th><th>本报<br>告期</th></tr></thead>"
                "<tr><td>营业<br>收入</td><td>644,939,296.85</td></tr></table>")
        with (
            patch.object(pipeline, "layout_page", return_value=(0, [region])) as layout,
            patch.object(pipeline.QwenClient, "read_region", return_value=(html, {})) as ocr,
        ):
            with self.assertRaises(HTTPException) as error:
                parse_upload(upload())
            self.assertEqual(error.exception.status_code, 422)
            layout.assert_not_called()
            ocr.assert_not_called()
            _, docs, preview = parse_upload(upload(), online=True)
            layout.assert_called_once()
            ocr.assert_called_once()
        self.assertEqual(preview["parser"], pipeline.VERSION)
        self.assertEqual(docs[0].metadata["column_paths"], [["项目"], ["本报告期"]])
        self.assertIn("项目：营业收入；本报告期：644,939,296.85", docs[0].page_content)

    def test_skips_unverified_regions_and_rejects_incomplete_extraction(self):
        item = {
            "incomplete": False,
            "pages": [{"page": 1, "warnings": [], "regions": [{"status": "needs_review"}]}],
            "blocks": [{"page": 1, "status": "ok", "text": "正文内容"}],
            "tables": [{"status": "needs_review"}],
        }

        def upload():
            return UploadFile(filename="600519_2023.pdf", file=io.BytesIO(quarterly_report()))

        with patch.object(pipeline, "extract", return_value=item):
            _, _, preview = parse_upload(upload())
            self.assertEqual(preview["review_pages"], [1])
            self.assertEqual(preview["chunks"], [{"page": 1, "type": "text", "text": "正文内容"}])
            item["incomplete"] = True
            with self.assertRaises(HTTPException) as error:
                parse_upload(upload())
            self.assertEqual(error.exception.status_code, 422)

    def test_new_chunks_for_same_pdf_replace_vectors_after_confirmation(self):
        pdf = quarterly_report()

        def upload():
            return UploadFile(filename="600519_2023.pdf", file=io.BytesIO(pdf))

        partial = {
            "incomplete": False, "pages": [], "tables": [],
            "blocks": [{"page": 1, "status": "ok", "text": "仅正文"}],
        }
        with (
            isolated_database(),
            patch.object(web_reports, "LocalEmbeddings", return_value=DeterministicFakeEmbedding(size=512)),
        ):
            library = web_reports.ReportLibrary()
            self.assertEqual(library.retriever.retrieve("2023 年的营业收入"), [])
            with patch.object(pipeline, "extract", return_value=partial):
                first = library.preview(upload())
            self.assertFalse(library.index(first["preview_id"])["existing"])
            second = library.preview(upload())
            self.assertFalse(library.index(second["preview_id"])["existing"])
            self.assertTrue(library.index(second["preview_id"])["existing"])
            self.assertEqual(library.reports()[0]["filename"], "600519_2023.pdf")
            reloaded = web_reports.ReportLibrary()
            docs = reloaded.retriever.vectorstore.documents
            self.assertEqual([d.page_content for d in docs if d.metadata.get("uploaded")],
                             [c["text"] for c in second["chunks"]])
