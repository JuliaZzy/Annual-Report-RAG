"""Failure modes that must reduce scores even if the expected number is on the page."""

import sys
import unittest
from pathlib import Path

from test_table_parser import table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluate_tables import score, summarize
from table_parser.context import attach_context
from table_parser.documents import documents
from table_parser.native_refine import split_sections


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(
            id="a",
            pdf="example",
            page=1,
            box=[0.1, 0.1, 0.9, 0.9],
            name="test",
            rows=[["收入", 2, [1, "2023年", "10.00"]]],
        )
        self.t = table([["项目", "2023年", "2022年"], ["收入", "10.00", "12.00"]])
        attach_context([self.t], [])

    def test_wrong_column_and_quarantine(self):
        self.t["column_paths"][1] = ["2022年"]
        metrics = summarize(score([self.case], [self.t], {}))
        self.assertEqual(metrics["number"]["passed"], 1)
        self.assertEqual(metrics["bound"]["passed"], 0)
        self.t["column_paths"][1] = ["2023年"]
        self.t["status"] = "needs_review"
        metrics = summarize(score([self.case], [self.t], {"fragment1": ["收入；2023年：10.00"]}))
        self.assertEqual(metrics["bound"]["passed"], 1)
        self.assertEqual(metrics["indexed_text"]["passed"], 0)

    def test_position_and_one_to_one_assignment(self):
        self.t["structure"]["cells"][4]["text"] = "12.00"
        self.t["structure"]["cells"][5]["text"] = "10.00"
        metrics = summarize(score([self.case, dict(self.case, id="b")], [self.t], {}))
        self.assertEqual(metrics["detected"]["passed"], 1)
        self.assertEqual(metrics["number"]["total"], 2)
        self.assertEqual(metrics["number"]["passed"], 0)

    def test_period_switch_applies_to_text_and_metadata(self):
        t = table(
            [
                ["项目", "2023年", "2022年"],
                ["收入", "10", "12"],
                ["项目", "2023年末", "2022年末"],
                ["资产", "17", "19"],
            ]
        )
        attach_context([t], [])
        [doc] = documents(dict(tables=[t], blocks=[]), Path("sample.pdf"))
        self.assertIn("2023年：10", doc.page_content)
        self.assertIn("2023年末：17", doc.page_content)
        self.assertEqual(doc.metadata["column_paths"][1], ["2023年"])
        [section] = doc.metadata["header_sections"]
        self.assertEqual(section["column_paths"][1], ["2023年末"])
        self.assertEqual(section["start"] + section["depth"], 3)
        self.assertEqual((doc.metadata["row_start"], doc.metadata["row_end"]), (1, 3))

    def test_spanning_cells_prevent_unsafe_split(self):
        t = table(
            [
                ["人民币元", "", "2023年", "2022年"],
                ["收入", "", "10", "12"],
                ["人民币元", "", "2023年末", "2022年末"],
                ["资产", "", "17", "19"],
            ]
        )
        t["structure"]["cells"][5]["rowspan"] = 2
        del t["structure"]["cells"][9]
        self.assertEqual(len(split_sections(t)), 1)
