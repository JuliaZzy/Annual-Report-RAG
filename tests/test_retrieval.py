"""离线检验分组、去重与重排，跳过模型加载和生成。"""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

from langchain_core.documents import Document

from src_langchain import rag_chain_lc as rag


def make_doc(code, year, index):
    return Document(
        id=f"{code}-{year}-{index}",
        page_content=f"年报片段 {index}",
        metadata={"stock_code": code, "year": year, "page": index},
    )


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        store = SimpleNamespace(documents=[])
        self.r = rag.AnnualReportRetriever(store, use_rerank=False)
        self.r.years = set(rag.CORPUS_YEARS)
        self.r._bm25_search_scored = Mock(return_value=[])
        self.r._lexical_hits = Mock(return_value=[])

    def test_retries_when_corpus_changes_during_retrieval(self):
        from src_langchain import serve

        library = Mock()
        old, new = Mock(), Mock(use_rerank=False)
        type(library).retriever = PropertyMock(side_effect=[old, new, new, new])
        old.retrieve.side_effect = lambda query, filters, trace: trace.append("旧版")
        new.retrieve.side_effect = lambda query, filters, trace: trace.append("新版") or ["新文档"]
        trace = []
        with patch.object(serve.app.state, "library", library, create=True):
            docs, _ = serve.retrieve(serve.QueryRequest(question="营业收入"), trace)
        self.assertEqual(docs, ["新文档"])
        self.assertEqual(trace, ["新版"])

    def test_reranker_keeps_all_groups_beyond_first_batch(self):
        self.r.use_rerank = True
        self.r._reranker = Mock()
        self.r._reranker.predict.side_effect = lambda pairs, **kw: [0.8] * len(pairs)

        def hits(query, filt, k):
            return [(make_doc(filt["stock_code"], filt["year"], i), 1.0) for i in range(k)]

        self.r._vector_search_scored = hits
        self.r._bm25_search_scored = hits
        trace = self.r.retrieve_debug("茅台、五粮液、中国平安、宁德时代和海康威视2021至2023年的业绩")
        docs = trace["final_docs"]
        counts = Counter((d.metadata["stock_code"], d.metadata["year"]) for d in docs)
        self.assertEqual(len(trace["targets"]), 15)
        self.assertEqual(len(trace["rerank_results"]), 15 * rag.TOP_K_EACH)
        self.assertEqual(counts, {target: 5 for target in trace["targets"]})
        self.assertIn("[75]", rag.format_docs(docs))

    def test_only_company_requested_and_optional_evidence(self):
        # 同一公司不同年份共用一组。只有单路召回的靠后候选不凑数。
        groups = {
            code: [make_doc(code, str(2021 + i % 3), i) for i in range(8)]
            for code in ("600519", "000858")
        }
        self.r._vector_search_scored = lambda q, f, k: [(d, 1) for d in groups[f["stock_code"]]]
        self.r._bm25_search_scored = lambda q, f, k: (
            [(groups["600519"][5], 1)] if f["stock_code"] == "600519" else []
        )
        self.r._lexical_hits = lambda q, f, k: (
            groups["600519"][:3] if f["stock_code"] == "600519" else []
        )
        docs = self.r.retrieve("茅台和五粮液的营业收入")
        self.assertEqual([d for d in docs if d.metadata["stock_code"] == "600519"],
                         groups["600519"][:3] + [groups["600519"][5]])
        self.assertEqual([d for d in docs if d.metadata["stock_code"] == "000858"],
                         groups["000858"][:2])

    def test_sparse_years_and_duplicate_candidates(self):
        a = make_doc("600519", "2021", 1)
        b = make_doc("000858", "2021", 2)
        c = make_doc("600519", "2022", 1)
        by_year = {"2021": [a, a, b], "2022": [c], "2023": []}
        self.r._vector_search_scored = Mock(return_value=[])
        self.r._lexical_hits = lambda q, f, k: by_year[f["year"]]
        docs = self.r.retrieve("2021至2023年营业收入")
        self.assertCountEqual(docs, [a, b, c])

    def test_single_target_context(self):
        candidates = [make_doc("300750", "2021", i) for i in range(rag.TOP_K_EACH)]
        self.r._vector_search_scored = Mock(return_value=[(d, 1) for d in candidates])
        self.assertEqual(self.r.retrieve("宁德时代2021年研发费用"), candidates[:rag.TOP_K_SINGLE])

    def test_company_without_stock_code_can_still_route(self):
        from src_langchain.build_index_lc import annotate_report
        from pathlib import Path

        doc = Document(page_content="资产负债表")
        annotate_report([doc], Path("海蓝科技年报.pdf"))
        store = SimpleNamespace(documents=[doc])
        retriever = rag.AnnualReportRetriever(store, use_rerank=False)
        retriever._vector_search_scored = Mock(return_value=[])
        retriever._bm25_search_scored = Mock(return_value=[])
        retriever.retrieve("海蓝科技有多少存货？")
        for search in (retriever._vector_search_scored, retriever._bm25_search_scored):
            self.assertEqual(search.call_args.args[1], {"company_name": "海蓝科技"})


class StatementRetrievalTests(unittest.TestCase):
    """两路召回都漏掉资产负债表，且重排偏好附注时，仍然需要完整的三项证据。"""

    question = "关于示例科技的无形资产、开发支出和存货，三个项目下的数据资源的账面价值是多少"

    def setUp(self):
        def statement(index, rows, scope="合并", code="001234", year="2025", name="示例科技"):
            doc = make_doc(code, year, index)
            doc.metadata.update(
                company_name=name, filename=f"{name}{year}.pdf", uploaded=True, scope=scope,
                block_type="table", title=scope + "资产负债表", column_paths=[["项目"], ["期末余额"], ["期初余额"]],
            )
            doc.page_content = doc.metadata["title"] + " | 单位：元\n" + rows
            return doc

        stock = "项目：存货；期末余额：100\n项目：其中：数据资源"
        intangible = "项目：无形资产；期末余额：90\n项目：其中：数据资源；期末余额：28.00"
        development = "项目：开发支出；期末余额：80\n项目：其中：数据资源；期末余额：39.00；期初余额：38.00"
        docs = [
            statement(3, development, year="2024"),
            statement(4, development, code="005678", name="其他科技"),
            statement(5, intangible + "\n" + development, scope="母公司"),
            statement(6, stock), statement(7, intangible), statement(8, development),
        ]
        self.noise = [make_doc("001234", "2025", i + 10) for i in range(rag.TOP_K_EACH)]
        for doc in self.noise:
            doc.page_content = "研发支出项目；本期增加：88.00"
        store = SimpleNamespace(documents=docs + self.noise)
        self.r = rag.AnnualReportRetriever(store, use_rerank=False)
        self.r._vector_search_scored = Mock(return_value=[(d, 0.1) for d in self.noise])
        self.r._bm25_search_scored = Mock(return_value=[(d, 2) for d in self.noise])
        self.r._rerank_scored = lambda q, docs: [(doc, 0.9) for doc in reversed(docs)]

    def test_subitems_survive_fusion_and_reranking(self):
        result = self.r.retrieve_debug("2025年" + self.question)
        self.assertEqual(result["targets"], [("001234", "2025")])
        self.assertEqual(len(result["rrf_results"]), rag.TOP_K_EACH)
        self.assertEqual({d.metadata["page"] for d in result["final_docs"][:3]}, {6, 7, 8})
        self.assertIn("项目：其中：数据资源\n\n---", rag.format_docs(result["final_docs"]))
        labels = {s for h in result["rrf_results"] for s in h["table_matches"]}
        self.assertEqual(labels, {f"{p} → 其中：数据资源" for p in ("存货", "无形资产", "开发支出")})
        query = self.r._vector_search_scored.call_args.args[0]
        self.assertIn("其中：数据资源 期末余额", query)
        self.assertEqual(self.r._bm25_search_scored.call_args.args[0], query)

    def test_explicit_scope_period_and_non_balance_question(self):
        result = self.r.retrieve_debug("001234母公司开发支出中的数据资源期初余额")
        self.assertEqual(result["final_docs"][0].metadata["page"], 5)
        self.assertIn("母公司资产负债表 开发支出 其中：数据资源 期初余额",
                      self.r._vector_search_scored.call_args.args[0])
        question = "示例科技无形资产中的数据资源本期增加了多少"
        result = self.r.retrieve_debug(question)
        self.assertFalse(any(h["table_matches"] for h in result["rrf_results"]))
        self.assertEqual(self.r._vector_search_scored.call_args.args[0], question)

    def test_debug_followups_restore_user_question_and_respect_new_scope(self):
        import os
        from src_langchain import serve

        history = []
        with patch.object(serve.app.state, "library", SimpleNamespace(retriever=self.r), create=True), \
                patch.dict(os.environ, {"DASHSCOPE_API_KEY": ""}):
            for question in ("2025年" + self.question, "我问的是账面金额是多少", "其中：数据资源", "在99页"):
                response = serve.query_debug(serve.QueryRequest(question=question, history=history))
                target = response.targets[0]
                self.assertEqual(target["filters"], {"stock_code": "001234", "year": "2025"})
                self.assertIn("其中：数据资源", target["search_query"])
                self.assertNotIn("999.00", target["search_query"])
                self.assertEqual(len(target["rrf_results"]), rag.TOP_K_EACH)
                self.assertTrue(all(c.table_matches for c in response.rrf_results[:3]))
                self.assertTrue(all("合并资产负债表" in c.content for c in response.context_chunks[:3]))
                history.append(serve.Turn(question=question, answer="错误数字 999.00"))
            response = serve.query_debug(serve.QueryRequest(question="其他科技的开发支出中数据资源是多少", history=history))
            self.assertEqual(response.targets[0]["filters"], {"stock_code": "005678"})
            self.assertNotIn("存货", response.targets[0]["search_query"])
            self.assertIn("其他科技", response.context_chunks[0].source)

    def test_correction_overrides_old_period_and_scope(self):
        from src_langchain import serve

        history = [serve.Turn(question="示例科技母公司开发支出下数据资源的期初余额是多少", answer="")]
        filters = {}
        query = serve._followup_query("我问的是合并口径的期末余额", history, self.r, filters)
        self.r.retrieve(query, filters)
        self.assertEqual(self.r._vector_search_scored.call_args.args[0], "合并资产负债表 开发支出 其中：数据资源 期末余额")

    def test_legacy_inferred_header_and_filename_filter(self):
        from src_langchain.statement_rows import balance_sheet_rows, match_rows

        old = make_doc("001234", "2025", 20)
        old.metadata.update(block_type="table", section_path=["合并资产负债表"],
                            column_paths=[[], ["其他债权投资"], [], []])
        old.page_content = "其他债权投资：开发支出；80；70\n其他债权投资：其中：数据资源；39；38"
        hits, _ = match_rows(list(balance_sheet_rows([old])), self.question, {})
        self.assertEqual(hits, [(old, ["开发支出 → 其中：数据资源"])])
        self.assertFalse(match_rows(self.r.statement_rows, self.question, {"filename": "无关.pdf"})[0])
