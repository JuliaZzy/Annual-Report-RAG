"""Offline regressions for PDF-first tables and the retrieval boundary."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src_langchain'))
from rag_chain_lc import _doc_key
from table_parser import pipeline as p
from table_parser.context import attach_context
from table_parser.documents import documents
from table_parser.grid import cells_from_pymupdf_table
from table_parser.page_layout import page_profile
from table_parser.recovery import stitch
from table_parser.validation import conflicts, suspects


def table(rows, page=1, title='合并利润表'):
    return dict(
        table_id=f'fragment{page}',
        title=title,
        unit='元',
        page=page,
        status='ok',
        region=1,
        checks=[],
        normalized_box=[0.1, 0.1, 0.9, 0.9],
        structure=dict(
            row_count=len(rows),
            col_count=len(rows[0]),
            cells=[
                dict(row=r, col=c, rowspan=1, colspan=1, text=text)
                for r, row in enumerate(rows)
                for c, text in enumerate(row)
            ],
        ),
    )


class TableParsing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.client = p.QwenClient()
        self.client.checkpoints = p.Checkpoints(self.out / 'ck', {'test': 1})
        self.pdf = self.out / '600519_2023.pdf'
        self.crop = self.out / 'test.png'
        Image.new('RGB', (140, 200), 'white').save(self.crop)

    def test_mixed_page_and_body(self):
        doc = fitz.open()
        page = doc.new_page()
        for x in [40, 200, 360]:
            page.draw_line((x, 80), (x, 170))
        for y in [80, 110, 140, 170]:
            page.draw_line((40, y), (360, y))
        for i, (key, value) in enumerate([('Project', 'Year'), ('Cash', '987654'), ('Profit', '44444')]):
            page.insert_text((48, 100 + i * 30), key)
            page.insert_text((205, 100 + i * 30), value)
        page.insert_text((40, 55), 'Text before the native grid')
        for i in range(4):
            for x, value in [(40, 'Item'), (200, str(1100 + i)), (310, str(2200 + i))]:
                page.insert_text((x, 300 + i * 20), value)
        doc.save(self.pdf)
        # Force the same partial native result across PyMuPDF versions.
        native = p.native_tables(page)
        self.assertTrue(native)
        with patch.object(p, 'native_tables', return_value=native[:1]):
            item = p.extract(self.pdf, self.out, self.client, offline=True)
        self.assertFalse(item['warnings'])
        self.assertEqual([r['checks'] for r in item['pages'][0]['regions']], [[], ['requires_model']])
        docs = documents(item, self.pdf)
        body = '\n'.join(d.page_content for d in docs if d.metadata['block_type'] == 'text')
        self.assertIn('Text before', body)
        self.assertNotIn('987654', body)
        self.assertNotIn('2200', body)
        self.assertEqual(sum('987654' in d.page_content for d in docs), 1)
        self.assertTrue(all(d.metadata['page'] == 0 for d in docs))

    def test_page_number_does_not_mask_scan(self):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_image(page.rect, filename=str(self.crop), keep_proportion=False)
        page.insert_text((50, 20), '1')
        self.assertFalse(page_profile(page)[0]['usable'])

    def test_geometry(self):
        class Row:
            def __init__(self, *boxes):
                self.cells = boxes

        class Grid:
            rows = [Row((0, 0, 100, 10), None), Row((0.2, 10.1, 50, 20), (50.1, 10, 100, 20))]

            def extract(self):
                return [['raw\n  title', None], ['a', 'b']]

        cells, h, w = cells_from_pymupdf_table(Grid())
        self.assertEqual((h, w, cells[0].colspan), (2, 2, 2))
        self.assertEqual(cells[0].text, 'raw title')
        self.assertEqual(cells[0].raw_text, 'raw\n  title')

    def test_context_continuation_and_scope(self):
        first = table([['项目', '2023年'], ['销售', '100']], title='')
        next_page = table([['成本', '90'], ['利润', '10']], 2, '')
        parent = table([['项目', '2023年'], ['销售', '80']], 3, '母公司利润表')
        for t in (first, next_page, parent):
            t['cell_boxes'] = {'1,0': [0.1, 0.3, 0.4, 0.4], '1,1': [0.4, 0.3, 0.9, 0.4]}
        first['unit'] = next_page['unit'] = ''
        blocks = [
            dict(page=1, id='caption', normalized_box=[0.1, 0.02, 0.6, 0.04], text='合并利润表'),
            dict(page=1, id='unit', normalized_box=[0.5, 0.05, 0.85, 0.08], text='单位：万元 币种：人民币'),
        ]
        attach_context([first, next_page, parent], blocks)
        self.assertEqual(next_page['logical_table_id'], first['table_id'])
        self.assertEqual(next_page['header_rows'], 0)
        self.assertEqual(next_page['unit'], '万元')
        self.assertEqual(next_page['context_evidence']['currency']['block_id'], 'unit')
        self.assertNotEqual(parent['logical_table_id'], first['table_id'])
        docs = documents({'tables': [next_page], 'blocks': []}, self.pdf)
        self.assertIn('2023年：90', docs[0].page_content)
        self.assertEqual(docs[0].metadata['page'], 1)

    def test_long_tables_stay_separate_and_complete_on_the_same_page(self):
        rows = [['项目', '期末余额']] + [[f'科目{i}', f'{i}.00'] for i in range(100)]
        first = table(rows, title='合并资产负债表')
        second = table([['项目', '本期金额'], ['其他项目', '64.00']])
        second['table_id'] = 'other-table-same-page'
        attach_context([first, second], [])
        a, b = documents({'tables': [first, second], 'blocks': []}, self.pdf)
        self.assertGreater(len(a.page_content), 1000)
        self.assertEqual((a.metadata['row_start'], a.metadata['row_end']), (1, 100))
        self.assertEqual(a.page_content.splitlines()[1:], [f'项目：{name}；期末余额：{value}' for name, value in rows[1:]])
        self.assertNotIn('其他项目', a.page_content)
        self.assertIn('其他项目', b.page_content)
        self.assertEqual(a.metadata['page'], b.metadata['page'])
        self.assertNotEqual(a.metadata['table_id'], b.metadata['table_id'])

    def test_alerts(self):
        t = table([['项目', '2023年'], ['甲', '1,110,568485,905'], ['乙', '5O'], ['丙', '33'], ['丁', '44']])
        self.assertEqual({a['reason'] for a in suspects(t)}, {'joined_numbers', 'number_format'})
        t = table([['项目', '2023年'], ['甲', '100']], 1)
        u = table([['项目', '2023年'], ['甲', '110']], 2)
        attach_context([t, u], [])
        self.assertEqual(len(conflicts([t, u])), 2)
        u['scope'] = '母公司'
        self.assertFalse(conflicts([t, u]))
        with patch.dict(os.environ, {'TABLE_SEMANTIC_CHECKS': '0'}):
            self.assertFalse(suspects(table([['项目', '2023年'], ['甲', '2.33 5.32']])))

    def test_ambiguous_year_and_subtotal(self):
        t = table([['项目', '2023年', '2023年'], ['销售', '10', '20']])
        self.assertIn('ambiguous_year', [a['reason'] for a in suspects(t)])
        t = table([['项目', '年度'], ['收入', ''], ['甲', '10'], ['乙', '20'], ['合计', '40']])
        t['structure']['cells'][2]['colspan'] = 2
        del t['structure']['cells'][3]
        self.assertEqual(suspects(t), [dict(row=4, col=1, reason='subtotal_mismatch')])

    def test_conflicts_cannot_enter_index_without_resolution(self):
        tables = [table([['项目', '2023年'], ['销售', str(100 + i)]], i + 1) for i in range(2)]
        pages = []
        for t in tables:
            t['provenance'] = {}
            pages.append(dict(regions=[dict(crop=str(self.crop), stages=[], checks=[])]))
        attach_context(tables, [])
        p.review_conflicts(tables, pages, None, self.out, self.client, False)
        self.assertTrue(all(t['status'] == 'needs_review' for t in tables))
        self.assertFalse(documents(dict(tables=tables, blocks=[]), self.pdf))

    def test_rejected_modification_outside_target(self):
        t = table([['项目', '年度'], ['甲', '?']])

        def respond(client, paths, prompt, **kwargs):
            context = json.loads(prompt.splitlines()[-1])
            return dict(grid=context['grid'], source=context['source'], patches=[[0, 1, 0, '甲', '乙']])

        with patch.object(p, 'visual', respond), self.assertRaises(ValueError):
            p.patch_region(self.client, self.crop, dict(tables=[t]), [])
        self.assertEqual(t['structure']['cells'][2]['text'], '甲')

    def test_multiple_patch_batches_and_cache(self):
        t = table([['项目', '2023年']] + [[str(i), '?'] for i in range(5)])
        requests = []

        def respond(client, paths, prompt, **kwargs):
            context = json.loads(prompt.splitlines()[-1])
            requests.append(context['targets'])
            return dict(
                grid=context['grid'],
                source=context['source'],
                patches=[target + ['42'] for target in context['targets']],
            )

        with patch.dict(os.environ, {'REVIEW_MAX_PATCH_CELLS': '2'}), patch.object(p, 'visual', respond):
            for _ in range(2):
                tables, _, issues = p.patch_region(self.client, self.crop, dict(tables=[t]), [])
                self.assertFalse(issues)
                self.assertFalse(tables[0]['checks'])
                self.assertEqual(tables[0]['structure']['cells'][-1]['raw_text'], '?')
        self.assertEqual(list(map(len, requests)), [2, 2, 1])

    def test_truncated_ocr_recovers_with_overlap(self):
        im = Image.new('RGB', (140, 200), 'white')
        draw = ImageDraw.Draw(im)
        for y in range(0, 200, 20):
            draw.line((0, y, 139, y), fill='black')
            draw.text((5, y + 3), str(y), fill='black')
        im.save(self.crop)
        results = iter(
            [('partial', {'finish_reason': 'length'})]
            + [
                (
                    '<table><thead><tr><th>项目</th><th>金额</th></tr></thead>'
                    + ''.join(f'<tr><td>行{i}</td><td>{i}</td></tr>' for i in data)
                    + '</table>',
                    {},
                )
                for data in (range(1, 5), range(3, 10))
            ]
        )
        with patch.object(self.client, 'read_region', side_effect=results) as read:
            for _ in range(2):
                items, issues = p.ocr_crop(self.client, self.crop, self.out)
                self.assertFalse(issues)
                self.assertEqual(items[0]['structure']['row_count'], 10)
                self.assertEqual(
                    [c['text'] for c in items[0]['structure']['cells'][2::2]],
                    ['行' + str(i) for i in range(1, 10)],
                )
            self.assertEqual(read.call_count, 3)
        with self.assertRaises(ValueError):
            stitch(table([['h'], ['a'], ['b']]), table([['h'], ['c'], ['d']]), 1)

    def test_identity_includes_token_limits_and_whole_table_range(self):
        self.pdf.write_bytes(b'example')
        key = p._cache_config(self.pdf, self.client, True, False)
        with patch.dict(os.environ, {'PATCH_MAX_OUTPUT_TOKENS': '99999'}):
            self.assertNotEqual(key, p._cache_config(self.pdf, self.client, True, False))
        t = table([['项目', '2023年']] + [['a' * 100, str(i)] for i in range(20)])
        attach_context([t], [])
        [doc] = documents({'tables': [t], 'blocks': []}, self.pdf)
        self.assertEqual(_doc_key(doc), 'fragment1|1|20')
        self.assertEqual(len(doc.page_content.splitlines()), 21)


if __name__ == '__main__':
    unittest.main()
