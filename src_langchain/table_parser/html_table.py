"""Faithful HTML-to-grid conversion; malformed spans are reported, not repaired.

The extractor owns semantic decisions (caption/header/body). This module only
places anchors and retains empty cells. It never splits tables by their text,
drops rows, shrinks spans, invents columns, or promotes body rows into headers.
"""

import re
from html.parser import HTMLParser

from .normalize import clean_text


def _html_body(text):
    match = re.search(r'```(?:html)?\s*(.*?)```', text or '', re.I | re.S)
    return match[1] if match else (text or '')


class _HtmlTables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.current = None
        self.row = None
        self.cell = None
        self.section = None
        self.caption = False
        self.nesting = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'table':
            if self.current is not None:
                self.nesting += 1
                self.current['flags'].append({'flag': 'nested_table'})
                return
            self.current = dict(rows=[], title='', flags=[])
            self.row, self.cell, self.section, self.caption = None, None, None, False
        if self.current is None or self.nesting:
            return
        if tag in ('thead', 'tbody', 'tfoot'):
            self.section = tag
        elif tag == 'caption':
            self.caption = True
        elif tag == 'tr':
            if self.row is not None or self.cell is not None:
                raise ValueError('HTML contains an unclosed row or cell')
            self.row = dict(cells=[], header=self.section == 'thead')
        elif tag in ('td', 'th') and self.row is not None:
            if self.cell is not None:
                raise ValueError('HTML contains an unclosed cell')
            spans = {}
            for name in ('rowspan', 'colspan'):
                raw = attrs.get(name, '1')
                if not isinstance(raw, str) or not re.fullmatch(r'[1-9]\d{0,3}', raw):
                    self.current['flags'].append({'flag': 'invalid_span', 'value': raw})
                    raw = '1'
                spans[name] = int(raw)
            self.cell = dict(text='', **spans, header=tag == 'th')
        elif tag == 'br' and self.cell is not None:
            self.cell['text'] += '\n'

    def handle_data(self, data):
        if self.current is None or self.nesting:
            return
        if self.cell is not None:
            self.cell['text'] += data
        elif self.caption:
            self.current['title'] += data

    def handle_endtag(self, tag):
        if tag == 'table' and self.nesting:
            self.nesting -= 1
            return
        if self.current is None or self.nesting:
            return
        if tag in ('td', 'th') and self.cell is not None and self.row is not None:
            self.cell['raw_text'] = self.cell['text']
            self.cell['text'] = clean_text(self.cell['text'])
            self.row['cells'].append(self.cell)
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            if self.cell is not None:
                raise ValueError('HTML row closed before its cell')
            self.current['rows'].append(self.row)
            self.row = None
        elif tag == 'caption':
            self.caption = False
        elif tag in ('thead', 'tbody', 'tfoot'):
            self.section = None
        elif tag == 'table':
            if self.row is not None or self.cell is not None:
                raise ValueError('HTML table closed before its rows')
            self.tables.append(self.current)
            self.current = None

    def parse(self, text):
        self.feed(_html_body(text))
        self.close()
        if self.current is not None:
            self.current['flags'].append({'flag': 'incomplete_html'})
            if self.row is not None:
                if self.cell is not None:
                    self.row['cells'].append(self.cell)
                self.current['rows'].append(self.row)
            self.tables.append(self.current)
        return self.tables


def structures_from_html(text):
    result = []
    for raw in _HtmlTables().parse(text):
        cells, occupied, header_rows = [], set(), []
        flags = list(raw['flags'])
        height, width = len(raw['rows']), 0
        for r, row in enumerate(raw['rows']):
            col = 0
            if row['header'] or (row['cells'] and all(c['header'] for c in row['cells'])):
                header_rows.append(r)
            for c in row['cells']:
                if c['rowspan'] * c['colspan'] > 100000:
                    raise ValueError('HTML cell span exceeds 100000 positions')
                while (r, col) in occupied:
                    col += 1
                area = {(y, x) for y in range(r, r + c['rowspan']) for x in range(col, col + c['colspan'])}
                if occupied & area:
                    flags.append({'flag': 'overlap', 'row': r, 'col': col})
                if len(occupied | area) > 100000:
                    raise ValueError('HTML occupied grid exceeds 100000 positions')
                occupied |= area
                cells.append(
                    dict(
                        row=r,
                        col=col,
                        text=c['text'],
                        raw_text=c.get('raw_text', c['text']),
                        rowspan=c['rowspan'],
                        colspan=c['colspan'],
                    )
                )
                col += c['colspan']
                width = max(width, col)
        if not cells:
            continue
        if height * width > 100000:
            raise ValueError('HTML grid exceeds 100000 positions')
        if any(r >= height for r, _ in occupied):
            flags.append({'flag': 'out_of_bounds'})
        if len({p for p in occupied if p[0] < height}) != height * width:
            flags.append({'flag': 'missing_cells'})
        item = dict(
            row_count=height,
            col_count=width,
            cells=cells,
            title=raw['title'].strip(),
            note='',
            info=[],
            flags=flags,
        )
        if header_rows:
            if header_rows == list(range(header_rows[0], header_rows[-1] + 1)):
                item.update(header_start=header_rows[0], header_rows=len(header_rows))
            else:
                flags.append({'flag': 'noncontiguous_headers'})
        result.append(item)
    return result
