"""Recover repeated native grids using printed dividers or recurring period/unit rows."""

import re
from collections import defaultdict

import pymupdf as fitz

from .context import UNIT, compact, rows_of
from .normalize import clean_text
from .page_layout import normalized

PERIOD = re.compile(r'(?:19|20)\d\d年(?:度|末|\d{1,2}月\d{1,2}日|第[一二三四1-4]季度)?')


def unit_header(row, following):
    texts = [compact(c["text"]) for c in row]
    if sum(bool(PERIOD.fullmatch(v)) for v in texts) < 2:
        return False
    if any(UNIT.search(v) for v in texts):
        return True
    # A second header line can contain the unit, date suffixes and restatement labels.
    sub = [compact(c["text"]) for c in following if c["text"].strip()]
    return (
        any(UNIT.search(v) for v in sub)
        and any(re.search(r'调整[前后]|\d+月\d+日', v) for v in sub)
        and not any(re.fullmatch(r'[+\-（(]?\d[\d,.]*[%）)]?', v) for v in sub)
    )


def split_sections(table):
    """Only split between complete rows. Keep original page coordinates and source row offsets."""
    rows = rows_of(table)
    starts = [r for r, row in rows.items() if unit_header(row, rows.get(r + 1, []))]
    if len(starts) < 2 or starts[0] != 0:
        return [table]
    cells = table['structure']['cells']
    size = table['structure']['row_count']
    ends = starts[1:] + [size]
    if any(
        end - start < 2 or any(c['row'] < end < c['row'] + c['rowspan'] for c in cells)
        for start, end in zip(starts, ends)
    ):
        return [table]
    sections = []
    for start, end in zip(starts, ends):
        anchors = []
        boxes = {}
        for c in cells:
            if start <= c['row'] < end:
                index = c['row'] - start
                anchors.append(dict(c, row=index))
                boxes[f"{index},{c['col']}"] = table['cell_boxes'][f"{c['row']},{c['col']}"]
        box = [fn(b[i] for b in boxes.values()) for i, fn in enumerate((min, min, max, max))]
        structure = dict(table['structure'], row_count=end - start, cells=anchors)
        info = dict(parent_box=table['normalized_box'], source_row_offset=start, method='repeated_unit_header')
        section = dict(table, normalized_box=box, cell_boxes=boxes, structure=structure, provenance=info)
        if start:
            prior = [c for c in rows.get(start - 1, []) if c['text'].strip()]
            if len(prior) == 1 and not re.search(r'\d', prior[0]['text']):
                section['title'] = prior[0]['text']
                info['caption_box'] = table['cell_boxes'][f"{start - 1},{prior[0]['col']}"]
        sections.append(section)
    return sections


def recover_ruled_grid(page, table):
    """Re-read a collapsed grid only when every row has the same measured vertical strokes."""
    s = table['structure']
    if s['col_count'] > 3 or sum(len(re.findall(r'\d[\d,]*\.\d+', c['text'])) >= 2 for c in s['cells']) < 3:
        return table
    bounds = fitz.Rect(
        *(v * (page.rect.width if i % 2 == 0 else page.rect.height) for i, v in enumerate(table['normalized_box']))
    )
    bands = defaultdict(set)
    for drawing in page.get_drawings():
        rect = drawing['rect']
        if (
            rect.width <= 1.2
            and rect.height >= 5
            and bounds.y0 - 2 <= rect.y0 < rect.y1 <= bounds.y1 + 2
            and bounds.x0 - 10 <= rect.x0 <= bounds.x1 + 10
        ):
            bands[round(rect.y0, 1), round(rect.y1, 1)].add(round((rect.x0 + rect.x1) / 2, 1))
    bands = sorted((y, sorted(xs)) for y, xs in bands.items() if len(xs) > s['col_count'] + 1)
    if len(bands) < 4:
        return table
    xs = bands[0][1]
    if abs(xs[0] - bounds.x0) > 10 or abs(xs[-1] - bounds.x1) > 10:
        return table
    for i, ((top, bottom), edges) in enumerate(bands):
        if len(edges) != len(xs) or any(abs(a - b) > 0.8 for a, b in zip(edges, xs)):
            return table
        if i and not 0 <= top - bands[i - 1][0][1] <= 1.5:
            return table
    if bands[-1][0][1] - bands[0][0][0] < bounds.height * 0.4:
        return table
    cells, boxes = [], {}
    words = page.get_text('words')
    for r, ((top, bottom), edges) in enumerate(bands):
        for col, (left, right) in enumerate(zip(edges, edges[1:])):
            box = fitz.Rect(left, top, right, bottom)
            inside = [
                w for w in words if top <= (w[1] + w[3]) / 2 <= bottom and left <= (w[0] + w[2]) / 2 <= right
            ]
            if any(w[0] < left - 2 or w[2] > right + 2 for w in inside):
                return table
            raw = ' '.join(w[4] for w in sorted(inside, key=lambda w: w[0]))
            cells.append(dict(row=r, col=col, text=clean_text(raw), raw_text=raw, rowspan=1, colspan=1))
            boxes[f'{r},{col}'] = normalized(page, box)
    if sum(bool(c['text']) for c in cells) < len(cells) * 0.7:
        return table
    # Reject candidates that lose numbers or fail to separate the merged amounts.
    amounts = lambda items: re.findall(r'\d[\d,]*\.\d+', ' '.join(c['text'] for c in items))
    if sorted(amounts(cells)) != sorted(amounts(s['cells'])) or any(len(amounts([c])) > 1 for c in cells):
        return table
    box = normalized(page, (xs[0], bands[0][0][0], xs[-1], bands[-1][0][1]))
    return dict(
        table,
        structure=dict(row_count=len(bands), col_count=len(xs) - 1, cells=cells),
        normalized_box=box,
        cell_boxes=boxes,
        provenance=dict(method='repeated_vertical_rules', parent_box=table['normalized_box']),
    )
