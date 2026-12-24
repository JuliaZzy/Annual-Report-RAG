"""Attach printed context, preserving physical fragments and their original row numbers."""

import re
from collections import defaultdict

from .grid import grid_errors
from .headers import header_region

YEAR = re.compile(r'(?:19|20)\d{2}\s*(?:年|年度)?')
AMOUNT = re.compile(r'[(（+\-−]?\d[\d,，]*(?:\.\d+)?[%％)）]?')
UNIT = re.compile(r'(?:单位[：:]?(?:人民币)?|人民币)(亿元|百万元|万元|千元|元(?:/股)?|万股|股|吨|人|%)')
CURRENCY = re.compile(r'人民币|美元|港币|港元|欧元|日元')
HEADING = re.compile(
    r'^(第[一二三四五六七八九十百\d]+[章节]|[一二三四五六七八九十]+、|[（(][一二三四五六七八九十\d]+[)）]|\d+[、.](?!\d))'
)
TITLE = re.compile(r'(?:表(?:[（(]续[)）])?|情况|指标|数据|构成|明细|分析|余额|变动|资料|损益)$')


def compact(text):
    return re.sub(r'\s+', '', text or '')


def rows_of(t):
    rows = defaultdict(list)
    for c in t['structure']['cells']:
        rows[c['row']].append(c)
    return {r: sorted(row, key=lambda c: c['col']) for r, row in sorted(rows.items())}


def headers(t):
    s = t['structure']
    start, depth = header_region(s, t.get('header_start'), t.get('header_rows'))
    explicit = 'header_rows' in t
    first = [compact(c['text']) for c in s['cells'] if c['row'] == start and c['text'].strip()]
    if not explicit and any(AMOUNT.fullmatch(v) and not YEAR.fullmatch(v) for v in first):
        depth = 0
    if not explicit and start + depth == s['row_count']:
        depth = 0
    t.update(header_start=start, header_rows=depth, header_source='explicit' if explicit else 'inferred')
    t['column_paths'] = column_paths(s, start, depth)
    # Balance-sheet values can follow flows in the very same physical grid.
    sections = []
    for r, row in rows_of(t).items():
        if r <= start + depth or r >= s['row_count'] - 1:
            continue
        labels = [compact(c['text']) for c in row if c['text'].strip()]
        if sum(bool(re.fullmatch(r'(?:19|20)\d\d年(?:末|度|\d+月\d+日)?', v)) for v in labels) < 2:
            continue
        if any(AMOUNT.fullmatch(v) for v in labels):
            continue
        _, count = header_region(s, r)
        if r + count < s['row_count']:
            sections.append(dict(start=r, depth=count, column_paths=column_paths(s, r, count)))
    if sections:
        t['header_sections'] = sections


def paths_for_row(t, r):
    for section in reversed(t.get('header_sections', [])):
        if r >= section['start']:
            return section['column_paths']
    return t['column_paths']


def column_paths(s, start, depth):
    paths = [[] for _ in range(s['col_count'])]
    previous = {}
    for c in sorted(s['cells'], key=lambda c: c['row']):
        if start <= c['row'] < start + depth and c['text'].strip():
            for col in range(c['col'], c['col'] + c['colspan']):
                # Consecutive text lines with identical leaf boundaries form one label.
                last = previous.get(col)
                if (
                    last
                    and last['row'] + 1 == c['row']
                    and last['colspan'] == c['colspan'] == 1
                    and last['rowspan'] == 1
                    and (
                        (
                            not re.search(r'\d', last['text'] + c['text'])
                            and not compact(c['text']).startswith(('调整前', '调整后'))
                        )
                        or (
                            re.fullmatch(r'\d{4}年', compact(last['text']))
                            and re.fullmatch(r'\d{1,2}月\d{1,2}日', compact(c['text']))
                        )
                    )
                ):
                    paths[col][-1] += c['text'].strip()
                else:
                    paths[col].append(c['text'].strip())
                previous[col] = c
    # A body cell can span spacer columns within a grouped year header.
    for c in s['cells']:
        if c['row'] >= start + depth and AMOUNT.fullmatch(compact(c['text'])) and c['colspan'] > 1:
            sub = paths[c['col'] : c['col'] + c['colspan']]
            longest = max(sub, key=len)
            if all(all(label in longest for label in path) for path in sub):
                paths[c['col']] = longest
    return paths


def evidence(blocks):
    pages = defaultdict(list)
    for b in blocks:
        lines = b.get('body_lines')
        if lines is None and b.get('normalized_box'):
            lines = [dict(text=line, box=b['normalized_box']) for line in b['text'].splitlines()]
        for line in lines or []:
            text = compact(line['text'])
            if text and not re.fullmatch(r'\d+(?:/\d+)?|.*年度报告(?:全文)?', text):
                pages[b['page']].append(dict(**line, page=b['page'], block_id=b['id']))
    for lines in pages.values():
        lines.sort(key=lambda l: (l['box'][1], l['box'][0]))
    return pages


def bind(t, nearby, section):
    proof = t.setdefault('context_evidence', {})
    t['section_path'] = [l['text'] for l in section]
    proof['section_path'] = list(section)
    for line in reversed(nearby):
        text = compact(line['text'])
        if len(text) > 70:
            continue
        for field, pattern in (('unit', UNIT), ('currency', CURRENCY)):
            match = pattern.search(text)
            if match and not t.get(field):
                t[field] = match[1] if field == 'unit' else match[0]
                proof[field] = line
        if (
            not t.get('title')
            and not UNIT.search(text)
            and not text.startswith(('公司是否', '是否', '注：'))
            and (TITLE.search(text) or HEADING.match(text))
        ):
            t['title'] = line['text']
            proof['title'] = line
    match = re.search('母公司|合并', compact(t.get('title')))
    if match:
        t['scope'] = match[0]
        proof['scope'] = proof.get('title', dict(text=t['title'], page=t['page'], box=t['normalized_box']))
    caption = t.get('provenance', {}).get('caption_box')
    if caption and t.get('title'):
        proof['title'] = dict(page=t['page'], text=t['title'], box=caption)
    for field in ('title', 'scope', 'currency', 'unit', 'note'):
        t.setdefault(field, '')
        if t[field] and field not in proof:
            proof[field] = dict(page=t['page'], box=t['normalized_box'], text=t[field])


def anchors(t):
    """Some PDF grids contain extra empty spacer columns. Compare printed columns."""
    cols = defaultdict(list)
    for r, row in rows_of(t).items():
        if r < t['header_start'] + t['header_rows'] or sum(bool(c['text'].strip()) for c in row) < 2:
            continue
        for c in row:
            if not c['text'].strip():
                continue
            b = t.get('cell_boxes', {}).get(f"{c['row']},{c['col']}")
            if b:
                cols[c['col']].append((b[0], b[2]))
    result = {}
    for i, v in sorted(cols.items(), key=lambda item: -len(item[1])):
        span = max(v, key=v.count)
        if not any(max(abs(x - y) for x, y in zip(span, b)) < 0.015 for b in result.values()):
            result[i] = span
    return dict(sorted(result.items()))


def carry(t, prev):
    if prev.get('status') != 'ok' or t.get('status') != 'ok':
        return
    if any(t.get(k) and prev.get(k) and compact(t[k]) != compact(prev[k]) for k in ('scope', 'unit', 'currency')):
        return
    title = lambda v: re.sub(r'[（(]?续[)）]?$', '', compact(v))
    if t['title'] and title(t['title']) != title(prev['title']):
        return
    a, b = anchors(prev), anchors(t)
    previous_paths = paths_for_row(prev, prev['structure']['row_count'] - 1)
    same = t['column_paths'] == previous_paths and any(t['column_paths'])
    if a and b:
        if (
            len(a) != len(b)
            or len(a) < 2
            or any(abs(x - y) > 0.022 for l, r in zip(a.values(), b.values()) for x, y in zip(l, r))
        ):
            return
        mapping = list(zip(a, b))
    elif same:
        mapping = list(zip(range(len(t['column_paths'])), range(len(previous_paths))))
    else:
        return
    if t['header_rows'] and not all(previous_paths[i] == t['column_paths'][j] for i, j in mapping):
        return
    if not any(previous_paths) or not (prev['title'] or same or prev['header_rows']):
        return
    t['logical_table_id'] = prev['logical_table_id']
    t['continued_from'] = prev['table_id']
    if not t['header_rows']:
        for i, j in mapping:
            t['column_paths'][j] = previous_paths[i]
        t['header_source'] = 'previous_fragment'
        t['context_evidence']['column_paths'] = (
            prev['header_sections'][-1]['evidence']
            if prev.get('header_sections')
            else prev['context_evidence']['column_paths']
        )
    for k in ('scope', 'title', 'currency', 'unit', 'section_path'):
        if not t.get(k) and prev.get(k):
            t[k] = prev[k]
            t['context_evidence'][k] = prev['context_evidence'][k]


def attach_context(tables, blocks):
    pages = evidence(blocks)
    by_page = defaultdict(list)
    for t in tables:
        t['logical_table_id'] = t['table_id']
        by_page[t['page']].append(t)
    section = []
    prev = None
    for page in sorted(set(by_page) | set(pages)):
        lines = pages[page]
        cursor = 0
        ordered = sorted(by_page[page], key=lambda t: t['normalized_box'][1])
        floor = 0
        for t in ordered + [None]:
            top = t['normalized_box'][1] if t else 1.1
            while cursor < len(lines) and lines[cursor]['box'][1] < top:
                line = lines[cursor]
                cursor += 1
                text = compact(line['text'])
                m = HEADING.match(text)
                if m and len(text) < 65:
                    level = 0 if text.startswith('第') else 1 if '、' in m[0] and not text[0].isdigit() else 2
                    section = [(i, l) for i, l in section if i < level] + [(level, line)]
            if not t:
                break
            nearby = [
                l
                for l in lines
                if floor <= l['box'][1] < top
                and l['box'][3] >= top - 0.13
                and l['box'][0] < t['normalized_box'][2] + 0.03
                and l['box'][2] > t['normalized_box'][0] - 0.03
            ]
            floor = t['normalized_box'][3]
            s = t['structure']
            if grid_errors(s, complete=True) or 'invalid_header_region' in t.get('checks', []):
                prev = None
                continue
            headers(t)
            t['context_evidence'] = dict(
                column_paths=[
                    dict(
                        page=page,
                        text=c['text'],
                        row=c['row'],
                        col=c['col'],
                        box=t.get('cell_boxes', {}).get(f"{c['row']},{c['col']}", t['normalized_box']),
                    )
                    for c in s['cells']
                    if t['header_start'] <= c['row'] < t['header_start'] + t['header_rows'] and c['text'].strip()
                ]
            )
            for section_header in t.get('header_sections', []):
                section_header['evidence'] = [
                    dict(
                        page=page,
                        row=c['row'],
                        col=c['col'],
                        text=c['text'],
                        box=t.get('cell_boxes', {}).get(f"{c['row']},{c['col']}", t['normalized_box']),
                    )
                    for c in s['cells']
                    if section_header['start'] <= c['row'] < section_header['start'] + section_header['depth']
                    and c['text'].strip()
                ]
            for c in s['cells']:
                if c['text'].strip() and (
                    c['row'] < t['header_start']
                    or (c['row'] < t['header_start'] + t['header_rows'] and UNIT.search(compact(c['text'])))
                ):
                    nearby.append(
                        dict(
                            text=c['text'],
                            box=t.get('cell_boxes', {}).get(f"{c['row']},{c['col']}", t['normalized_box']),
                            page=page,
                        )
                    )
            for line in lines:
                text = compact(line['text'])
                if floor <= line['box'][1] <= floor + 0.035 and re.match(r'^(?:注|备注|说明)[：:]', text):
                    t['note'] = line['text']
                    t.setdefault('context_evidence', {})['note'] = line
                    break
            bind(t, nearby, [l for _, l in section])
            if top < 0.2 and t is ordered[0]:
                tail = [
                    l
                    for l in pages.get(page - 1, [])
                    if l['box'][1] > 0.76
                    and (not prev or prev['page'] != page - 1 or l['box'][1] >= prev['normalized_box'][3] - 0.003)
                ]
                # A header-only row often falls outside find_tables() at a page break.
                labels = [
                    l
                    for l in tail
                    if YEAR.fullmatch(compact(l['text'])) or compact(l['text']) in ('项目', '科目', '附注')
                ]
                if (
                    not t['header_rows']
                    and not t['title']
                    and len(labels) >= 2
                    and any(TITLE.search(compact(l['text'])) for l in tail)
                ):
                    columns = anchors(t)
                    matched = {
                        i: l for i, (x, r) in columns.items() for l in labels if x < sum(l['box'][::2]) / 2 < r
                    }
                    if len(matched) == len(labels) == len(columns):
                        bind(t, tail, [l for _, l in section])
                        t['context_evidence']['column_paths'] = labels
                        t['header_source'] = 'previous_page_labels'
                        for i, l in matched.items():
                            t['column_paths'][i] = [l['text']]
                if (
                    prev
                    and prev['page'] == page - 1
                    and prev['normalized_box'][3] > 0.77
                    and not any(HEADING.match(compact(l['text'])) for l in tail)
                    and t['header_source'] != 'previous_page_labels'
                ):
                    carry(t, prev)
            prev = t
