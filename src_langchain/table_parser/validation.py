"""Conservative numeric alerts. Never change amounts based on arithmetic."""

import os
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation

from .context import AMOUNT, YEAR, compact, headers, rows_of, paths_for_row
from .grid import grid_errors


def enabled():
    return os.getenv('TABLE_SEMANTIC_CHECKS', '1').lower() not in ('0', 'false', 'off')


def amount(value):
    text = compact(value).replace('，', ',').replace('−', '-')
    if not AMOUNT.fullmatch(text) or text.endswith(('%', '％')):
        return None
    if text.startswith(('(', '（')) and text.endswith((')', '）')):
        text = '-' + text[1:-1]
    try:
        return Decimal(text.replace(',', ''))
    except InvalidOperation:
        return None


def suspects(t):
    if not enabled() or grid_errors(t['structure'], complete=True):
        return []
    temp = dict(t)
    try:
        headers(temp)
    except (TypeError, ValueError):
        return []
    rows = rows_of(t)
    start = temp['header_start'] + temp['header_rows']
    alerts = {}

    def flag(c, reason):
        alerts[c['row'], c['col'], reason] = dict(row=c['row'], col=c['col'], reason=reason)

    columns = defaultdict(list)
    group = []
    for r, row in rows.items():
        nonempty = [c for c in row if c['text'].strip()]
        if r < start:
            for c in nonempty:
                if (
                    len(re.findall(r'(?:19|20)\d{2}年', compact(c['text']))) > 1
                    and c['colspan'] == 1
                    and '至' not in c['text']
                ):
                    flag(c, 'ambiguous_year')
            continue
        for c in nonempty:
            text = c['text'].strip()
            if re.fullmatch(r'[\d.,，%％+\-−()\s]+', text) and (
                text.count('.') > 1 or re.search(r'\.\d{2}\s+[+\-]?\d+|[,，]\d{5,}|[%％]\s*\d', text)
            ):
                flag(c, 'joined_numbers')
            if c['colspan'] == 1:
                columns[c['col']].append(c)
        # Only consider an uninterrupted section introduced by a printed group label.
        if len(nonempty) == 1 and nonempty[0]['colspan'] == t['structure']['col_count']:
            group = [None]
        elif nonempty and compact(nonempty[0]['text']) in ('合计', '小计', '总计'):
            if len(group) >= 3:
                for c in nonempty[1:]:
                    values = [line.get(c['col']) for line in group[1:]]
                    total = amount(c['text'])
                    if (
                        total is not None
                        and None not in values
                        and abs(sum(values) - total) > Decimal('.01') * len(values)
                    ):
                        flag(c, 'subtotal_mismatch')
            group = []
        elif group and len(nonempty) > 1 and not any('其中' in c['text'] for c in nonempty):
            group.append({c['col']: amount(c['text']) for c in nonempty[1:]})
        else:
            group = []
    for cells in columns.values():
        numeric = [c for c in cells if AMOUNT.fullmatch(compact(c['text']))]
        if len(numeric) < 3 or len(numeric) < 0.75 * len(cells):
            continue
        for c in cells:
            text = compact(c['text'])
            if re.fullmatch(r'[(（+\-−]?\d[\d,.，OoIl]*[%％)）]?', text) and (
                re.search('[OoIl]', text)
                or (',' in text and not re.fullmatch(r'[(（+\-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?[%％)）]?', text))
            ):
                flag(c, 'number_format')
    seen = {}
    for i, path in enumerate(temp['column_paths']):
        key = tuple(map(compact, path))
        if key and i in columns and any(YEAR.fullmatch(k) for k in key):
            if key in seen:
                for c in t['structure']['cells']:
                    if c['row'] < start and c['col'] in (i, seen[key]) and c['colspan'] == 1:
                        flag(c, 'ambiguous_year')
            seen[key] = i
    return list(alerts.values())


def conflicts(tables):
    """Compare repeated facts only with matching printed title, scope, unit and year."""
    facts = defaultdict(list)
    if not enabled():
        return {}
    for t in tables:
        if t.get('status') != 'ok' or not all(t.get(k) for k in ('title', 'scope', 'unit', 'column_paths')):
            continue
        context = tuple(compact(t[k]) for k in ('title', 'scope', 'unit', 'currency'))
        for r, row in rows_of(t).items():
            if r < t['header_start'] + t['header_rows']:
                continue
            items = [c for c in row if c['text'].strip()]
            if not items or amount(items[0]['text']) is not None:
                continue
            name = compact(items[0]['text'])
            if name in ('合计', '小计', '其他', '其中'):
                continue
            for c in items[1:]:
                value = amount(c['text'])
                path = tuple(map(compact, paths_for_row(t, r)[c['col']]))
                if value is not None and any(YEAR.fullmatch(k) for k in path):
                    facts[context, name, path].append((t['table_id'], c, value))
    result = defaultdict(list)
    for entries in facts.values():
        if len({i for i, _, _ in entries}) > 1 and len({v for _, _, v in entries}) > 1:
            for i, c, _ in entries:
                result[i].append(dict(row=c['row'], col=c['col'], reason='conflicting_amount'))
    return result
