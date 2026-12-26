"""Convert verified page fragments to LangChain Documents without losing source locations."""

import hashlib
import json
import re
from pathlib import Path

from langchain_core.documents import Document

from .context import AMOUNT, compact, rows_of, paths_for_row
from .grid import grid_errors


def _table_chunks(t, max_chars=500):
    paths = t['column_paths']
    prefix = ' | '.join(
        dict.fromkeys(
            x
            for x in [
                *t.get('section_path', []),
                t.get('title'),
                t.get('scope'),
                t.get('currency'),
                '单位：' + t['unit'] if t.get('unit') else '',
                t.get('note'),
            ]
            if x
        )
    )
    group, inherited = '', {}
    pieces, size = [], len(prefix)
    rows = rows_of(t)
    consumed = set()
    for r, row in rows.items():
        if r < t['header_start'] + t['header_rows']:
            continue
        if any(h['start'] <= r < h['start'] + h['depth'] for h in t.get('header_sections', [])):
            if pieces:
                yield prefix, pieces
                pieces, size = [], len(prefix)
            inherited, group = {}, ''
            continue
        paths = paths_for_row(t, r)
        active = [c for c in inherited.values() if c['row'] + c['rowspan'] > r]
        fresh = [c for c in row if c['text'].strip() and (r, c['col']) not in consumed]
        if not fresh:
            continue
        cells = sorted(active + fresh, key=lambda c: c['col'])
        for c in cells:
            if c['rowspan'] > 1 and not AMOUNT.fullmatch(compact(c['text'])):
                inherited[c['col']] = c
        if len(cells) == 1 and cells[0]['colspan'] >= max(2, len(paths) // 2):
            group = cells[0]['text']
        row_end = r
        pairs = []
        for c in cells:
            path = ' / '.join(paths[c['col']])
            value = c['text']
            # A split label may continue beside a vertically merged amount.
            if c is cells[0] and not AMOUNT.fullmatch(compact(value)):
                depth = max((n['rowspan'] for n in fresh if AMOUNT.fullmatch(compact(n['text']))), default=1)
                for follow in range(r + 1, r + depth):
                    rest = [cell for cell in rows.get(follow, []) if cell['text'].strip()]
                    if len(rest) != 1 or rest[0]['col'] != c['col'] or AMOUNT.fullmatch(compact(rest[0]['text'])):
                        break
                    value += rest[0]['text']
                    row_end = follow
                    consumed.add((follow, c['col']))
            pairs.append(f'{path}：{value}' if path else value)
        line = '；'.join(pairs)
        if group and group != line and len(cells) > 1:
            line = group + ' | ' + line
        if pieces and size + len(line) + 1 > max_chars:
            yield prefix, pieces
            pieces, size = [], len(prefix)
        pieces.append((r, row_end, line))
        size += len(line) + 1
    if pieces:
        yield prefix, pieces


def documents(item, pdf_path):
    """Index clean fragments only. Page numbers become zero-based at this boundary."""
    source = dict(source=str(pdf_path.resolve()), filename=pdf_path.name)
    chunks = []
    for t in item['tables']:
        if t['status'] != 'ok' or t.get('checks') or grid_errors(t['structure'], complete=True):
            continue
        for prefix, lines in _table_chunks(t):
            meta = dict(
                source,
                page=t['page'] - 1,
                block_type='table',
                table_id=t['table_id'],
                logical_table_id=t['logical_table_id'],
                row_start=lines[0][0],
                column_paths=paths_for_row(t, lines[0][0]),
                row_end=lines[-1][1],
                **{
                    k: t.get(k)
                    for k in (
                        'title',
                        'unit',
                        'currency',
                        'scope',
                        'section_path',
                        'normalized_box',
                        'header_source',
                    )
                },
            )
            content = '\n'.join([prefix] + [line for _, _, line in lines]).strip()
            chunks.append(Document(page_content=content, metadata=meta))
    by_page = {}
    for b in item['blocks']:
        if b.get('status') != 'ok':
            continue
        text = b.get('body_text', b['text']).strip()
        if not text or re.fullmatch(r'\d+\s*(?:/\s*\d+)?|.{0,45}年度报告(?:全文)?', text):
            continue
        y = b.get('normalized_box', [0, 0])[1]
        by_page.setdefault(b['page'], []).append((y, text))
    for page, lines in by_page.items():
        body = '\n'.join(line for _, line in sorted(lines, key=lambda x: x[0]))
        chunks.append(Document(page_content=body, metadata=dict(source, page=page - 1, block_type='text')))
    return chunks


def load_extraction(pdf_path, directory):
    from .pipeline import VERSION

    path = Path(directory) / 'sources' / pdf_path.name / 'extraction.json'
    if not path.exists():
        raise FileNotFoundError(f'缺少解析结果 {path}，请先运行 table_parser.run')
    item = json.loads(path.read_text('utf8'))
    if (
        item.get('config', {}).get('version') != VERSION
        or item.get('incomplete', True)
        or item.get('source_sha256') != hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    ):
        raise ValueError(f'解析版本、完整性或 PDF 指纹不匹配，请重新解析 {pdf_path.name}')
    if item.get('status') != 'parsed':
        import logging

        logging.getLogger(__name__).warning(
            '%s 含 %s 个待复核区域和 %s 条警告，仅索引通过检查的内容',
            pdf_path.name,
            item['unresolved_regions'],
            len(item['warnings']),
        )
    return documents(item, pdf_path)
