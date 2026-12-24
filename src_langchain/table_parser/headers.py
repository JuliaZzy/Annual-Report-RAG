"""Locate column headers without treating caption rows as column labels."""
import re


def header_region(structure, start=None, depth=None):
    """Return (start row, row count), retaining original grid coordinates.

    Explicit metadata wins. Without it, skip leading full-width caption/unit
    rows, then follow vertical spans and horizontal groups with label children.
    Numeric body values and full-width section headings are not header children.
    """
    cells = structure['cells']
    height, width = structure['row_count'], structure['col_count']
    if height < 1 or width < 1:
        raise ValueError('Empty header grid')
    if start is None:
        start = 0
        while width > 1 and start < height - 1:
            row = [c for c in cells if c['row'] == start and str(c.get('text', '')).strip()]
            if len(row) != 1 or row[0]['col'] != 0 or row[0].get('colspan', 1) != width:
                break
            if row[0].get('rowspan', 1) != 1:
                break
            start += 1
    if type(start) is not int or not 0 <= start < height:
        raise ValueError('Header start outside grid')
    if depth is not None:
        if type(depth) is not int or depth < 0 or start + depth > height:
            raise ValueError('Header depth outside grid')
        return start, depth

    end = start + 1
    while True:
        previous = end
        for cell in cells:
            if not start <= cell['row'] < end:
                continue
            end = max(end, cell['row'] + cell.get('rowspan', 1))
            boundary = cell['row'] + cell.get('rowspan', 1)
            if cell.get('colspan', 1) <= 1 or boundary >= height:
                continue
            children = [c for c in cells if c['row'] == boundary
                        and cell['col'] <= c['col']
                        and c['col'] + c.get('colspan', 1) <= cell['col'] + cell['colspan']
                        and str(c.get('text', '')).strip()]
            if len(children) < 2:
                continue
            def label(c):
                text = str(c['text']).strip()
                if re.fullmatch(r'(?:19|20)\d{2}[AEP]?', text):
                    return bool(re.search(r'year|ended|年度|年份', cell.get('text', ''), re.I))
                return not re.fullmatch(r'[\d\s.,%+−–—()￥$\-]+', text)
            if all(label(c) for c in children):
                end = max(end, boundary + 1)
        if end > height:
            raise ValueError('Header span outside grid')
        if end == previous:
            return start, end - start
