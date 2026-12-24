"""把 PyMuPDF 检出的有框线表收成 Cell 网格，并按题目裁局部结构。"""

import re

from .models import Cell, Table
from .normalize import clean_text, structure_json

CN_DIGIT = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def grid_errors(structure, complete=False):
    """Validate dimensions, anchors and spans without changing source data."""
    issues, occupied = set(), set()
    if not isinstance(structure, dict):
        return ['invalid_structure']
    height, width = structure.get('row_count'), structure.get('col_count')
    if any(type(v) is not int or v < 1 for v in (height, width)):
        return ['invalid_dimensions']
    if height * width > 100000:
        return ['grid_too_large']
    cells = structure.get('cells')
    if not isinstance(cells, list):
        return ['invalid_cells']
    for cell in cells:
        if not isinstance(cell, dict) or not isinstance(cell.get('text'), str):
            issues.add('invalid_cell')
            continue
        values = [cell.get('row'), cell.get('col'), cell.get('rowspan', 1), cell.get('colspan', 1)]
        if any(type(v) is not int for v in values):
            issues.add('invalid_coordinates')
            continue
        row, col, rs, cs = values
        if min(rs, cs) < 1:
            issues.add('invalid_span')
            continue
        if row < 0 or col < 0 or row + rs > height or col + cs > width:
            issues.add('out_of_bounds')
            continue
        slots = {(r, c) for r in range(row, row + rs) for c in range(col, col + cs)}
        if occupied & slots:
            issues.add('overlap')
        occupied |= slots
    if complete and len(occupied) != height * width:
        issues.add('missing_cells')
    return sorted(issues)


def chinese_number(text: str) -> int:
    text = text.strip()
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if "十" in text:
        left, right = text.split("十", 1)
        tens = CN_DIGIT[left] if left else 1
        ones = CN_DIGIT[right] if right else 0
        return tens * 10 + ones
    return CN_DIGIT[text]


def parse_scope(question: str) -> tuple[int | None, int | None]:
    """返回 (行上限, 列上限)。都是 None 时表示整张表。

    「前 N 行和前 M 列」是并集：锚点落在前 N 行，或落在前 M 列。
    只写「表头行」时取第 0 行。
    """
    if re.search(r"整个表格|整张表", question):
        return None, None
    row_limit = _limit(question, "行")
    col_limit = _limit(question, "列")
    if row_limit is None and col_limit is None and "表头" in question:
        return 1, None
    return row_limit, col_limit


def _limit(question: str, unit: str) -> int | None:
    matched = re.search(
        rf"(?:前|第)\s*([0-9]+|[一二两三四五六七八九十]+)\s*{unit}",
        question,
    )
    if not matched:
        return None
    return chinese_number(matched.group(1))


def _edges(values, tolerance=0.8):
    groups = []
    for value in sorted(set(values)):
        if not groups or value - groups[-1][0] > tolerance:
            groups.append([])
        groups[-1].append(value)
    return [sum(group) / len(group) for group in groups]


def cells_from_pymupdf_table(table) -> tuple[list[Cell], int, int]:
    """Use the same clustered boundaries for anchors and far edges."""
    rows = list(table.rows)
    extracted = table.extract()
    boxes = [b for row in rows for b in row.cells if b is not None]
    xs = _edges(x for b in boxes for x in (b[0], b[2]))
    ys = _edges(y for b in boxes for y in (b[1], b[3]))

    def index(edges, value):
        return min(range(len(edges)), key=lambda i: abs(edges[i] - value))

    cells = []
    for r, row in enumerate(rows):
        for c, box in enumerate(row.cells):
            if box is None:
                continue
            left, top = index(xs, box[0]), index(ys, box[1])
            text = extracted[r][c] or ""
            cells.append(
                Cell(top, left, index(ys, box[3]) - top, index(xs, box[2]) - left, clean_text(text), text)
            )
    return cells, len(ys) - 1, len(xs) - 1


def crop_cells(cells: list[Cell], row_limit: int | None, col_limit: int | None) -> list[Cell]:
    if row_limit is None and col_limit is None:
        return list(cells)
    chosen = []
    for cell in cells:
        in_rows = row_limit is not None and cell.r < row_limit
        in_cols = col_limit is not None and cell.c < col_limit
        if in_rows or in_cols:
            chosen.append(cell)
    return chosen


def to_answer_cells(cells: list[Cell]) -> list[dict]:
    ordered = sorted(cells, key=lambda cell: (cell.r, cell.c))
    return [
        {
            "text": cell.text,
            **({"raw_text": cell.raw_text} if cell.raw_text is not None else {}),
            "row": cell.r,
            "col": cell.c,
            "rowspan": cell.rowspan,
            "colspan": cell.colspan,
        }
        for cell in ordered
    ]


def structure_answer(table: Table, question: str) -> str:
    row_limit, col_limit = parse_scope(question)
    if '表头' in question and _limit(question, '行') is None and _limit(question, '列') is None and row_limit == 1:
        from .headers import header_region

        start, depth = header_region(
            {'row_count': table.n_rows, 'col_count': table.n_cols, 'cells': to_answer_cells(table.cells)},
            start=table.header_start,
            depth=table.header_rows,
        )
        chosen = [cell for cell in table.cells if start <= cell.r < start + depth]
    else:
        chosen = crop_cells(table.cells, row_limit, col_limit)
    return structure_json(table.n_rows, table.n_cols, to_answer_cells(chosen))
