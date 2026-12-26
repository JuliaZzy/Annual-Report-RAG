"""Render parsed table records for the pipeline preview."""

import html

from .grid import grid_errors


def table_html(table: dict) -> str:
    """一张表的结构画成 <table>，rowspan 和 colspan 原样写进单元格。"""
    structure = table.get("structure") or {}
    issues = grid_errors(structure, complete=True)
    if issues:
        return '<article><p>结构检查未通过：' + html.escape(', '.join(issues)) + '</p></article>'
    cells = structure.get("cells") or []
    by_row: dict[int, list] = {}
    for cell in cells:
        by_row.setdefault(cell["row"], []).append(cell)
    rows = ['<table class="grid">']
    for row_index in range(structure.get("row_count") or 0):
        rows.append("<tr>")
        for cell in sorted(by_row.get(row_index, []), key=lambda item: item["col"]):
            attrs = []
            if cell.get("rowspan", 1) > 1:
                attrs.append(f' rowspan="{int(cell["rowspan"])}"')
            if cell.get("colspan", 1) > 1:
                attrs.append(f' colspan="{int(cell["colspan"])}"')
            text = cell.get("text") or ""
            if text == "":
                attrs.append(' class="empty"')
                shown = "&nbsp;"
            else:
                shown = html.escape(text)
            rows.append(f"<td{''.join(attrs)}>{shown}</td>")
        rows.append("</tr>")
    rows.append("</table>")
    meta = []
    if table.get("title"):
        meta.append(f"<p class=\"meta\"><b>表题</b> {html.escape(str(table['title']))}</p>")
    for field, label in (
        ("scope", "口径"),
        ("currency", "币种"),
        ("unit", "单位"),
        ("continued_from", "接续表格"),
        ("header_source", "表头来源"),
    ):
        if table.get(field):
            meta.append(f'<p class="meta"><b>{label}</b> {html.escape(str(table[field]))}</p>')
    if table.get("checks"):
        meta.append('<p class="meta"><b>待复核</b> ' + html.escape(', '.join(table['checks'])) + '</p>')
    if table.get("info"):
        info = "；".join(html.escape(str(item)) for item in table["info"])
        meta.append(f"<p class=\"meta\"><b>说明</b> {info}</p>")
    if table.get("note"):
        meta.append(f"<p class=\"meta\"><b>备注</b> {html.escape(str(table['note']))}</p>")
    if table.get("flags"):
        flags = "，".join(
            html.escape(f"{item.get('flag')}@行{item.get('row')}")
            for item in table["flags"]
            if isinstance(item, dict)
        )
        meta.append(f"<p class=\"meta\"><b>修补</b> {flags}</p>")
    size = f"{structure.get('row_count', 0)} 行 × {structure.get('col_count', 0)} 列"
    heading = html.escape(table.get("table_id") or "")
    source = html.escape(table.get("source") or "")
    return (
        "<article>"
        f"<h3>{heading} <span>{size} · {source}</span></h3>" + "".join(meta) + "".join(rows) + "</article>"
    )
