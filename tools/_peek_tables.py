import json
from pathlib import Path

path = Path(r"d:\Workspace\rag_annual_report\data\parsed_tables\sources\000858_2022_五粮液_2022年年度报告.pdf\extraction.json")
item = json.loads(path.read_text(encoding="utf-8"))
print("status", item.get("status"), "tables", len(item.get("tables") or []), "pages", len(item.get("pages") or []), "incomplete", item.get("incomplete"))
for table in item.get("tables") or []:
    if table.get("page") in (10, 13):
        structure = table.get("structure") or {}
        cells = structure.get("cells") or []
        sample = " | ".join((c.get("text") or "").replace("\n", " ")[:20] for c in cells[:8])
        print(f"p{table.get('page')} {structure.get('row_count')}x{structure.get('col_count')} checks={table.get('checks')} title={table.get('title')!r}")
        print(" ", sample)
