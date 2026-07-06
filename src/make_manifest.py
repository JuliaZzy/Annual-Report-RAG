"""
场景 B 辅助脚本：为 data/raw_pdf/ 下的 PDF 自动生成 manifest.json

用途：换非年报数据源时，不走 download_reports.py，手动把 PDF 放进
      data/raw_pdf/ 后运行本脚本，生成下游 parse_pdf.py 需要的元数据索引。

命名约定（可选）：文件名用「分类_年份_标题.pdf」时会自动拆解元数据，
      拆不出也没关系，doc_id 用文件名兜底，year 留空。

用法：
  python src/make_manifest.py
"""
import re
import json
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw_pdf"
MANIFEST = RAW_DIR.parent / "manifest.json"

# 尝试从文件名解析：分类_年份_其余.pdf（拆不出就用兜底）
NAME_RE = re.compile(r"^(?P<doc_id>[^_]+)_(?P<year>\d{4})_(?P<title>.+)$")


def main():
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"没有找到 PDF，请先把文件放进 {RAW_DIR}")
        return

    manifest = []
    for p in pdfs:
        stem = p.stem
        m = NAME_RE.match(stem)
        if m:
            doc_id, year, title = m["doc_id"], m["year"], m["title"]
        else:
            doc_id, year, title = stem, "", stem

        manifest.append({
            # 注意：下游 chunk_documents / rag_pipeline 里字段名仍叫 stock_code/year，
            # 这里把文档标识塞进 stock_code 复用整套过滤逻辑（见 Step 3 说明）
            "stock_code":   doc_id,
            "year":         year,
            "company_name": doc_id,
            "title":        title,
            "filename":     p.name,
        })
        print(f"  + {p.name}  → id={doc_id} year={year or '(空)'}")

    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n已生成 {MANIFEST}，共 {len(manifest)} 份文档")


if __name__ == "__main__":
    main()
