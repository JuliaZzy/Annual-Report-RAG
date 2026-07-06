"""
场景 B 辅助脚本：诊断 PDF 的页眉/页脚/页码噪声模式

原理：页眉页脚在几乎每一页都重复出现。统计每一行文本在多少页出现过，
      高频行 = 噪声候选，据此写 parse_pdf.py 里的 NOISE_PATTERNS。
      同时打印疑似标题行（短行 / 编号开头），辅助写 CHAPTER_PATTERNS。

用法：
  python src/inspect_noise.py 你的文件.pdf          # 指定文件
  python src/inspect_noise.py                        # 默认取 raw_pdf 第一个
"""
import sys
import re
from collections import Counter
from pathlib import Path

import fitz

RAW_DIR = Path(__file__).parent.parent / "data" / "raw_pdf"


def main():
    if len(sys.argv) > 1:
        pdf = Path(sys.argv[1])
        if not pdf.is_absolute():
            pdf = RAW_DIR / pdf.name
    else:
        pdfs = sorted(RAW_DIR.glob("*.pdf"))
        if not pdfs:
            print(f"没有 PDF，请先放进 {RAW_DIR}")
            return
        pdf = pdfs[0]

    doc = fitz.open(str(pdf))
    n_pages = len(doc)
    print(f"文件: {pdf.name}  共 {n_pages} 页\n")

    line_pages = Counter()   # 行文本 -> 出现在多少页
    for page in doc:
        seen = set()
        for line in page.get_text("text").splitlines():
            line = line.strip()
            if 1 <= len(line) <= 50 and line not in seen:
                line_pages[line] += 1
                seen.add(line)
    doc.close()

    print("── 高频重复行（页眉/页脚/页码候选，出现页数 ≥ 30%）──")
    threshold = max(2, n_pages * 0.3)
    for text, cnt in line_pages.most_common(40):
        if cnt >= threshold:
            print(f"  [{cnt:>3}/{n_pages} 页]  {text!r}")

    print("\n── 疑似页码行（纯数字 / 破折号包裹）──")
    for text, cnt in line_pages.items():
        if re.fullmatch(r"[—\-\s]*\d+[—\-\s]*", text) and cnt >= 3:
            print(f"  [{cnt:>3} 页]  {text!r}")


if __name__ == "__main__":
    main()
