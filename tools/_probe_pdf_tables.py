import fitz
from table_parser.pipeline import looks_tabular, native_tables, text_pdf_page

pdf = r"d:\Workspace\rag_annual_report\data\raw_pdf\600519_2021_贵州茅台_贵州茅台2021年年度报告.pdf"
doc = fitz.open(pdf)
text_pages = native_pages = tabular_no_table = vision_candidates = 0
for i, page in enumerate(doc, 1):
    if not text_pdf_page(page):
        print("non-text", i)
        continue
    text_pages += 1
    tables = native_tables(page)
    if tables:
        native_pages += 1
    elif looks_tabular(page):
        tabular_no_table += 1
        vision_candidates += 1
        if vision_candidates <= 10:
            print("fallback candidate", i, " ".join(page.get_text("text").split())[:70])
print(f"pages={len(doc)} text={text_pages} native_table_pages={native_pages} tabular_without_native={tabular_no_table}")
doc.close()
