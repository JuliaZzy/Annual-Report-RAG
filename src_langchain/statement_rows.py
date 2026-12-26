"""在已验证的资产负债表分块中查找相邻的主项目和「其中」行。"""

import re


def balance_sheet_rows(docs):
    """从 v6 的行文本建小型索引。只识别行名，不把列名或附注正文当成子项。"""
    for doc in docs:
        meta = doc.metadata
        if meta.get("block_type") != "table" or "其中" not in doc.page_content:
            continue
        heading = meta.get("title") or (meta.get("section_path") or [doc.page_content.split("\n", 1)[0]])[-1]
        heading = re.sub(r"\s", "", heading)
        if not re.search(r"资产负债表(?:[（(]?续[)）]?)?(?:$|\|)", heading):
            continue
        scope = meta.get("scope") or next((s for s in ("母公司", "合并") if s in heading), "")
        # 旧续表有时将首行项目名用作列名。仅去掉元数据中实际记录的列名前缀。
        header = next((" / ".join(p) for p in meta.get("column_paths") or [] if p), "项目")
        parent = ""
        pairs = []
        for line in doc.page_content.splitlines():
            label = line.split("；", 1)[0].rsplit("|", 1)[-1].strip()
            label = label.removeprefix(header + "：")
            label = re.sub(r"\s", "", label)
            match = re.fullmatch(r"其中[：:]([^：:]+)", label)
            if match:
                if parent:
                    pairs.append((parent, match[1]))
            else:
                parent = label if re.fullmatch(r"[\u4e00-\u9fff]{2,30}", label) else ""
        if pairs:
            yield doc, scope, pairs


def match_rows(index, query, filters):
    """按提问中的主项和子项匹配。先覆盖不同主项，再保留重复证据。"""
    text = re.sub(r"\s", "", query)
    if "资产负债表" not in text and re.search(r"本期增加|本期减少|新增|转入|摊销|减值|资本化|会计政策", text):
        return [], ""
    scopes = [s for s in ("合并", "母公司") if s in text]
    # 从全库的行名识别问题涉及的科目，但证据只取本次范围内的文档。
    parents = {p for _, _, pairs in index for p, c in pairs if c in text and p in text}
    if not parents and not re.search(r"其中[：:]|资产负债表", text):
        return [], ""
    hits = []
    for doc, scope, pairs in index:
        if scopes and scope not in scopes:
            continue
        if any(doc.metadata.get(key) != value for key, value in filters.items()):
            continue
        matches = [(p, c) for p, c in pairs if c in text and (not parents or p in parents)]
        if matches:
            hits.append((doc, scope, matches))
    if not hits:
        return [], ""

    hits.sort(key=lambda hit: (hit[1] != "合并", -len(hit[2])))
    covered, primary, extra = set(), [], []
    for doc, scope, pairs in hits:
        labels = [f"{p} → 其中：{c}" for p, c in pairs]
        group = extra if covered.issuperset(labels) else primary
        group.append((doc, labels))
        covered.update(labels)

    # 公司、年份由元数据过滤。用报表实际列名查询两路索引，不拼入回答中的数字。
    subject = " ".join(scope + "资产负债表" for scope in scopes or [hits[0][1]])
    period = "期初余额" if re.search(r"期初|年初|上年末", text) else "期末余额"
    children = dict.fromkeys(f"其中：{c}" for _, _, pairs in hits for _, c in pairs)
    rewritten = " ".join([subject, *sorted(parents, key=text.index), *children, period])
    return primary + extra, rewritten
