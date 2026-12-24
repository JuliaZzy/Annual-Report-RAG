"""Score fixed PDF fragments without sending requests or updating any index."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src_langchain"))
from table_parser import pipeline
from table_parser.documents import documents

HERE = Path(__file__).resolve().parent
METRICS = {
    "detected": "定位到标注表格",
    "grid": "网格完整且无重叠",
    "usable": "表格通过检查",
    "row_width": "行名与数字格数正确",
    "number": "指定行及位置的数值正确",
    "header": "指定位置的完整列头正确",
    "bound": "行名、数值和列头同时正确",
    "unit": "表级单位正确",
    "currency": "币种正确",
    "scope": "合并或母公司口径正确",
    "same_as": "应关联的续表已关联",
    "different_from": "独立表保持分开",
    "indexed_text": "检索文本保留行名、列头、数值和标注上下文",
}
NUMBER = re.compile(r"(?:[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?%?|\((?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?%?\))")


def norm(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value or "")).replace("−", "-")


def iou(a, b):
    first, second = fitz.Rect(a), fitz.Rect(b)
    overlap = (first & second).get_area()
    return overlap / max(1e-9, first.get_area() + second.get_area() - overlap)


def match_tables(cases, tables):
    """One-to-one geometry matching, independent of expected text or values."""
    matches, used = {}, set()
    candidates = [
        (iou(case["box"], t["normalized_box"]), case["id"], i)
        for case in cases
        for i, t in enumerate(tables)
        if t["page"] == case["page"]
    ]
    for score, key, i in sorted(candidates, reverse=True):
        if score >= 0.5 and key not in matches and i not in used:
            matches[key] = (tables[i], round(score, 4))
            used.add(i)
    return matches


def full_grid(structure):
    """Independent occupancy oracle, including empty cells and merged spans."""
    rows, cols = structure["row_count"], structure["col_count"]
    if min(rows, cols) < 1 or rows * cols > 100000:
        return False
    occupied = set()
    for cell in structure["cells"]:
        r, c = cell["row"], cell["col"]
        h, w = cell.get("rowspan", 1), cell.get("colspan", 1)
        if min(r, c) < 0 or min(h, w) < 1 or r + h > rows or c + w > cols:
            return False
        for y in range(r, r + h):
            for x in range(c, c + w):
                if (y, x) in occupied:
                    return False
                occupied.add((y, x))
    return len(occupied) == rows * cols


def numeric_rows(table):
    rows, result = defaultdict(list), defaultdict(list)
    for cell in table["structure"]["cells"]:
        if norm(cell["text"]):
            rows[cell["row"]].append(cell)
    for r, row in rows.items():
        label, *others = sorted(row, key=lambda c: c["col"])
        values = [c for c in others if NUMBER.fullmatch(norm(c["text"]))]
        name = norm(label["text"])
        # Printed labels may wrap alongside a single amount spanning several physical rows.
        height = min((c.get("rowspan", 1) for c in values), default=1)
        for next_row in range(r + 1, r + height):
            continued = rows.get(next_row, [])
            if len(continued) != 1 or continued[0]["col"] != label["col"]:
                break
            name += norm(continued[0]["text"])
        result[name].append(values)
    return result


def score(cases, tables, chunks):
    matches = match_tables(cases, tables)
    results = []
    for case in cases:
        key = case["id"]
        table, overlap = matches.get(key, ({}, 0))
        grid = bool(table) and full_grid(table["structure"])
        usable = grid and table.get("status") == "ok" and not table.get("checks")
        checks = {"detected": [bool(table)], "grid": [grid], "usable": [usable]}
        context = {}
        for field in ("unit", "currency", "scope"):
            if field in case:
                checks[field] = [norm(table.get(field)) == norm(case[field])]
                context[field] = [case[field], table.get(field)]
        for relation in ("same_as", "different_from"):
            if relation in case:
                other = matches.get(case[relation], ({}, 0))[0]
                a, b = table.get("logical_table_id"), other.get("logical_table_id")
                checks[relation] = [bool(a and b) and ((a == b) == (relation == "same_as"))]
        values = numeric_rows(table) if grid else {}
        paths = table.get("column_paths", [])
        content = chunks.get(table.get("table_id"), [])
        facts = []
        for label, width, *targets in case["rows"]:
            rows = values.get(norm(label), [])
            row = rows[0] if len(rows) == 1 else []
            checks.setdefault("row_width", []).append(len(row) == width)
            for slot, expected_path, expected_value in targets:
                cell = row[slot - 1] if 0 < slot <= len(row) else None
                value = cell["text"] if cell else None
                active_paths = paths
                for section in table.get("header_sections", []):
                    if cell and section["start"] <= cell["row"]:
                        active_paths = section["column_paths"]
                path = "/".join(active_paths[cell["col"]]) if cell and cell["col"] < len(active_paths) else ""
                correct = norm(value) == norm(expected_value)
                header = norm(path) == norm(expected_path)
                bound = correct and header
                # Require the pair on the same rendered row. Never accept a hit elsewhere on the page.
                pair = norm(expected_path + "：" + expected_value)
                indexed = (
                    bound
                    and usable
                    and all(norm(v[0]) == norm(v[1]) for v in context.values())
                    and any(
                        all(norm(v[0]) in norm(text) for v in context.values())
                        and any(
                            norm(label) in norm(line) and pair in norm(line).split(";")
                            for line in text.splitlines()
                        )
                        for text in content
                    )
                )
                for metric, ok in (
                    ("number", correct),
                    ("header", header),
                    ("bound", bound),
                    ("indexed_text", indexed),
                ):
                    checks.setdefault(metric, []).append(ok)
                facts.append(
                    dict(
                        row=label,
                        slot=slot,
                        expected=[expected_path, expected_value],
                        actual=[path, value],
                        actual_width=len(row),
                        expected_width=width,
                        row_matches=len(rows),
                        bound=bound,
                        indexed_text=indexed,
                    )
                )
        results.append(
            dict(
                id=key,
                pdf=case["pdf"],
                page=case["page"],
                name=case["name"],
                table_id=table.get("table_id"),
                iou=overlap,
                context=context,
                alerts=table.get("checks", []),
                checks=checks,
                facts=facts,
            )
        )
    return results


def summarize(results):
    totals = {}
    for name in METRICS:
        flags = [flag for result in results for flag in result["checks"].get(name, [])]
        if flags:
            totals[name] = dict(passed=sum(flags), total=len(flags), rate=round(sum(flags) / len(flags), 5))
    return totals


def windows(cases):
    by_doc = defaultdict(set)
    for case in cases:
        by_doc[case["pdf"]].update(range(case.get("context_start", case["page"]), case["page"] + 1))
    for pdf, pages in by_doc.items():
        start = last = min(pages)
        for page in sorted(pages)[1:]:
            if page > last + 1:
                yield pdf, start, last
                start = page
            last = page
        yield pdf, start, last


def select_pdf(directory, key):
    paths = list(directory.glob(key + "_*.pdf"))
    if len(paths) != 1:
        raise ValueError(f"{key} 需要唯一的原始 PDF，实际找到 {len(paths)} 份")
    return paths[0]


def offline_run(source, start, end, folder):
    # Never pass labels to the extractor. Keep only truly adjacent pages together.
    sample = folder / f"{source.stem}_{start}-{end}.pdf"
    with fitz.open(source) as doc:
        doc.select(list(range(start - 1, end)))
        doc.save(sample)
    client = pipeline.QwenClient()
    then = time.perf_counter()
    item = pipeline.extract(sample, folder / sample.stem, client, offline=True)
    elapsed = round(time.perf_counter() - then, 3)
    if item["incomplete"]:
        raise RuntimeError(f"{sample.name} 解析未完成")
    for record in item["tables"] + item["blocks"] + item["pages"]:
        record["page"] += start - 1
    stats = client.budget.snapshot()
    return item, dict(
        seconds=elapsed,
        requests=stats["requests"],
        estimated_cost=stats["estimated_cost"],
        currency=stats["currency"],
        tokens=stats["reported_tokens"],
    )


def routing_probes(source, folder):
    """Two controlled variants, scored separately from native financial facts."""
    with fitz.open(source) as pdf:
        img = pdf[4].get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).tobytes("png")
    results = {}
    for kind in ("scan_with_page_number", "embedded_image"):
        path = folder / f"{kind}.pdf"
        with fitz.open() as doc:
            page = doc.new_page()
            if kind == "scan_with_page_number":
                page.insert_image(page.rect, stream=img)
                page.insert_text((40, 25), "5")
            else:
                page.insert_text((45, 60), "Annual report with embedded financial statements.")
                page.insert_image((50, 120, 440, 670), stream=img)
            doc.save(path)
        item = pipeline.extract(path, folder / kind, pipeline.QwenClient(), offline=True)
        page_info = item["pages"][0]
        usable = page_info["profile"]["usable"]
        regions = page_info["regions"]
        ok = (
            not usable and bool(regions)
            if kind == "scan_with_page_number"
            else usable and any(r.get("detection") == "embedded_image" for r in regions)
        )
        results[kind] = dict(passed=ok, layout=page_info.get("layout"), unresolved=item["unresolved_regions"])
    return results


def evaluate(spec, raw, parsed_dir):
    cases = spec["cases"]
    seen = set()
    for case in cases:
        if case["id"] in seen or not case["rows"]:
            raise ValueError(f"重复或空标注 {case['id']}")
        for field in ("same_as", "different_from"):
            if field in case and case[field] not in seen:
                raise ValueError(f"关联片段需要先声明 {case[field]}")
        seen.add(case["id"])
        for label, width, *targets in case["rows"]:
            if not targets or any(
                not 1 <= i <= width or not path or not NUMBER.fullmatch(norm(v)) for i, path, v in targets
            ):
                raise ValueError(f"无效标注 {case['id']} {label}")
    results, runs, fingerprints, probes = [], [], {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for key, start, end in windows(cases):
            source = select_pdf(raw, key)
            if key not in fingerprints:
                fingerprints[key] = hashlib.sha256(source.read_bytes()).hexdigest()
            if parsed_dir:
                path = parsed_dir / "sources" / source.name / "extraction.json"
                item = json.loads(path.read_text("utf8"))
                if item.get("source_sha256") != fingerprints[key] or item.get("incomplete", True):
                    raise ValueError(f"{path} 与原始文件不匹配或处理未完成")
                if item["config"]["version"] != pipeline.VERSION:
                    raise ValueError(f"{path} 需要当前解析版本 {pipeline.VERSION}")
                stats = dict(
                    version=item["config"]["version"], implementation=item["config"].get("implementation")
                )
            else:
                item, stats = offline_run(source, start, end, folder)
            subset = [c for c in cases if c["pdf"] == key and start <= c["page"] <= end]
            tables = [t for t in item["tables"] if start <= t["page"] <= end]
            chunks = defaultdict(list)
            for doc in documents(dict(tables=tables, blocks=[]), source):
                chunks[doc.metadata["table_id"]].append(doc.page_content)
            results.extend(score(subset, tables, chunks))
            runs.append(
                dict(
                    pdf=key,
                    start=start,
                    end=end,
                    stats=stats,
                    pages=[
                        dict(
                            page=p["page"],
                            layout=p.get("layout"),
                            warnings=p["warnings"],
                            region_checks=[r["checks"] for r in p["regions"] if r["checks"]],
                        )
                        for p in item["pages"]
                        if start <= p["page"] <= end
                    ],
                )
            )
        if not parsed_dir and "600519_2023" in fingerprints:
            probes = routing_probes(select_pdf(raw, "600519_2023"), folder)
    if len(results) != len(cases):
        raise ValueError("未覆盖全部标注")
    return dict(
        parser_code_sha256=hashlib.sha256(
            b"".join(path.read_bytes() for path in sorted(Path(pipeline.__file__).parent.glob("*.py")))
        ).hexdigest(),
        cases_sha256=hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
        mode="saved" if parsed_dir else "offline",
        version=spec["version"],
        parser=sorted({r["stats"].get("version", pipeline.VERSION) for r in runs}),
        pymupdf=fitz.VersionBind,
        files=fingerprints,
        summary=summarize(results),
        routing=probes,
        runs=runs,
        cases=results,
    )


def markdown(report):
    lines = [
        "# 年报表格解析评测"
        + (" · 扩展回归样页" if report.get("dataset") == "table_holdout.json" else " · 回归样页"),
        "",
        f"模式 {report['mode']} · {', '.join(report['parser'])} · PyMuPDF {report['pymupdf']}",
        "",
        f"覆盖 {len(report['files'])} 份年报，{len(report['cases'])} 个目标片段。页码按 PDF 从 1 起算。漏检计为该片段所有适用指标失败。",
        "",
        "| 指标 | 通过 / 标注 | 比例 |",
        "|---|---:|---:|",
    ]
    for key, summary in report["summary"].items():
        lines.append(f"| {METRICS[key]} | {summary['passed']} / {summary['total']} | {summary['rate']:.1%} |")
    if report["mode"] == "offline":
        runs = [r["stats"] for r in report["runs"]]
        lines.extend(
            [
                "",
                f"样页抽取共 {sum(r['seconds'] for r in runs):.2f} 秒，模型请求 {sum(r['requests'] for r in runs)} 次，模型费用 0 元。"
                "耗时不含抽页、评分与额外分流检查。",
            ]
        )
        if report["routing"]:
            lines.extend(["", "## 额外分流检查", ""])
        for key, probe in report["routing"].items():
            desc = "整页图片加电子页码" if key == "scan_with_page_number" else "电子正文加嵌入图片"
            lines.append(
                f"- {desc} {'通过' if probe['passed'] else '失败'}，离线待复核区域 {probe['unresolved']} 个。"
            )
    lines.extend(
        ["", "## 逐表结果", "", "| 原件 | 目标 | 行列和值 | 检索文本 | 未通过项 |", "|---|---|---:|---:|---|"]
    )
    for r in report["cases"]:
        checks = r["checks"]
        n = len(r["facts"])
        fails = [METRICS[k] for k, v in checks.items() if not all(v)]
        issues = "未定位到目标表格" if not checks["detected"][0] else "、".join(fails) or "无"
        lines.append(
            f"| {r['pdf']} 第 {r['page']} 页 | {r['name']} | {sum(checks['bound'])}/{n} | {sum(checks['indexed_text'])}/{n} | {issues} |"
        )
    lines.extend(["", "## 已定位表格中的行列差异", ""])
    if all(f["bound"] for r in report["cases"] if r["table_id"] for f in r["facts"]):
        lines.append("已定位片段的抽查点均匹配。")
    for r in report["cases"]:
        if r["table_id"]:
            for f in r["facts"]:
                if not f["bound"]:
                    lines.append(
                        f"- {r['name']} 第 {r['page']} 页，{f['row']} 第 {f['slot']} 个数字格。"
                        f"标注为 {f['expected'][0]} {f['expected'][1]}，实际为 {f['actual'][0] or '无列头'} {f['actual'][1] or '未取到数值'}。"
                    )
    lines.extend(["", "[评分方法与限制](../table_benchmark.md)", ""])
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--holdout", action="store_true", help="使用另外五份年报的扩展回归样页")
    cli.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw_pdf")
    cli.add_argument("--parsed-dir", type=Path, help="复用已有 v6 解析目录，跳过抽页与分流测试")
    cli.add_argument("--out", type=Path, help="输出文件路径前缀")
    args = cli.parse_args()
    spec_file = "table_holdout.json" if args.holdout else "table_cases.json"
    spec = json.loads((HERE / spec_file).read_text("utf8"))
    report = evaluate(spec, args.raw_dir, args.parsed_dir)
    report["dataset"] = spec_file
    out = args.out or HERE / "results" / ("tables_" + report["mode"] + ("_extended" if args.holdout else ""))
    out.parent.mkdir(exist_ok=True, parents=True)
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    out.with_suffix(".md").write_text(markdown(report), encoding="utf8")
    print(markdown(report))


if __name__ == "__main__":
    main()
