"""通用文档解析入口。只恢复页面、表格网格和文本块，不答题。"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    from table_parser.pipeline import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--files', type=Path, default=ROOT / 'data' / 'raw_pdf')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'data' / 'parsed_tables_v6')
    parser.add_argument('--only', default='', help='逗号分隔的文件名，只缩小处理范围')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--no-escalation', action='store_true')
    args = parser.parse_args()
    report = run(args.files, args.out_dir, args.only,
                 args.offline, args.fresh, not args.no_escalation)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
