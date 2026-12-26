"""单元格文本和提交答案的格式。"""

import json
import re


def clean_text(text: str) -> str:
    # 同一格内的中文折行应连读。保留英文词间、相邻数字间的分隔和原始 raw_text。
    text = re.sub(r"(?<=[\u3400-\u9fff])\s*[\r\n]\s*(?=[\u3400-\u9fff（(])", "", text or "")
    return re.sub(r"\s+", " ", text).strip()


def structure_json(row_count: int, col_count: int, cells: list[dict]) -> str:
    payload = {"row_count": row_count, "col_count": col_count, "cells": cells}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return encoded
