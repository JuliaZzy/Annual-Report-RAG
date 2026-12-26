"""单元格文本和提交答案的格式。"""

import json
import re

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def structure_json(row_count: int, col_count: int, cells: list[dict]) -> str:
    payload = {"row_count": row_count, "col_count": col_count, "cells": cells}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return encoded
