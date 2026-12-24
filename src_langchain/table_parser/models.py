from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Cell:
    r: int
    c: int
    rowspan: int = 1
    colspan: int = 1
    text: str = ""
    raw_text: Optional[str] = None


@dataclass
class Table:
    table_id: str
    file: str
    page: int
    bbox: tuple
    title: str = ""
    note: str = ""
    unit: str = ""
    n_rows: int = 0
    n_cols: int = 0
    cells: list = field(default_factory=list)
    header_rows: Optional[int] = None
    header_start: Optional[int] = None


@dataclass
class Question:
    id: str
    file_name: str
    resolved_file: Optional[str]
    question_type: str
    question: str
    table_hint: str
    answer_format: str
