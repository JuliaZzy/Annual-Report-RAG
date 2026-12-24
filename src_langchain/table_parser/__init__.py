"""通用文档表格解析。从 PDF/图片恢复带行列和跨度的表格网格。"""

from .pipeline import extract, run

__all__ = ["extract", "run"]
