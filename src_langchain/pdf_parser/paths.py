"""DeepDOC 模型放在仓库的 models/deepdoc/，和 BGE 权重一样不进 git。"""

from pathlib import Path

_REQUIRED = (
    "det.onnx",
    "rec.onnx",
    "layout.onnx",
    "tsr.onnx",
    "updown_concat_xgb.model",
    "ocr.res",
)


def deepdoc_model_dir() -> str:
    path = Path(__file__).resolve().parents[2] / "models" / "deepdoc"
    missing = [name for name in _REQUIRED if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"DeepDOC 模型不齐（{path}）：{', '.join(missing)}"
        )
    return str(path)
