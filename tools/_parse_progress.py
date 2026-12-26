from pathlib import Path

root = Path(r"d:\Workspace\rag_annual_report\data\parsed_tables\sources")
total = 0
for d in sorted(root.iterdir()):
    pages = list(d.glob("page_*.png"))
    n = max((int(p.stem.split("_")[1]) for p in pages), default=0)
    ckpt = d / "checkpoints"
    n_ckpt = len(list(ckpt.rglob("*.json"))) if ckpt.exists() else 0
    total += n
    print(f"{d.name[:24]:24} pages_seen={n:4} checkpoints={n_ckpt}")
print("sum_max_pages", total)

mon = Path(r"d:\Workspace\rag_annual_report\data\parsed_tables\monitoring\20261222T051401Z-4238e0eb.jsonl")
ok = err = 0
if mon.exists():
    for line in mon.read_text(encoding="utf8").splitlines():
        if '"event": "end"' in line and ('"name": "model.chat"' in line or '"name": "model.ocr"' in line):
            if '"status": "ok"' in line:
                ok += 1
            elif '"status": "error"' in line:
                err += 1
print("model_ok", ok, "model_err", err)
