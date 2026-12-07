"""Blind, numbered comment batches for a second-vendor reading."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "metrics/crossvendor"
OUT.mkdir(exist_ok=True)
BATCH = 25

def read_any(p):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"cannot decode {p}")

rows = []
for lang in ("english", "tamil", "malayalam"):
    d = read_any(ROOT / f"metrics/audit_sheet_{lang}.csv")[["row_id", "text"]]
    d["text"] = d["text"].fillna("").astype(str)
    n = 0
    for start in range(0, len(d), BATCH):
        n += 1
        chunk = d.iloc[start:start + BATCH].reset_index(drop=True)
        lines = [f"{i+1}. {t}" for i, t in enumerate(chunk["text"])]
        (OUT / f"{lang}_batch{n}.txt").write_text("\n".join(lines), encoding="utf-8")
        for i, rid in enumerate(chunk["row_id"]):
            rows.append({"lang": lang, "batch": n, "num": i + 1, "row_id": rid})
    print(f"{lang}: {len(d)} comments -> {n} batches")

pd.DataFrame(rows).to_csv(OUT / "mapping.csv", index=False)
print(f"\n-> {OUT}")