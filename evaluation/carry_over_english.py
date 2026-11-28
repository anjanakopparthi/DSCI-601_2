"""Carry existing English adjudications onto the rebuilt 400-row-pool sheet."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_any(p):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"cannot decode {p}")

old = read_any(ROOT / "metrics/audit_backup_roughdraft/audit_sheet_english_labelledByMe.csv")
new = read_any(ROOT / "metrics/audit_sheet_english.csv")

old = old[old["my_label"].notna() & (old["my_label"].astype(str).str.strip() != "")]
prev = old.set_index("row_id")

new["my_label"] = new["row_id"].map(prev["my_label"])
if "note" in prev.columns:
    new["note"] = new["row_id"].map(prev["note"])
new = new.fillna({"my_label": "", "note": ""})

done = (new["my_label"].astype(str).str.strip() != "").sum()
out = ROOT / "metrics/audit_sheet_english_carried.csv"
new.to_csv(out, index=False)

print(f"previously adjudicated rows available: {len(prev)}")
print(f"carried onto new sheet:                {done}")
print(f"still to adjudicate:                   {len(new) - done}")
print(f"-> {out}")