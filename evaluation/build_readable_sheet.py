"""Attach the English translations to the blind re-adjudication sheet.

Translations are positional: entry i corresponds to row i of
readjudication_sheet.csv (batch1 = rows 0-24, batch2 = rows 25-49).
"""
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sheet = pd.read_csv(ROOT / "metrics/readjudication_sheet.csv", encoding="utf-8")
tr = json.load(open(ROOT / "metrics/readjudication_translations.json",
                    encoding="utf-8"))

assert len(tr) == len(sheet), f"{len(tr)} translations vs {len(sheet)} rows"

out = sheet[["row_id", "lang"]].copy()
out["english"] = tr
out["my_label"] = ""
path = ROOT / "metrics/readjudication_readable.csv"
out.to_csv(path, index=False, encoding="utf-8-sig")   # utf-8-sig so Excel behaves
print(f"-> {path}  ({len(out)} rows)")
print(out.head(3).to_string(index=False))
