"""Blind re-adjudication sheet: rows judged weeks ago, labels stripped."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BK = ROOT / "metrics/audit_backup_roughdraft"
SEED, N_PER_LANG = 7, 25

def read_any(p):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"cannot decode {p}")

parts = []
for lang in ("tamil", "malayalam"):
    d = read_any(BK / f"audit_sheet_{lang}.csv")
    d = d[d["my_label"].notna() & (d["my_label"].astype(str).str.strip() != "")]
    d = d.assign(lang=lang)
    parts.append(d.sample(min(N_PER_LANG, len(d)), random_state=SEED))
    print(f"{lang}: {len(d)} previously labelled, sampled {len(parts[-1])}")

s = pd.concat(parts).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

key = s[["row_id", "lang", "my_label"]].rename(columns={"my_label": "label_pass1"})
key.to_csv(ROOT / "metrics/readjudication_key.csv", index=False)

sheet = s[["row_id", "lang", "text"]].copy()
sheet["my_label"] = ""
sheet.to_csv(ROOT / "metrics/readjudication_sheet.csv", index=False)
print(f"\n-> metrics/readjudication_sheet.csv  ({len(sheet)} rows)")
print("-> metrics/readjudication_key.csv   DO NOT OPEN")