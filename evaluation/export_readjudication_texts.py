import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "metrics/readjudication_texts"
OUT.mkdir(exist_ok=True)

d = pd.read_csv(ROOT / "metrics/readjudication_sheet.csv", encoding="utf-8")
for b, start in enumerate(range(0, len(d), 25), start=1):
    chunk = d.iloc[start:start + 25].reset_index(drop=True)
    payload = [{"id": i + 1, "text": str(t).replace("\n", " ")}
               for i, t in enumerate(chunk["text"])]
    (OUT / f"batch{b}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"batch{b}.json: {len(chunk)} comments")