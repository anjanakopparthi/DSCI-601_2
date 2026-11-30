"""Blind batches of SILVER-labelled comments for a second-vendor check.

Mirrors the audit export: a second LLM reads the comments under the same
written guideline, and we measure how well it reproduces the silver labels.
The comparison of interest is against the same reader's agreement with
HopeEDI's gold labels on the same language.
"""
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SILVER = ROOT / "processed_silver"
OUT = ROOT / "metrics/silvercheck"
OUT.mkdir(parents=True, exist_ok=True)

N_PER_LANG, BATCH, SEED = 70, 25, 11

rows = []
for lang in ("english", "tamil", "malayalam"):
    d = pd.read_csv(SILVER / f"{lang}_test_silver.csv")
    d["text"] = d["text"].fillna("").astype(str)
    d = d[d["text"].str.strip() != ""].reset_index(drop=True)
    half = N_PER_LANG // 2
    s = pd.concat([
        d[d["label"] == 1].sample(min(half, (d["label"] == 1).sum()), random_state=SEED),
        d[d["label"] == 0].sample(min(half, (d["label"] == 0).sum()), random_state=SEED),
    ]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    n = 0
    for start in range(0, len(s), BATCH):
        n += 1
        chunk = s.iloc[start:start + BATCH].reset_index(drop=True)
        payload = [{"id": i + 1, "text": t.replace("\n", " ")}
                   for i, t in enumerate(chunk["text"])]
        (OUT / f"{lang}_batch{n}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        for i, lab in enumerate(chunk["label"]):
            rows.append({"lang": lang, "batch": n, "num": i + 1,
                         "silver_label": int(lab)})
    print(f"{lang}: {len(s)} comments -> {n} batches "
          f"({int(s['label'].sum())} silver-Hope)")

pd.DataFrame(rows).to_csv(OUT / "silver_key.csv", index=False)
print(f"\n-> {OUT}")
print("-> silver_key.csv   DO NOT paste this to the labeller")
