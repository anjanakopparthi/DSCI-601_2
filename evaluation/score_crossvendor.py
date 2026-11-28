"""Score the second-vendor (ChatGPT) reading against gold, Gemini and the human pass.

Reads:  metrics/crossvendor/mapping.csv        (num -> row_id, from export_crossvendor.py)
        metrics/crossvendor/crossvendor_labels.csv
        metrics/audit_key_<lang>.csv           (gold, Gemini, cell)
        human labels: metrics/audit_sheet_english.csv, and the backup copies
                      for tamil/malayalam (the live ones were regenerated blank)
        data_collection/collected/llm_validation*.csv  (pool cell sizes)

All kappas are cell-reweighted to the true pool proportions, so they are
comparable with the numbers score_audit.py reports.
"""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CV   = ROOT / "metrics/crossvendor"
BK   = ROOT / "metrics/audit_backup_roughdraft"

POOL = {"english":   ROOT / "data_collection/collected/llm_validation_english.csv",
        "tamil":     ROOT / "data_collection/collected/llm_validation.csv",
        "malayalam": ROOT / "data_collection/collected/llm_validation_malayalam.csv"}

HUMAN = {"english":   ROOT / "metrics/audit_sheet_english.csv",
         "tamil":     BK   / "audit_sheet_tamil.csv",
         "malayalam": BK   / "audit_sheet_malayalam.csv"}

def read_any(p):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try: return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError: continue
    raise RuntimeError(f"cannot decode {p}")

def wkappa(a, b, w):
    M = np.zeros((2, 2))
    for ai, bi, wi in zip(a, b, w): M[int(ai), int(bi)] += wi
    T = M.sum(); p_o = np.trace(M) / T
    p_e = float((M.sum(1) / T) @ (M.sum(0) / T))
    return (p_o - p_e) / (1 - p_e), p_o

cv  = read_any(CV / "crossvendor_labels.csv")
m   = read_any(CV / "mapping.csv")
cv  = m.merge(cv, on=["lang", "batch", "num"])[["lang", "row_id", "cv_label"]]

print(f"{'':<11}{'vs gold':>18}{'vs Gemini':>18}{'vs human':>18}")
print("-" * 65)
for lang in ("malayalam", "english", "tamil"):
    key = read_any(ROOT / f"metrics/audit_key_{lang}.csv")
    hum = read_any(HUMAN[lang])[["row_id", "my_label"]]
    d = key.merge(cv[cv.lang == lang], on="row_id").merge(hum, on="row_id")
    d = d[d["my_label"].notna() & (d["my_label"].astype(str).str.strip() != "")]
    d["my_label"] = d["my_label"].astype(int)

    pool = read_any(POOL[lang])
    pool = pool[pool["llm_label"] != -1]
    n_pool = {"agree":    int((pool["label"] == pool["llm_label"]).sum()),
              "disagree": int((pool["label"] != pool["llm_label"]).sum())}
    n_samp = d["cell"].value_counts().to_dict()
    d["w"] = d["cell"].map(lambda c: n_pool[c] / n_samp[c])

    kg, ag = wkappa(d["cv_label"], d["label"],     d["w"])
    kl, al = wkappa(d["cv_label"], d["llm_label"], d["w"])
    kh, ah = wkappa(d["cv_label"], d["my_label"],  d["w"])
    print(f"{lang:<11}{kg:>10.3f} ({ag:.0%}){kl:>10.3f} ({al:.0%}){kh:>10.3f} ({ah:.0%})   n={len(d)}")
print("\nkappa = agreement after removing chance agreement. 1 = perfect, 0 = chance.")
