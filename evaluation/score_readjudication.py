"""Intra-annotator agreement: pass 2 vs pass 1 on the same comments.

Measures whether the same reader reaches the same judgement weeks apart.
This is a consistency measure on the sampled rows, not a pool noise estimate,
so it is deliberately NOT cell-reweighted.
"""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_any(p):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try: return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError: continue
    raise RuntimeError(f"cannot decode {p}")

def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    M = np.zeros((2, 2))
    for ai, bi in zip(a, b): M[ai, bi] += 1
    T = M.sum(); p_o = np.trace(M) / T
    p_e = float((M.sum(1) / T) @ (M.sum(0) / T))
    return (p_o - p_e) / (1 - p_e), p_o, M

sheet = read_any(ROOT / "metrics/readjudication_readable.csv")
key   = read_any(ROOT / "metrics/readjudication_key.csv")

sheet = sheet[sheet["my_label"].notna() &
              (sheet["my_label"].astype(str).str.strip() != "")]
d = sheet.merge(key, on=["row_id", "lang"])
d["pass2"] = d["my_label"].astype(int)
d["pass1"] = d["label_pass1"].astype(int)

print(f"{'':<12}{'kappa':>8}{'agreement':>12}{'n':>6}   flips")
print("-" * 48)
for lang in ("tamil", "malayalam", None):
    s = d if lang is None else d[d.lang == lang]
    if len(s) == 0: continue
    k, po, M = kappa(s["pass1"], s["pass2"])
    flips = int(M[0, 1] + M[1, 0])
    name = "ALL" if lang is None else lang
    print(f"{name:<12}{k:>8.3f}{po:>11.0%}{len(s):>6}   {flips}")

print("\nconfusion (pass1 x pass2), all languages:")
_, _, M = kappa(d["pass1"], d["pass2"])
print(f"            p2=0   p2=1")
print(f"  p1=0  {int(M[0,0]):>6} {int(M[0,1]):>6}")
print(f"  p1=1  {int(M[1,0]):>6} {int(M[1,1]):>6}")
