#!/usr/bin/env python3
"""Summarise the results store: what has landed, what is outstanding,
and the LaTeX for the tables that change."""
import json, pathlib, statistics as st

STORE = pathlib.Path(__file__).parent / "results" / "store.json"
LANGS = ["malayalam", "english", "tamil"]          # fixed reporting order
SEED_SPREAD = {"tamil": 0.0342, "malayalam": 0.0213, "english": None}

store = json.loads(STORE.read_text()) if STORE.exists() else {}
runs = list(store.values())


def pick(**kw):
    out = []
    for r in runs:
        if all(r.get(k) == v for k, v in kw.items()):
            out.append(r)
    return out


def silver_cells(lang):
    """Baseline silver-row runs for a language.

    The DAPT arm is a different condition, not another seed of the baseline,
    so it is excluded; its control arm IS the seed-42 baseline cell.
    """
    return [r for r in runs
            if r.get("lang") == lang and r.get("labels") == "silver"
            and r.get("arm") in (None, "control_stock")
            and r.get("model", "xlm-roberta-base") == "xlm-roberta-base"]


def agg(rs):
    """mean +/- sd over seeds."""
    v = [r["test_macro_f1"] for r in rs]
    if not v: return None
    m = sum(v) / len(v)
    s = st.stdev(v) if len(v) > 1 else 0.0
    return m, s, len(v)


def fmt(a):
    if a is None: return "--"
    m, s, n = a
    return f"{m:.4f}" + (f" $\\pm$ {s:.4f}" if n > 1 else "") + f" ({n})"


print("=" * 78)
print(f"  RESULTS STORE — {len(runs)} runs")
print("=" * 78)
if not runs:
    print("  (empty — nothing ingested yet)")

for r in sorted(runs, key=lambda r: str(r.get("key"))):
    flag = "" if r.get("stopped_early") else "   <-- HIT CAP"
    print(f"  {str(r.get('key'))[:56]:56s} {r['test_macro_f1']:.4f}"
          f"  ep{r['epochs_ran']}/{r['budget']}{flag}")

# ---------------------------------------------------------------- outstanding
print("\n" + "=" * 78)
print("  OUTSTANDING")
print("=" * 78)
todo = []
for lang in LANGS:
    for seed in (42, 1234, 2026):
        if not [r for r in silver_cells(lang) if r.get("seed") == seed]:
            todo.append(f"silver  {lang:10s} xlm-r seed {seed}")
for lr in (1e-5, 2e-5, 3e-5):
    if not pick(lang="english", labels="gold", lr=lr, seed=42):
        todo.append(f"gold    english    xlm-r lr {lr:g} seed 42")
if not pick(arm="dapt"):
    todo.append("DAPT    tamil      xlm-r (both arms)")
print("  all done" if not todo else "\n".join("  - " + t for t in todo))

# ------------------------------------------------------------- silver table
print("\n" + "=" * 78)
print("  SILVER ROW (silver train -> silver test), new recipe")
print("=" * 78)
rows = []
for lang in LANGS:
    a = agg(silver_cells(lang))
    rows.append((lang, a))
    print(f"  {lang.capitalize():12s} {fmt(a)}")

print("\n  LaTeX:")
for lang, a in rows:
    print(f"    {lang.capitalize()} & {fmt(a).replace(' (', ' (')} \\\\")

# ---------------------------------------------------------------- DAPT
d, c = pick(arm="dapt"), pick(arm="control_stock")
if d and c:
    print("\n" + "=" * 78)
    print("  TASK-ADAPTIVE PRETRAINING (RQ2)")
    print("=" * 78)
    cs = {r["seed"]: r for r in c}
    ds = {r["seed"]: r for r in d}
    paired = sorted(set(cs) & set(ds))
    deltas = []
    for sd_ in paired:
        delta = ds[sd_]["test_macro_f1"] - cs[sd_]["test_macro_f1"]
        deltas.append(delta)
        print(f"  seed {sd_:<5} control {cs[sd_]['test_macro_f1']:.4f}"
              f"   adapted {ds[sd_]['test_macro_f1']:.4f}   effect {delta:+.4f}")
    if deltas:
        m = sum(deltas) / len(deltas)
        sdv = st.stdev(deltas) if len(deltas) > 1 else 0.0
        print(f"\n  paired effect: {m:+.4f}"
              + (f" $\\pm$ {sdv:.4f}" if len(deltas) > 1 else "")
              + f"  over {len(deltas)} seed(s)")
        print(f"  Tamil seed spread (D1): {SEED_SPREAD['tamil']}")
        print("  -> " + ("INSIDE the seed spread: null result."
                         if abs(m) < SEED_SPREAD["tamil"]
                         else "OUTSIDE the seed spread."))
        if all(x > 0 for x in deltas) and len(deltas) > 1:
            print(f"     (all {len(deltas)} seeds positive, so the direction is "
                  "consistent even though the magnitude is inside noise)")

# ------------------------------------------------------------ MuRIL vs XLM-R
mur = [r for r in runs if r.get("labels") == "silver"
       and "muril" in str(r.get("model", ""))]
if mur:
    print("\n" + "=" * 78)
    print("  SILVER ROW: XLM-R vs MuRIL, corrected recipe")
    print("=" * 78)
    for lang in LANGS:
        m = [r for r in mur if r.get("lang") == lang]
        x = silver_cells(lang)
        if not m:
            continue
        mv = sum(r["test_macro_f1"] for r in m) / len(m)
        xa = agg(x)
        gap = (xa[0] - mv) if xa else None
        line = (f"  {lang.capitalize():12s} XLM-R {fmt(xa):28s} "
                f"MuRIL {fmt(agg(m)):20s}")
        if gap is not None:
            line += f"  gap {gap:+.4f}"
        if len(m) > 1 and xa and xa[2] > 1:
            from scipy import stats as _st
            t, pv = _st.ttest_ind([r["test_macro_f1"] for r in x],
                                  [r["test_macro_f1"] for r in m],
                                  equal_var=False)
            line += f"   Welch t={t:.2f}, p={pv:.3f}"
        print(line)

# --------------------------------------------------------- english LR sweep
sweep = sorted(pick(lang="english", labels="gold", seed=42),
               key=lambda r: r["lr"])
if sweep:
    print("\n" + "=" * 78)
    print("  ENGLISH LEARNING-RATE SWEEP (RQ1), seed 42, selected on dev")
    print("=" * 78)
    best = max(sweep, key=lambda r: r["dev_macro_f1"])
    for r in sweep:
        mark = "  <-- dev-selected" if r is best else ""
        print(f"  lr {r['lr']:<7g} dev {r['dev_macro_f1']:.4f}   "
              f"test {r['test_macro_f1']:.4f}   ep{r['epochs_ran']}{mark}")
    reps = pick(lang="english", labels="gold", lr=best["lr"])
    if len(reps) > 1:
        print(f"  replicated: {fmt(agg(reps))}")
    else:
        print(f"  -> now replicate lr {best['lr']:g} at seeds 1234 and 2026")
