"""The Tamil deficit under each label standard.

Grouped bars, XLM-R, macro F1 on each standard's own test set.
Both series are the same measure on one axis; the differing test sets are
stated in the caption, not hidden.

Numbers are read from the live results store where available, so this
rebuilds itself as seeds land.
"""
import json, pathlib, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dedcd6"
GOLD_C, SILV_C = "#C4861A", "#018C9E"      # CVD-validated pair
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9.0, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 9.6,
    "axes.titlelocation": "left", "axes.titlepad": 10})

LANGS = ["Malayalam", "English", "Tamil"]

# gold-trained, gold test — XLM-R, from the D1 table (fixed, published)
GOLD = {"Malayalam": (0.8101, 0.0085), "English": (0.7727, 0.0019),
        "Tamil": (0.6164, 0.0184)}

# silver-trained, silver test — read from the store, new recipe
STORE = pathlib.Path(__file__).parent.parent / "runs" / "results" / "store.json"
runs = list(json.loads(STORE.read_text()).values()) if STORE.exists() else []


def silver(lang):
    v = [r["test_macro_f1"] for r in runs
         if r.get("lang") == lang.lower() and r.get("labels") == "silver"
         and r.get("arm") in (None, "control_stock")
         and r.get("model", "xlm-roberta-base") == "xlm-roberta-base"]
    if not v:
        return None
    return (sum(v) / len(v), st.stdev(v) if len(v) > 1 else 0.0, len(v))


SILVER = {l: silver(l) for l in LANGS}
missing = [l for l, v in SILVER.items() if v is None]
if missing:
    print("WARNING: no silver runs yet for", missing)

x = np.arange(len(LANGS))
w = 0.36
fig, ax = plt.subplots(figsize=(4.6, 2.7))

for i, lang in enumerate(LANGS):
    gm, gs = GOLD[lang]
    ax.bar(i - w/2 - 0.01, gm, w, color=GOLD_C, edgecolor=SURFACE, linewidth=2,
           zorder=3, label="Gold (HopeEDI)" if i == 0 else None)
    if gs: ax.errorbar(i - w/2 - 0.01, gm, yerr=gs, fmt="none", ecolor=INK2,
                       elinewidth=1.3, capsize=3, zorder=4)
    ax.text(i - w/2 - 0.01, gm + (gs or 0) + 0.012, f"{gm:.3f}", ha="center",
            fontsize=7.6, color=INK, fontweight="bold", zorder=6,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2))

    s = SILVER[lang]
    if s is None: continue
    sm, ss, n = s
    ax.bar(i + w/2 + 0.01, sm, w, color=SILV_C, edgecolor=SURFACE, linewidth=2,
           zorder=3, label="Silver" if i == 0 else None)
    if ss: ax.errorbar(i + w/2 + 0.01, sm, yerr=ss, fmt="none", ecolor=INK2,
                       elinewidth=1.3, capsize=3, zorder=4)
    ax.text(i + w/2 + 0.01, sm + ss + 0.012, f"{sm:.3f}", ha="center",
            fontsize=7.6, color=INK, fontweight="bold", zorder=6,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2))

# the gap Tamil carries under HopeEDI's labels
gap = GOLD["Malayalam"][0] - GOLD["Tamil"][0]
ax.hlines(GOLD["Malayalam"][0], -0.5, 1.62, color=INK2, lw=0.9,
          linestyle=(0, (4, 3)), zorder=2)
ax.annotate("", xy=(1.62, GOLD["Tamil"][0]), xytext=(1.62, GOLD["Malayalam"][0]),
            arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.1))
ax.text(1.55, (GOLD["Tamil"][0] + GOLD["Malayalam"][0]) / 2,
        f"{gap:.2f}", ha="right", va="center", fontsize=7.6,
        color=INK2, fontweight="bold", zorder=6,
        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2))

ax.set_xticks(x); ax.set_xticklabels(LANGS)
ax.set_ylim(0, 1.17)
ax.set_ylabel("Test macro F1")
ax.set_title("The Tamil deficit is specific to one label standard")
ax.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=2,
          bbox_to_anchor=(0.5, 1.02), handlelength=1.4, columnspacing=1.6)
ax.grid(axis="y", color=GRID, lw=0.7, alpha=.7); ax.set_axisbelow(True)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)

fig.text(0.012, 0.02, "XLM-R. Each bar is scored on its own standard's test "
         "set, so the pair is not a like-for-like\ncomparison; what the figure "
         "shows is the cross-language pattern within each standard.",
         fontsize=6.8, color=INK2)
fig.tight_layout(rect=[0, 0.13, 1, 1])
fig.savefig("figs/gap_by_standard.png", dpi=260)
print("ok ->", {l: SILVER[l] for l in LANGS})
