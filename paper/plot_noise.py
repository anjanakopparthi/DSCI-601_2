import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

SURFACE,INK,INK2,GRID = "#fcfcfb","#0b0b0b","#52514e","#dedcd6"
ALLB,STRICT = "#9fc3d6","#1f5f7a"
plt.rcParams.update({"figure.facecolor":SURFACE,"axes.facecolor":SURFACE,
 "font.family":"DejaVu Sans","font.size":10.5,"axes.edgecolor":GRID,
 "axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
 "axes.titlecolor":INK,"axes.titleweight":"bold","axes.titlesize":11.5,
 "axes.titlelocation":"left","axes.titlepad":9})

LANGS  = ["Malayalam","English","Tamil"]
ALL    = [28.9, 31.0, 52.0]
STR    = [ 6.3,  3.8, 29.2]
STR_CI = [(4.2,18.3),(1.6,15.8),(22.0,41.9)]

x = np.arange(3)
fig, ax = plt.subplots(figsize=(6.4,3.7))
ax.bar(x, ALL, 0.56, color=ALLB, edgecolor=SURFACE, linewidth=2,
       label="overturned on re-reading (no verdict judgement)")
ax.bar(x, STR, 0.30, color=STRICT, edgecolor=SURFACE, linewidth=2,
       label="judged indefensible (depends on threshold)")
err = np.array([[s-lo for s,(lo,hi) in zip(STR,STR_CI)],
                [hi-s for s,(lo,hi) in zip(STR,STR_CI)]])
ax.errorbar(x, STR, yerr=err, fmt="none", ecolor=INK2, elinewidth=1.3, capsize=4)

for xi,a,s in zip(x,ALL,STR):
    ax.text(xi, a+1.2, f"{a:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
    if s >= 12:
        ax.text(xi, s-1.6, f"{s:.1f}%", ha="center", va="top", fontsize=8.5,
                color="white", fontweight="bold")
    else:
        ax.text(xi+0.22, s+0.8, f"{s:.1f}%", ha="left", va="bottom", fontsize=8.5,
                color=STRICT, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(LANGS)
ax.set_ylim(0,60); ax.set_ylabel("share of labels (%)")
ax.set_title("Only the verdict-free measure orders the languages")
ax.grid(axis="y", color=GRID, lw=0.7, alpha=.7); ax.set_axisbelow(True)
for sp in ("top","right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.2, loc="upper left")

fig.text(0.012,0.025,
 "Outer bar: share a second reading overturns; no adjudication judgement enters it.\n"
 "Inner bar: share judged indefensible \u2014 for English that moved from 18.4% to 3.8%\n"
 "when the same rows were re-adjudicated months apart (\u00a75.5).",
 fontsize=8.0, color=INK2)
fig.tight_layout(rect=[0,0.145,1,1])
fig.savefig("figs/noise_by_language.png", dpi=200)
print("ok")
