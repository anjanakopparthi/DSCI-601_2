import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

S1,S2 = "#2a78d6","#eb6834"
SURFACE,INK,INK2,GRID = "#fcfcfb","#0b0b0b","#52514e","#dedcd6"
plt.rcParams.update({"figure.facecolor":SURFACE,"axes.facecolor":SURFACE,
 "font.family":"DejaVu Sans","font.size":11,"axes.edgecolor":GRID,
 "axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
 "axes.titlecolor":INK,"axes.titleweight":"bold","axes.titlesize":12,
 "axes.titlelocation":"left","axes.titlepad":10})

SEED_SPREAD = 0.0342          # measured Tamil seed range from the sweep
HALF = SEED_SPREAD/2
# (label, value, sd or None, kind)  sd given => multi-seed mean
ROWS = [
 ("Random head, no training (MuRIL)", 0.3159, None, "control"),
 ("Random head, no training (XLM-R)", 0.3499, None, "control"),
 ("Frozen encoder + log. reg. (MuRIL)", 0.5483, None, "control"),
 ("XLM-R, 8 epochs",                  0.6164, 0.0184, "model"),
 ("XLM-R, 16-epoch budget",           0.6168, None, "model"),
 ("Frozen encoder + log. reg. (XLM-R)",0.6205, None, "control"),
 ("MuRIL, 16-epoch budget",           0.6265, None, "model"),
 ("TF-IDF + logistic regression",     0.6300, None, "control"),
 ("MuRIL, 8 epochs",                  0.6359, 0.0008, "model"),
 ("MuRIL + DAPT",                     0.6489, 0.0021, "model"),
]
y = np.arange(len(ROWS))
fig, ax = plt.subplots(figsize=(9.2,5.6))

best = max(r[1] for r in ROWS)
ax.axvspan(best-SEED_SPREAD, best, color=GRID, alpha=0.5, zorder=0)

for yi,(lab,v,sd,kind) in zip(y,ROWS):
    c = S1 if kind=="model" else S2
    if sd is not None:
        ax.errorbar(v, yi, xerr=sd, fmt="none", ecolor=c, elinewidth=1.8,
                    capsize=4, capthick=1.8, zorder=3)
        ax.plot(v, yi, "o", ms=10, color=c, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=1.6)
        ax.annotate(f"{v:.4f} ± {sd:.4f}", (v+sd, yi), xytext=(9,0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
    else:
        ax.errorbar(v, yi, xerr=HALF, fmt="none", ecolor=c, elinewidth=1.1,
                    alpha=0.45, capsize=0, zorder=2)
        ax.plot(v, yi, "o", ms=10, markerfacecolor=SURFACE, markeredgecolor=c,
                markeredgewidth=2, zorder=4)
        ax.annotate(f"{v:.4f}", (v+HALF, yi), xytext=(9,0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK2)

ax.set_yticks(y); ax.set_yticklabels([r[0] for r in ROWS], fontsize=10)
ax.set_xlim(0.26, 0.80); ax.set_xlabel("Tamil test macro F1")
for s in ("top","right","left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_title("No intervention on Tamil exceeds the measured seed noise")

h=[plt.Line2D([],[],marker="o",ls="",ms=9,color=S1,label="Fine-tuned model"),
   plt.Line2D([],[],marker="o",ls="",ms=9,color=S2,label="Control"),
   plt.Line2D([],[],marker="o",ls="",ms=9,markerfacecolor=SURFACE,
              markeredgecolor=INK2,markeredgewidth=2,color=SURFACE,
              label="Single seed (whisker = ±½ seed spread)"),
   plt.Line2D([],[],marker="o",ls="",ms=9,color=INK2,
              label="3-seed mean (whisker = ±1 sd)")]
ax.legend(handles=h, frameon=False, fontsize=9.5, labelcolor=INK2, ncol=2,
          loc="upper center", bbox_to_anchor=(0.5,-0.14))
fig.text(0.012,0.02,"Shaded band spans one seed spread (0.0342) below the best result: every point inside it is within noise of the best.\n"
         "Filled markers are means over three seeds. Open markers are single runs at seed 42; their whisker shows the\n"
         "seed spread measured for Tamil, not that run's own variance. Transformer scores additionally carry an epoch-selection\n"
         "effect on the dev set, which the controls do not.", fontsize=8.4, color=INK2, linespacing=1.5)
fig.subplots_adjust(left=0.30, right=0.97, top=0.90, bottom=0.30)
fig.savefig("figs/tamil_plateau.png", dpi=200)
print("wrote figs/tamil_plateau.png")
