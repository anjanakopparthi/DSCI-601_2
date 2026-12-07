import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

SURFACE,INK,INK2,GRID = "#fcfcfb","#0b0b0b","#52514e","#dedcd6"
NEG,POS,BAND = "#2a78d6","#eb6834","#e9e7e1"
plt.rcParams.update({"figure.facecolor":SURFACE,"axes.facecolor":SURFACE,
 "font.family":"DejaVu Sans","font.size":9.0,"axes.edgecolor":GRID,
 "axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
 "axes.titlecolor":INK,"axes.titleweight":"bold","axes.titlesize":9.6,
 "axes.titlelocation":"left","axes.titlepad":10})

SEED_SPREAD = 0.0342
ROWS = [  # label, mean, sd
 ("Malayalam — MuRIL\n(2 seeds)",  -0.1976, 0.0038),
 ("English — MuRIL\n(1 seed)",     -0.2265, 0.0000),
 ("Tamil — MuRIL\n(3 seeds)",       0.0818, 0.0164),
 ("Tamil — XLM-R\n(3 seeds)",       0.1010, 0.0025),
]
y = np.arange(len(ROWS))
fig, ax = plt.subplots(figsize=(4.6,3.35))

ax.axvspan(-SEED_SPREAD, SEED_SPREAD, color=BAND, zorder=0)
ax.axvline(0, color=INK2, lw=1.2, zorder=2)

for i_,(lab,m,sd) in enumerate(ROWS):
    c = POS if m > 0 else NEG
    ax.barh(i_, m, 0.5, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
    if sd > 0:
        ax.errorbar(m, i_, xerr=sd, fmt="none", ecolor=INK2, elinewidth=1.4,
                    capsize=4, zorder=4)
    txt = f"{m:+.3f} \u00b1 {sd:.3f}" if sd > 0 else f"{m:+.3f}"
    if m > 0:
        ax.text(m+sd+0.012, i_, txt, va="center",
                ha="left", fontsize=8.0, color=INK, fontweight="bold")
    else:
        ax.text(m/2, i_, txt, va="center",
                ha="center", fontsize=8.0, color="white", fontweight="bold")

ax.set_yticks(y); ax.set_yticklabels([r[0] for r in ROWS])
ax.set_xlim(-0.255, 0.305)
ax.invert_yaxis()
ax.set_xlabel("Transfer penalty  (silver test − gold test, macro F1)")
ax.set_title("Tamil prefers the other label standard")
ax.grid(axis="x", color=GRID, lw=0.7, alpha=.7); ax.set_axisbelow(True)
for s in ("top","right","left"): ax.spines[s].set_visible(False)

fig.text(0.012,0.015, "Shaded band: seed spread measured in D1 (\u00b10.0342).\n"
         "English ran at one seed, so it carries no interval.",
         fontsize=7.0, color=INK2)
fig.tight_layout(rect=[0,0.115,1,1])
fig.savefig("figs/transfer_penalty.png", dpi=260)
print("ok")
