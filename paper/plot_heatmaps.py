import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE,INK,INK2,GRID="#fcfcfb","#0b0b0b","#52514e","#dedcd6"
RED="#b3432f"
plt.rcParams.update({"figure.facecolor":SURFACE,"axes.facecolor":SURFACE,
 "font.family":"DejaVu Sans","font.size":10})
cmap = LinearSegmentedColormap.from_list("blues",
        ["#eaf1fa","#cfe0f4","#9dc0e8","#5b92d4","#2a5fa5","#1b3f72"])

# rows: gold-trained, silver-trained | cols: gold test, silver test
PANELS = [
 ("Malayalam", [[0.811,0.613],[0.689,0.808]], -0.198, False),
 ("English",   [[0.757,0.531],[0.588,0.855]], -0.227, False),
 ("Tamil",     [[0.633,0.715],[0.562,0.813]], +0.082, True ),
]

fig,axes = plt.subplots(1,3,figsize=(9.6,3.5))
for ax,(name,M,pen,hot) in zip(axes,PANELS):
    col = RED if hot else INK
    if M is None:
        ax.text(0.5,0.52,"not run",ha="center",va="center",fontsize=12,color=INK2)
        ax.text(0.5,0.40,"no gold-trained MuRIL\nand no dev-selected rate",
                ha="center",va="center",fontsize=8.2,color=INK2)
        ax.set_title(f"{name}\n", fontsize=11.5, fontweight="bold", color=INK2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color(GRID)
        continue
    A=np.array(M)
    ax.imshow(A,cmap=cmap,vmin=0.52,vmax=0.88,aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{A[i,j]:.3f}",ha="center",va="center",fontsize=13,
                    fontweight="bold", color="white" if A[i,j]>0.70 else INK)
    ax.set_title(f"{name}\ntransfer penalty {pen:+.3f}", fontsize=11.5,
                 fontweight="bold", color=col)
    ax.set_xticks([0,1]); ax.set_xticklabels(["gold\ntest","silver\ntest"],fontsize=9.5)
    ax.set_yticks([0,1]); ax.set_yticklabels(["gold-\ntrained","silver-\ntrained"],fontsize=9.5)
    ax.set_xticks(np.arange(-.5,2,1),minor=True); ax.set_yticks(np.arange(-.5,2,1),minor=True)
    ax.grid(which="minor",color=SURFACE,lw=3); ax.tick_params(which="minor",length=0)
    for s in ax.spines.values(): s.set_visible(False)

fig.suptitle("MuRIL reproduces the Tamil inversion: a gold-trained model scores higher on the other standard",
             x=0.012, y=0.985, ha="left", fontsize=11.8, fontweight="bold", color=INK)
fig.text(0.012,0.028,
 "MuRIL, test macro F1. Transfer penalty = (gold-trained on silver test) − (gold-trained on gold test). Gold-trained cells are means over three seeds\n"
 "for Tamil and two for Malayalam (one collapsed); silver-trained cells are single runs. Columns are different test sets, so the claim is between languages.",
 fontsize=8.0,color=INK2)
fig.tight_layout(rect=[0,0.10,1,0.93])
fig.savefig("figs/heatmaps_muril.png", dpi=220)
print("ok")
