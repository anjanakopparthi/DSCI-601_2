import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

SURFACE,INK,INK2,GRID = "#fcfcfb","#0b0b0b","#52514e","#dedcd6"
HUMAN,GEM,GPT = "#52514e","#2a78d6","#eb6834"
plt.rcParams.update({"figure.facecolor":SURFACE,"axes.facecolor":SURFACE,
 "font.family":"DejaVu Sans","font.size":10.5,"axes.edgecolor":GRID,
 "axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
 "axes.titlecolor":INK,"axes.titleweight":"bold","axes.titlesize":11.5,
 "axes.titlelocation":"left","axes.titlepad":9})

LANGS = ["Malayalam","English","Tamil"]
GOLD = {"Human (via translation)":[0.438,0.380,0.062],
        "Gemini":                 [0.710,0.400,0.090],
        "ChatGPT":                [0.748,0.473,0.184]}
COL  = [HUMAN,GEM,GPT]
PAIR = [0.848,0.833,0.847]          # ChatGPT vs Gemini

fig,(axL,axR) = plt.subplots(1,2,figsize=(10.2,4.1),
                             gridspec_kw={"width_ratios":[1.75,1]})

x = np.arange(3); w = 0.26
for i,(name,vals) in enumerate(GOLD.items()):
    off = (i-1)*w
    b = axL.bar(x+off, vals, w*0.92, color=COL[i], label=name,
                edgecolor=SURFACE, linewidth=2)
    for xi,v in zip(x+off,vals):
        axL.text(xi, v+0.018, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=8.5, color=INK2)
axL.set_xticks(x); axL.set_xticklabels(LANGS)
axL.set_ylim(0,0.88); axL.set_ylabel("Cohen's $\\kappa$ with HopeEDI labels")
axL.set_title("Every reader agrees least with Tamil")
axL.axhline(0,color=GRID,lw=1)
axL.grid(axis="y",color=GRID,lw=0.7,alpha=.7); axL.set_axisbelow(True)
for s in ("top","right"): axL.spines[s].set_visible(False)
axL.legend(frameon=False, fontsize=9, loc="upper right")

axR.bar(x, PAIR, 0.5, color="#1b7a4b", edgecolor=SURFACE, linewidth=2)
for xi,v in zip(x,PAIR):
    axR.text(xi, v+0.018, f"{v:.3f}", ha="center", va="bottom",
             fontsize=8.5, color=INK2)
axR.set_xticks(x); axR.set_xticklabels(LANGS)
axR.set_ylim(0,0.88); axR.set_title("but they agree with each other")
axR.set_ylabel("$\\kappa$, ChatGPT vs Gemini")
axR.grid(axis="y",color=GRID,lw=0.7,alpha=.7); axR.set_axisbelow(True)
for s in ("top","right"): axR.spines[s].set_visible(False)

fig.text(0.012,0.025,
 "Two vendors read the same blind sheets under one written guideline. Agreement between them is flat across languages ("
 "$\\kappa\\approx0.84$, 92%);\nagreement with HopeEDI collapses only on Tamil. Tamil is not harder to read — its labels are harder to recover.",
 fontsize=8.2, color=INK2)
fig.tight_layout(rect=[0,0.085,1,1])
fig.savefig("figs/three_readers.png", dpi=200)
print("ok")
