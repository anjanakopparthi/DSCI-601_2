import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SURFACE,INK,INK2,GRID = "#fcfcfb","#0b0b0b","#52514e","#b9b6af"
TEAL,GOLD = "#0d6e7d","#9c6b10"
plt.rcParams.update({"font.family":"DejaVu Sans"})

fig, ax = plt.subplots(figsize=(7.2,3.25))
ax.set_xlim(0,100); ax.set_ylim(0,70); ax.axis("off")
fig.patch.set_facecolor(SURFACE)

TH, AH, PAD = 5.4, 4.0, 2.4
def box(cx, ytop, w, title, attrs, accent=TEAL, fill="#eaf3f5"):
    h = TH + AH*len(attrs) + PAD
    x, y = cx-w/2, ytop-h
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=0.9",
                 lw=1.2, edgecolor=accent, facecolor=fill, zorder=3))
    ax.text(cx, ytop-TH+1.2, title, ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=accent, zorder=4)
    for i,a in enumerate(attrs):
        ax.text(x+2.0, ytop-TH-AH*i-1.4, a, ha="left", va="center",
                fontsize=6.1, color=INK2, zorder=4)
    return dict(cx=cx, top=ytop, bot=y, l=x, r=x+w)

def hl(a,b,yc,label,ma,mb):
    ax.plot([a["r"],b["l"]],[yc,yc], color=GRID, lw=1.0, zorder=2)
    ax.text((a["r"]+b["l"])/2, yc+1.1, label, ha="center", va="bottom",
            fontsize=6.0, style="italic", color=TEAL, zorder=5,
            bbox=dict(fc=SURFACE, ec="none", pad=0.5))
    ax.text(a["r"]+1.6, yc-2.4, ma, fontsize=6.0, ha="center", color=INK2, zorder=5)
    ax.text(b["l"]-1.6, yc-2.4, mb, fontsize=6.0, ha="center", color=INK2, zorder=5)

def vl(a,b,label,ma,mb,bold=False):
    x = a["cx"]
    ax.plot([x,x],[a["bot"],b["top"]], color=INK if bold else GRID,
            lw=2.0 if bold else 1.0, zorder=2)
    ax.text(x+1.8, (a["bot"]+b["top"])/2, label, ha="left", va="center",
            fontsize=6.0, style="italic", color=TEAL, zorder=5,
            bbox=dict(fc=SURFACE, ec="none", pad=0.5))
    fw = "bold" if bold else "normal"
    ax.text(x-2.6, a["bot"]-2.2, ma, fontsize=6.0, ha="center", color=INK if bold else INK2, fontweight=fw, zorder=5)
    ax.text(x-2.6, b["top"]+2.2, mb, fontsize=6.0, ha="center", color=INK if bold else INK2, fontweight=fw, zorder=5)

lang = box(11, 68, 19, "Language", ["code: str","script: enum"])
corp = box(36, 68, 21, "Corpus",   ["standard: gold|silver","source: str"])
spl  = box(60, 68, 17, "Split",    ["name: train|dev|test"])
comm = box(87, 68, 19, "Comment",  ["text: str","script: enum"])

prof = box(11, 44, 21, "DomainProfile", ["edi_rate: float","top_tokens: list"],
           accent=GOLD, fill="#fbf2de")
anno = box(46, 44, 26, "Annotator", ["kind: human|llm|dataset","is_blind: bool",
                                     "guideline_ref: str"])
labl = box(87, 44, 19, "Label", ["value: hope|non_hope","standard: str"])

arow = box(46, 18, 26, "AuditRow", ["cell: agree|disagree"], accent=GOLD, fill="#fbf2de")
verd = box(87, 18, 23, "Verdict", ["gold_error|guideline|ambiguous"],
           accent=GOLD, fill="#fbf2de")

hl(lang, corp, 61.5, "has", "1", "1..*")
hl(corp, spl,  61.5, "split into", "1", "3")
hl(spl,  comm, 61.5, "contains", "1", "1..*")
vl(comm, labl, "carries", "1", "1..*", bold=True)
hl(anno, labl, 37.5, "assigns", "1", "1..*")
vl(lang, prof, "profiled by", "1", "1")
vl(anno, arow, "labelled by", "1", "0..*")
hl(arow, verd, 11.5, "adjudicated as", "1", "0..1")

ax.text(50, 69.4, "Gold-outlined entities support the diagnostic phase. The bold link is the change that made every later comparison expressible.",
        ha="center", va="bottom", fontsize=6.4, color=INK2)
fig.tight_layout(pad=0.25)
fig.savefig("figs/domain_model_v2.png", dpi=300)
print("ok")
