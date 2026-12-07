import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import HEADER_SETUP, ARGS_HELPER, FINETUNE_FN

OUT = pathlib.Path("/home/claude/runs")

def md(s):   return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                     "outputs": [], "source": s.strip("\n").splitlines(True)}

def nb(cells):
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU",
                         "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}}}

# ===========================================================================
# A.  DAPT on Tamil, with a matched-recipe control arm
# ===========================================================================
A_CONFIG = r'''
# ============================ CONFIG =======================================
LANG      = "tamil"
BASE_MODEL = "xlm-roberta-base"

DRIVE     = "/content/drive/MyDrive/hope_speech"
SILVER_DIR = f"{DRIVE}/processed_silver"
WORK      = f"{DRIVE}/dapt_tamil"          # all checkpoints live in Drive
                                           # so a runtime reset costs nothing

# Training recipe -- applied IDENTICALLY to both arms.
BUDGET    = 12       # max epochs
PATIENCE  = 3        # stop after 3 epochs with no dev macro F1 improvement
MAX_LEN   = 128
BATCH     = 16
LR        = 2e-5
SEED      = 42

# MLM (domain-adaptive pretraining) stage
MLM_EPOCHS = 3
MLM_PROB   = 0.15

# The number to beat, from the fixed-4-epoch silver run reported at Standup III.
# NOTE: that run used a different recipe, so the honest comparison is the
# CONTROL arm below, not this number. Both are reported.
BASELINE_FIXED4 = 0.841
# ===========================================================================
'''

A_DATA = r'''
# --- load the silver splits ------------------------------------------------
need = [f"{SILVER_DIR}/{LANG}_{s}_silver.csv" for s in ("train", "dev", "test")]
missing = [p for p in need if not os.path.exists(p)]
assert not missing, (
    "Missing silver splits:\n  " + "\n  ".join(missing) +
    f"\n\nWhat IS in {SILVER_DIR}:\n  " +
    "\n  ".join(sorted(os.listdir(SILVER_DIR))[:40] if os.path.isdir(SILVER_DIR)
                else ["<folder does not exist>"]))

train = pd.read_csv(need[0]); dev = pd.read_csv(need[1]); test = pd.read_csv(need[2])
for d in (train, dev, test):
    assert {"text", "label"} <= set(d.columns), f"columns are {list(d.columns)}"
print(f"silver splits  train {len(train)}  dev {len(dev)}  test {len(test)}")
print("label balance (train):", train.label.value_counts().to_dict())

# --- find the collected Tamil corpus for the MLM stage ---------------------
import glob
CORPUS = None
for pat in (f"{DRIVE}/{LANG}_corpus*.csv", f"{DRIVE}/{LANG}_collected*.csv",
            f"{DRIVE}/collected/{LANG}*.csv", f"{DRIVE}/collected*{LANG}*.csv",
            f"{DRIVE}/**/*{LANG}*corpus*.csv", f"{DRIVE}/**/*{LANG}*collect*.csv"):
    hits = sorted(glob.glob(pat, recursive=True))
    if hits:
        CORPUS = hits[0]; break
assert CORPUS, (
    "Couldn't find the collected Tamil corpus automatically.\n"
    "Set CORPUS = '/content/drive/MyDrive/hope_speech/<your file>.csv' by hand.\n"
    f"Top level of {DRIVE}:\n  " + "\n  ".join(sorted(os.listdir(DRIVE))[:40]))
print("MLM corpus file:", CORPUS)

corpus = pd.read_csv(CORPUS)
textcol = "text" if "text" in corpus.columns else corpus.columns[0]
corpus = corpus.rename(columns={textcol: "text"})[["text"]].dropna()
before = len(corpus)

# --- contamination control -------------------------------------------------
# Nothing the model is later evaluated on may appear in the pretraining text.
held_out = set(dev.text.map(norm_text)) | set(test.text.map(norm_text))
corpus["_n"] = corpus.text.map(norm_text)
corpus = corpus[~corpus._n.isin(held_out)].drop(columns="_n")
corpus = corpus[corpus.text.str.len() > 10].drop_duplicates("text").reset_index(drop=True)

print(f"MLM corpus  {before} rows -> {len(corpus)} after removing "
      f"{before - len(corpus)} contaminated / short / duplicate rows")
assert len(corpus) > 500, "MLM corpus is too small to be worth a pretraining stage."
'''

A_MLM = r'''
# ========================= STAGE A: domain-adaptive pretraining ============
# Continued masked-language-model training of xlm-roberta-base on the
# collected Tamil text. No labels are involved at this stage.
DAPT_DIR = f"{WORK}/dapt_model"

if os.path.exists(f"{DAPT_DIR}/config.json"):
    print("Stage A already done, reusing", DAPT_DIR, "(delete the folder to redo)")
else:
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    mlm_model = AutoModelForMaskedLM.from_pretrained(BASE_MODEL)

    enc = tok(list(corpus.text.astype(str)), truncation=True, max_length=MAX_LEN)
    mlm_ds = [{k: enc[k][i] for k in enc} for i in range(len(corpus))]

    # hold out a random 5% of the corpus purely to report perplexity
    rng = random.Random(SEED); rng.shuffle(mlm_ds)
    cut = max(1, int(0.05 * len(mlm_ds)))
    mlm_eval, mlm_train = mlm_ds[:cut], mlm_ds[cut:]

    steps = math.ceil(len(mlm_train) / BATCH)
    args = make_args(
        output_dir=f"{WORK}/mlm_ckpt", overwrite_output_dir=True,
        num_train_epochs=MLM_EPOCHS, learning_rate=5e-5,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=8,
        prediction_loss_only=True,   # perplexity needs eval_loss only; materialising
                                     # [batch x 128 x 250002] logits OOMs a T4
        weight_decay=0.01, warmup_steps=max(1, int(0.1 * steps * MLM_EPOCHS)),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        logging_strategy="epoch", fp16=True, seed=SEED, report_to="none")

    tr = Trainer(model=mlm_model, args=args,
                 train_dataset=mlm_train, eval_dataset=mlm_eval,
                 data_collator=DataCollatorForLanguageModeling(tok, mlm_probability=MLM_PROB))

    before_ppl = math.exp(tr.evaluate()["eval_loss"])
    print(f"perplexity before DAPT: {before_ppl:.2f}")
    tr.train()
    after_ppl = math.exp(tr.evaluate()["eval_loss"])
    print(f"perplexity after  DAPT: {after_ppl:.2f}   "
          f"({100*(1-after_ppl/before_ppl):.1f}% reduction)")

    os.makedirs(DAPT_DIR, exist_ok=True)
    tr.save_model(DAPT_DIR); tok.save_pretrained(DAPT_DIR)
    json.dump({"ppl_before": before_ppl, "ppl_after": after_ppl,
               "corpus_rows": len(corpus), "mlm_epochs": MLM_EPOCHS},
              open(f"{WORK}/mlm_stats.json", "w"), indent=2)
    print("saved adapted model ->", DAPT_DIR)
'''

A_ARMS = r'''
# ================= STAGE B: the two arms, identical recipe =================
# Both arms get the same budget, patience, learning rate and seed. The ONLY
# difference is the starting checkpoint. Comparing the DAPT arm against the
# old fixed-4-epoch 0.841 would confound domain adaptation with the change
# of recipe -- the same mistake the Demos II cross-evaluation made.
os.makedirs(WORK, exist_ok=True)
results = {}
res_path = f"{WORK}/dapt_results.json"
if os.path.exists(res_path):
    results = json.load(open(res_path))
    print("resuming; already have:", list(results))

for tag, path in [("control_stock", BASE_MODEL), ("dapt", DAPT_DIR)]:
    if tag in results:
        print(f"-- {tag} already done, skipping"); continue
    print(f"\n{'='*70}\n  ARM: {tag}\n{'='*70}")
    results[tag] = finetune(path, path if tag == "dapt" else BASE_MODEL,
                            train, dev, test, lr=LR, seed=SEED,
                            out_dir=f"{WORK}/ft_{tag}", tag=tag)
    json.dump(results, open(res_path, "w"), indent=2)
    print("saved ->", res_path)
'''

A_REPORT = r'''
# ============================== RESULT =====================================
c, d = results["control_stock"], results["dapt"]
delta = d["test_macro_f1"] - c["test_macro_f1"]
SEED_SPREAD = 0.0342   # Tamil seed spread measured in D1

print("="*70)
print(f"  Tamil, XLM-R, silver train -> silver test")
print(f"  recipe: budget {BUDGET}, patience {PATIENCE}, lr {LR}, seed {SEED}")
print("="*70)
print(f"  control (stock xlm-roberta-base) : {c['test_macro_f1']:.4f}"
      f"   [best epoch {c['best_epoch']:.0f}, ran {c['epochs_ran']}]")
print(f"  DAPT (adapted on Tamil corpus)   : {d['test_macro_f1']:.4f}"
      f"   [best epoch {d['best_epoch']:.0f}, ran {d['epochs_ran']}]")
print(f"  DAPT effect                      : {delta:+.4f}")
print(f"  seed spread from D1              : {SEED_SPREAD:.4f}")
print()
if abs(delta) < SEED_SPREAD:
    print("  -> INSIDE the seed spread. This is a null result: domain adaptation")
    print("     did not move macro F1 by more than run-to-run noise.")
else:
    print(f"  -> OUTSIDE the seed spread ({'gain' if delta>0 else 'loss'}).")
print()
print(f"  for reference, the old fixed-4-epoch run scored {BASELINE_FIXED4:.3f};")
print( "  it used a different recipe, so compare the two arms above, not this.")
print("="*70)
print("\nPASTE THIS BACK INTO THE CHAT:\n")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "dev_curve"}
                  for k, v in results.items()}, indent=2))
'''

A = nb([
    md("""
# DAPT on Tamil — XLM-R, with a matched-recipe control

**What this does.** Continues masked-language-model pretraining of
`xlm-roberta-base` on the collected Tamil corpus, then fine-tunes on the Tamil
silver set — **twice**: once from the stock checkpoint and once from the
adapted one, under one identical recipe.

**Why two arms.** The 0.841 you are trying to beat came from a fixed 4-epoch
run. If you train the DAPT model with dev-based early stopping and compare it
to 0.841, you cannot tell domain adaptation apart from the change of recipe —
exactly the confound that broke the Demos II cross-evaluation. The control arm
removes it.

**Early stopping.** Budget 12 epochs, patience 3 on dev macro F1, best epoch
restored. Unlike the sweep's budget 8 / patience 5 — where only a run peaking
by epoch 3 could ever stop — anything peaking by epoch 9 can stop here.

**Runtime** roughly 2.5–3 h on a T4. Everything checkpoints to Drive, so a
runtime reset loses nothing: just re-run the cells and finished stages skip.

Run the cells in order. The last cell prints a block to paste back.
"""),
    code(A_CONFIG), code(HEADER_SETUP), code(ARGS_HELPER),
    code(A_DATA), code(FINETUNE_FN), code(A_MLM), code(A_ARMS), code(A_REPORT),
])

# ===========================================================================
# B.  Parameterised fine-tune: English sweep + silver seed replication
# ===========================================================================
B_CONFIG = r'''
# ============================ SET THESE ====================================
# One job per run. Change these four lines, Runtime > Run all, paste the
# result back. Different Colab accounts can run different jobs at once.

LANG   = "english"     # "malayalam" | "english" | "tamil"
LABELS = "gold"        # "gold"  -> learning-rate sweep (RQ1)
                       # "silver"-> seed replication on the silver row (RQ4)
LR     = 2e-5          # 1e-5 | 2e-5 | 3e-5
SEED   = 42            # 42 | 1234 | 2026

MODEL  = "xlm-roberta-base"     # or "google/muril-base-cased"

DRIVE  = "/content/drive/MyDrive/hope_speech"
GOLD_DIR   = f"{DRIVE}/processed"
SILVER_DIR = f"{DRIVE}/processed_silver"
WORK   = f"{DRIVE}/earlystop_runs"

BUDGET   = 12     # max epochs
PATIENCE = 3      # epochs without dev improvement before stopping
MAX_LEN  = 128
BATCH    = 16
# ===========================================================================
JOB = f"{LANG}_{LABELS}_{MODEL.split('/')[-1]}_lr{LR:g}_seed{SEED}"
print("JOB:", JOB)
'''

B_DATA = r'''
# --- load the right splits -------------------------------------------------
if LABELS == "silver":
    paths = [f"{SILVER_DIR}/{LANG}_{s}_silver.csv" for s in ("train","dev","test")]
else:
    paths = [f"{GOLD_DIR}/{LANG}_{s}_processed.csv" for s in ("train","dev","test")]

missing = [p for p in paths if not os.path.exists(p)]
if missing:
    folder = SILVER_DIR if LABELS == "silver" else GOLD_DIR
    listing = sorted(os.listdir(folder)) if os.path.isdir(folder) else ["<no such folder>"]
    raise AssertionError("Missing splits:\n  " + "\n  ".join(missing) +
                         f"\n\nWhat IS in {folder}:\n  " + "\n  ".join(listing[:40]))

train = pd.read_csv(paths[0]); dev = pd.read_csv(paths[1]); test = pd.read_csv(paths[2])
for d in (train, dev, test):
    assert {"text","label"} <= set(d.columns), f"columns are {list(d.columns)}"
print(f"{LANG} / {LABELS}:  train {len(train)}  dev {len(dev)}  test {len(test)}")
print("label balance (train):", train.label.value_counts().to_dict())
'''

B_RUN = r'''
# ------------------------------- run --------------------------------------
os.makedirs(WORK, exist_ok=True)
res = finetune(MODEL, MODEL, train, dev, test,
               lr=LR, seed=SEED, out_dir=f"{WORK}/{JOB}", tag=JOB)

out = f"{WORK}/{JOB}.json"
json.dump(res, open(out, "w"), indent=2)
print("\nsaved ->", out)

print("\nPASTE THIS BACK INTO THE CHAT:\n")
print(json.dumps({k: v for k, v in res.items() if k != "dev_curve"}, indent=2))

print("\ndev curve (epoch, macro F1):")
for e, v in res["dev_curve"]:
    print(f"  {e:5.0f}  {v:.4f}")
'''

B = nb([
    md("""
# Fine-tune with dev-based early stopping — one job per run

Set the four lines in the first cell, then **Runtime → Run all**. Paste the
printed block back into the chat.

**Two kinds of job.**

- `LABELS = "gold"` — the **English learning-rate sweep** (RQ1). English is the
  only language whose rate was never chosen on dev. Run `LR` 1e-5, 2e-5, 3e-5
  at `SEED = 42`, then re-run the winner at seeds 1234 and 2026.
- `LABELS = "silver"` — **seed replication on the silver row** (RQ4). Every
  silver-trained cell is currently a single run. Re-run each language at seeds
  1234 and 2026 to put an interval on 0.841 and on the choice of XLM-R.

**Early stopping.** Budget 12, patience 3 on dev macro F1, best epoch restored.
The run reports how many epochs it used and whether stopping fired or it hit
the cap — if it hits the cap, the budget was too small and the number is a
floor, not a peak.

A collapsed run (constant prediction, macro F1 ≈ 0.363) now stops after about
4 epochs instead of burning the whole budget. Report it; don't quietly retry
at another rate.

**Runtime** roughly 30–60 min per job on a T4.
"""),
    code(B_CONFIG), code(HEADER_SETUP), code(ARGS_HELPER),
    code(B_DATA), code(FINETUNE_FN), code(B_RUN),
])

for name, doc in [("dapt_tamil_xlmr.ipynb", A), ("finetune_earlystop.ipynb", B)]:
    p = OUT / name
    p.write_text(json.dumps(doc, indent=1))
    print("wrote", p, len(json.dumps(doc)) // 1024, "KB")
