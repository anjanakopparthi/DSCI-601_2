# Run queue — 6 December

Two notebooks, both using the corrected recipe: **budget 12 epochs, patience 3
on dev macro F1, best epoch restored.** Every run prints how many epochs it
actually used, so a plateau is distinguishable from a truncation.

Paste the printed JSON block back into the chat after each job.

---

## The trap to avoid

Your existing silver numbers (0.865 / 0.874 / 0.841) came from a **fixed
4-epoch** recipe. If you add seeds under the new 12/3 recipe and average them
together, you rebuild the exact confound the Demos II correction removed —
half the seeds trained one way, half another.

So the silver row is re-run **at all three seeds**, not two. Seed 42 is
included deliberately. The DAPT notebook's control arm already gives you one
of those nine cells for free.

The gold-trained transfer-penalty numbers are **not** affected and do not need
re-running: the penalty is one model scored on two test sets, so the budget is
identical on both sides of the subtraction and cancels.

---

## Priority 1 — DAPT on Tamil   ·   ~3 h   ·   account 1

`dapt_tamil_xlmr.ipynb` — run as shipped, no config changes.

Runtime → Run all. If the runtime resets, re-run all cells; finished stages
detect their own output in Drive and skip.

Gives you: perplexity before/after, the **control arm** (stock XLM-R, new
recipe) and the **DAPT arm**, and the difference between them. The control arm
doubles as `tamil / silver / seed 42` for priority 3.

> If the corpus auto-detect fails, the assert prints what's actually in your
> Drive folder — set `CORPUS` by hand from that listing and re-run.

---

## Priority 2 — English learning-rate sweep (RQ1)   ·   ~2.5 h   ·   account 2

`finetune_earlystop.ipynb`, `LABELS = "gold"`, `LANG = "english"`,
`MODEL = "xlm-roberta-base"`, `SEED = 42`.

| # | LR | note |
|---|------|------|
| 1 | 1e-5 | |
| 2 | 2e-5 | |
| 3 | 3e-5 | this is the rate that collapsed on Tamil — if dev F1 sits at ≈0.363 it will now stop by epoch 4 instead of burning the budget |

Then the **winning** rate at `SEED = 1234` and `SEED = 2026` (~1.5 h, any free
account). That removes the dagger from the D1 table and completes the protocol
across all three languages.

---

## Priority 3 — Silver row at the new recipe (RQ4)   ·   ~6 h spread   ·   accounts 3–5

`finetune_earlystop.ipynb`, `LABELS = "silver"`,
`MODEL = "xlm-roberta-base"`, `LR = 2e-5`.

| account | language | seeds |
|---|---|---|
| 3 | malayalam | 42, 1234, 2026 |
| 4 | english   | 42, 1234, 2026 |
| 5 | tamil     | 1234, 2026 — **42 comes from the DAPT control arm** |

Gives 0.841 and the XLM-R choice a real interval. Right now the Tamil gap
between the two families is 0.028, inside the 0.0342 seed spread.

---

## If the GPU runs out

Drop from the bottom. The order above is the order of how much each buys:

1. **DAPT** — it's the open research question (RQ2) and the only one whose
   result the report cannot currently state at all.
2. **English sweep** — closes a known, named gap in the protocol.
3. **Silver seeds** — improves confidence in numbers you already have.

MuRIL's silver cells stay on the old 4-epoch recipe. That's fine and stated in
the paper: XLM-R is the model carried forward, so it is the one brought up to
protocol.

---

## What to paste back

The last cell of each notebook prints a JSON block. Paste it as-is — it carries
the test macro F1, the best epoch, how many epochs ran, whether early stopping
fired, and the wall-clock. I need `stopped_early` and `epochs_ran` as much as
the score: if a run hit the cap, its number is a floor, not a peak, and the
budget needs raising for that cell.
