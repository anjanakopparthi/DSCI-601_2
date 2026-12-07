"""Shared cell source used by both generated notebooks."""

HEADER_SETUP = r'''
# --- environment -----------------------------------------------------------
import os, sys, json, re, math, random, inspect, shutil, time
from pathlib import Path

from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')

import numpy as np, pandas as pd, torch
import transformers
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          AutoModelForMaskedLM, TrainingArguments, Trainer,
                          DataCollatorWithPadding, DataCollatorForLanguageModeling,
                          EarlyStoppingCallback, set_seed)
from sklearn.metrics import f1_score, classification_report

print("transformers", transformers.__version__, "| torch", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE  <-- switch runtime to GPU")
assert torch.cuda.is_available(), "No GPU. Runtime > Change runtime type > T4 GPU."
'''

ARGS_HELPER = r'''
# --- version-safe TrainingArguments ----------------------------------------
# transformers 5.x dropped warmup_ratio and renamed evaluation_strategy ->
# eval_strategy. Anything unsupported is reported and dropped rather than
# raising forty minutes into a run.
_SUPPORTED = set(inspect.signature(TrainingArguments.__init__).parameters)

def make_args(**want):
    if "eval_strategy" in want and "eval_strategy" not in _SUPPORTED:
        want["evaluation_strategy"] = want.pop("eval_strategy")
    dropped = {k: v for k, v in want.items() if k not in _SUPPORTED}
    if dropped:
        print("  DROPPED (unsupported in this version):", dropped)
    return TrainingArguments(**{k: v for k, v in want.items() if k in _SUPPORTED})

def _logits(x):
    """Trainer hands back a tuple when the model returns more than logits."""
    return x[0] if isinstance(x, (tuple, list)) else x

def macro_f1_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(_logits(logits), axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
            "hope_f1":  f1_score(labels, preds, average=None, zero_division=0,
                                 labels=[1])[0]}

def norm_text(s):
    """Normalisation used for contamination matching."""
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return s
'''

FINETUNE_FN = r'''
# --- one fine-tuning run, with dev-based early stopping ---------------------
class WeightedTrainer(Trainer):
    """Class-weighted cross-entropy; HopeEDI is heavily imbalanced."""
    def __init__(self, class_weights=None, **kw):
        super().__init__(**kw)
        self.class_weights = class_weights
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            out.logits, labels,
            weight=self.class_weights.to(out.logits.device)
                   if self.class_weights is not None else None)
        return (loss, out) if return_outputs else loss


def finetune(model_path, tok_path, train_df, dev_df, test_df, *,
             lr, seed, out_dir, budget=BUDGET, patience=PATIENCE, tag=""):
    """Train until dev macro F1 stops improving, restore the best epoch,
    then score the held-out test set once."""
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(tok_path)

    def enc(df):
        d = tok(list(df.text.astype(str)), truncation=True, max_length=MAX_LEN)
        d = [{k: d[k][i] for k in d} | {"labels": int(df.label.iloc[i])}
             for i in range(len(df))]
        return d

    tr, dv, te = enc(train_df), enc(dev_df), enc(test_df)

    counts = train_df.label.value_counts().sort_index().values
    weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float)
    print(f"  class counts {counts.tolist()} -> weights {weights.tolist()}")

    steps_per_epoch = math.ceil(len(tr) / BATCH)
    warmup = max(1, int(0.10 * steps_per_epoch * budget))

    args = make_args(
        output_dir=out_dir, overwrite_output_dir=True,
        num_train_epochs=budget, learning_rate=lr,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=64,
        weight_decay=0.01, warmup_steps=warmup, lr_scheduler_type="linear",
        eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=patience + 2,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="epoch", fp16=True, seed=seed, report_to="none",
        disable_tqdm=False,
    )

    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)
    trainer = WeightedTrainer(
        class_weights=weights, model=model, args=args,
        train_dataset=tr, eval_dataset=dv,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=macro_f1_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    t0 = time.time()
    trainer.train()
    mins = (time.time() - t0) / 60

    # which epoch actually won, and did stopping fire before the cap?
    dev_hist = [(h["epoch"], h["eval_macro_f1"])
                for h in trainer.state.log_history if "eval_macro_f1" in h]
    best_epoch, best_dev = max(dev_hist, key=lambda x: x[1])
    ran = len(dev_hist)
    stopped_early = ran < budget

    test = trainer.evaluate(te, metric_key_prefix="test")
    preds = np.argmax(_logits(trainer.predict(te).predictions), axis=-1)

    print(f"\n  [{tag}] lr={lr} seed={seed}")
    print(f"  ran {ran}/{budget} epochs in {mins:.1f} min | "
          f"early stop {'FIRED' if stopped_early else 'did NOT fire (hit cap)'}")
    print(f"  best epoch {best_epoch:.0f}  dev macro F1 {best_dev:.4f}")
    print(f"  TEST macro F1 {test['test_macro_f1']:.4f}   hope F1 {test['test_hope_f1']:.4f}")
    print(classification_report(test_df.label, preds, digits=4, zero_division=0))

    if abs(test["test_macro_f1"] - 0.3628) < 0.01:
        print("  *** WARNING: looks like a degenerate collapse "
              "(constant prediction). Report it, don't silently retry. ***")

    return {"tag": tag, "lr": lr, "seed": seed, "budget": budget,
            "patience": patience, "epochs_ran": ran, "stopped_early": stopped_early,
            "best_epoch": best_epoch, "dev_macro_f1": best_dev,
            "test_macro_f1": test["test_macro_f1"], "test_hope_f1": test["test_hope_f1"],
            "minutes": round(mins, 1),
            "dev_curve": [[float(e), float(v)] for e, v in dev_hist]}
'''
