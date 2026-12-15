# Multilingual Hope Speech Detection

**Hope speech detection for English, Tamil, and Malayalam — and an investigation of the benchmark's label quality against an LLM-labeled silver standard built from a separately collected corpus**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Binary hope speech classification (`0 = Non_hope_speech`, `1 = Hope_speech`) on
the HopeEDI dataset (LT-EDI shared task), covering native script, romanized,
and code-mixed text. DSCI-601/602 capstone project.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Results](#results)
- [Limitations](#limitations)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [Reproducing the results](#reproducing-the-results)
- [Quick Start — Gold Track](#quick-start--gold-track)
- [Silver Track — Data Collection & LLM Labeling](#silver-track--data-collection--llm-labeling)
- [Transformer Fine-tuning (Colab)](#transformer-fine-tuning-colab)
- [Testing](#testing)
- [Documentation](#documentation)
- [Ethics & Data Notes](#ethics--data-notes)
- [License](#license)
- [Authors](#authors)
- [Citation](#citation)

---

## Project Overview

The project has three phases:

**Phase 1 — Gold pipeline.** A rebuilt binary preprocessing / training /
evaluation pipeline (not-in-language rows removed, transformer-friendly
cleaning, deduplication, 92-test suite), a TF-IDF + Logistic Regression
baseline, then fine-tuned **XLM-R**, **MuRIL**, and **MuRIL + domain-adaptive
pretraining (DAPT)** on 4,894 romanised in-domain Tamil comments collected
via the YouTube Data API.

**Phase 2 — Label-quality investigation.** LLM labeling was validated against
gold *before* use. Agreement with the HopeEDI labels varied substantially across languages —
Malayalam **0.855**, English **0.782** (few-shot), Tamil **0.545** (κ = 0.09) —
and a manual audit of Tamil disagreements found gold `Hope_speech` labels on
insults, jokes, and neutral questions, which suggests a possible explanation
for the performance ceiling every gold-trained model converges to.

**Phase 3 — Silver track.** 46,875 topic-matched YouTube comments collected
via the official Data API (anonymized at collection), filtered per language
(script detection + romanized-Tamil / Manglish lexicons), labeled with the
validated setup (`gemini-3.1-flash-lite` + 30 gold few-shot examples;
**90/100 human-verified accuracy** on an audited random English sample),
split with gold-contamination control, and used to retrain both model
families for a full gold-vs-silver cross-evaluation.

---

## Results

**Gold benchmark (test macro F1):**

| Language  | Baseline | XLM-R                 | MuRIL                 | MuRIL+DAPT            |
|-----------|----------|-----------------------|-----------------------|-----------------------|
| English   | 0.707    | **0.7727 ± 0.0019**   | —                     | —                     |
| Tamil     | 0.630    | 0.6164 ± 0.0184       | 0.6359 ± 0.0008       | **0.6489 ± 0.0021**   |
| Malayalam | 0.763    | **0.8101 ± 0.0085**   | 0.8000 ± 0.0107       | —                     |

Transformer figures are means ± one standard deviation over three seeds at the
dev-selected learning rate. The TF-IDF baseline is deterministic (fixed seed),
so it is reported as a single run.

**Gold-vs-silver cross-evaluation (XLM-R, macro F1; rows = training labels,
columns = evaluation labels):**

| Language  | gold→gold | gold→silver | silver→gold | silver→silver |
|-----------|-----------|-------------|-------------|---------------|
| English   | 0.768     | 0.568       | 0.589       | 0.874         |
| Tamil     | 0.614     | 0.752       | 0.583       | 0.841         |
| Malayalam | 0.777     | 0.682       | 0.714       | 0.865         |

**These four-cell matrices are single runs under the earlier four-epoch
budget**, read from the JSON files in `metrics/`. They are kept here because
they are what the committed artifacts contain. The three-seed figures under
the corrected recipe are in the paper, and the quantity that matters is the
*transfer penalty* — one gold-trained model scored on both test sets, so the
recipe, library version and seed cancel within the subtraction:

| Language  | Model | Transfer penalty |
|-----------|-------|------------------|
| Malayalam | MuRIL | **−0.198 ± 0.004** (loses under the second standard) |
| Tamil     | MuRIL | **+0.082 ± 0.016** (gains) |
| Tamil     | XLM-R | **+0.101 ± 0.002** (gains) |
| English   | XLM-R | negative, single seed, no interval |

Trained and tested on silver under the corrected recipe, XLM-R reaches
0.8679 ± 0.0022 (English), 0.8467 ± 0.0060 (Tamil) and 0.8586 ± 0.0119
(Malayalam).

Key findings:

1. **Tamil is insensitive to the modelling configuration.** Across seven
   approaches, Tamil test macro F1 stays between 0.616 and 0.649 — a range
   comparable to the 0.0342 seed spread measured on a single configuration.
2. **DAPT moves the language model but not the task.** Continued pretraining
   on 4,894 romanised Tamil comments cut masked-LM perplexity by 98.3 %
   (1472.97 → 24.64), yet downstream macro F1 rose only from 0.6359 ± 0.0008
   to 0.6489 ± 0.0021 — a gain of the same order as run-to-run variation.
3. **A blind audit of 205 comments found high disagreement with the gold
   labels**: 52.0 % for Tamil, 31.0 % for English, 28.9 % for Malayalam.
   Human–gold agreement was lowest for Tamil (κ = 0.062), while two
   independent LLM annotators agreed with *each other* at κ ≈ 0.84 in every
   language — the readers are consistent; the reference labels are not.
4. **The Tamil subset is largely off-topic for the benchmark's premise.**
   Lexical profiling of 54,504 comments found EDI vocabulary in only 0.4 % of
   Tamil comments against a 44.4 % Hope rate, versus 15.6 % for English.
5. **Tamil's transfer penalty reverses sign.** A gold-trained Malayalam MuRIL
   *loses* 0.198 ± 0.004 macro F1 under the second label standard — the
   expected cost of switching conventions — but Tamil *gains* (MuRIL
   +0.082 ± 0.016, XLM-R +0.101 ± 0.002). All six Tamil runs are positive.
6. **Under the second standard the cross-language spread nearly vanishes**,
   from 0.194 (0.810 / 0.773 / 0.616) to 0.021 — the size of one language's
   seed noise.
7. **Task-adaptive pretraining does not help either.** Under the second
   label standard, TAPT moved Tamil macro F1 by +0.0050 ± 0.0078 across
   three paired seeds against a matched control — t(2) = 1.11, p = 0.38.
   The effect changes sign between seeds, so this is a null result with a
   bound, not a small gain hidden by noise.
8. **The label-noise ceiling estimate failed, and the failure is
   informative.** Converting the audited noise rates into a performance cap
   put trained models *above* the computed ceiling in four of six
   language–band combinations, which is impossible for a true bound. The
   estimate assumes noise is independent of the text given the class; it is
   not. Training and test labels share annotators and habits, so the noise
   is systematic and learnable, and a model rewarded for reproducing it is
   partly being scored on fidelity to annotation convention.
9. Taken together, annotation practice and corpus composition account for a
   substantial part of the Tamil performance gap. MuRIL's advantage holds on
   Tamil but **not** on Malayalam, where XLM-R scores higher.

Full tables: [`metrics/model_comparison.md`](metrics/model_comparison.md),
[`metrics/cross_evaluation_report.md`](metrics/cross_evaluation_report.md),
audit records: [`metrics/audit_final_tamil.json`](metrics/audit_final_tamil.json), [`metrics/audit_final_english.json`](metrics/audit_final_english.json), [`metrics/audit_final_malayalam.json`](metrics/audit_final_malayalam.json).

---

## Limitations

- The annotation audit relies on a single human annotator, who read Tamil and
  Malayalam through machine translation while both LLM annotators read the
  original script. The human row is therefore not comparable across languages.
- The silver labels are an alternative annotation standard, not independently
  established ground truth.
- The gold and silver corpora differ in topic distribution, class balance and
  comment source, so cross-standard comparisons are not like-for-like.
- Lexical profiling may under-represent EDI expressions written in native
  script, since the lexicons were built from romanised and English forms.
- Most transformer results rest on three seeds, which limits the statistical
  power of the comparisons; confidence intervals are reported for that reason.

---

## Project Structure

```
DSCI-601_2/
├── data/          # Raw HopeEDI CSVs (semicolon format)
├── preprocess/
│   └── preprocess_all.py  # parse, clean, binarize, dedupe
├── training/
│   ├── train_all.py               # gold TF-IDF baseline (+ rules variants)
│   └── train_silver_baseline.py   # silver baseline + 2x2 cross-eval
├── evaluation/
│   ├── evaluate.py                # unified model evaluation
│   ├── predict.py                 # live 0/1 prediction demo
│   ├── compare_models.py          # gold-benchmark model table
│   ├── cross_eval_report.py       # final gold-vs-silver matrices
│   │   # --- diagnostic investigation ---
│   ├── build_audit_sheets.py      # blind, label-stratified audit sheets
│   ├── score_audit.py             # score a filled sheet; kappa vs gold/LLM
│   ├── finalize_audit.py          # fold adjudication verdicts into the rate
│   ├── check_domain.py            # EDI vs tech/news corpus profiling
│   ├── ceiling.py                 # label-noise ceiling estimate
│   └── rebuild_summary.py         # rebuild the sweep summary table
├── data_collection/
│   ├── fetch_comments.py          # YouTube Data API collector (--lang)
│   ├── filter_corpus.py           # language filtering + cleaning
│   ├── llm_label_validate.py      # LLM-vs-gold agreement validation
│   ├── llm_label_corpus.py        # resumable batch labeling
│   └── build_silver_datasets.py   # contamination-controlled splits
├── notebooks/             # Colab: 10 experiment notebooks + 2 demo notebooks
│                          #        (see the Colab notebooks table below)
├── tests/                 # pytest suite (86 pass, 6 skipped)
├── metrics/               # all metrics JSONs, report tables, human audit
├── doc/                   # GENERATED API docs — open doc/index.html
├── docs/source/           # Sphinx source (conf.py, index.rst) for doc/
├── archive/               # previous-semester scripts (reference)
├── config.json            # paths, label maps, hyperparameters, rule patterns
├── requirements.txt
└── README.md
```

Generated data (`processed/`, `processed_silver/`, `models/`,
`data_collection/collected/`) is gitignored and reproducible. Raw API-collected
comments are never committed. API keys live in a local `.env` (gitignored).

---

## Installation

```bash
git clone https://github.com/anjanakopparthi/DSCI-601_2.git
cd DSCI-601_2
pip install -r requirements.txt
```

Key dependencies: `pandas`, `scikit-learn`, `joblib`, `requests`, `pytest`,
`sphinx` (see `requirements.txt`). Transformer training additionally uses
`transformers`, `datasets`, `accelerate` (installed inside the Colab
notebooks).

---

## Dataset

**Source:** [HopeEDI](https://github.com/bharathichezhiyan/HopeEDI)
(Chakravarthi, 2020) — YouTube comments labeled `Hope_speech`,
`Non_hope_speech`, or `not-<language>`. Raw files are included in
`data/`.

**Raw format** (semicolon-delimited single column):
```
text content;Hope_speech;
another text;Non_hope_speech;
```

**Processed format** (binary; not-in-language rows deleted):
```csv
text,label_str,label
"i have hope for tomorrow",Hope_speech,1
"this situation is terrible",Non_hope_speech,0
```

**Split sizes after preprocessing (gold):**

| Language  | Train  | Dev   | Test  | Hope% |
|-----------|--------|-------|-------|-------|
| English   | 21,810 | 2,818 | 2,823 |  8.8% |
| Tamil     | 13,954 | 1,751 | 1,752 | 44.4% |
| Malayalam |  7,661 |   970 |   965 | 21.1% |

Hope% is the positive-class rate over the whole gold corpus (train + dev +
test), which is what `evaluation/check_domain.py` reports and what the paper
cites. Per-split rates differ by a point or two.

**Silver datasets** (LLM-labeled API-collected comments, built by Phase 3):

| Language  | Train  | Dev   | Test  | Hope% |
|-----------|--------|-------|-------|-------|
| English   | 20,949 | 2,619 | 2,619 | 66.7% |
| Tamil     |  9,855 | 1,232 | 1,232 | 64.7% |
| Malayalam |  6,627 |   828 |   829 | 59.8% |

---

## Reproducing the results

Not every artifact is in version control. Raw model weights and the API-collected
corpus are too large for GitHub, and the collected YouTube text is kept out of
the repo deliberately (see *Ethics & Data Notes*). This table says what ships,
what you regenerate, and what it costs.

| Artifact | In repo? | How to obtain | Cost |
|---|---|---|---|
| Gold HopeEDI CSVs | **Yes** — `data/` | — | — |
| Processed gold splits | No (`processed/`) | `python preprocess/preprocess_all.py` | ~1 min |
| Baseline models | No (`models/`) | `python training/train_all.py` | ~3 min |
| Metrics + reports | **Yes** — `metrics/` | regenerated by the above | — |
| Scraped silver corpus | No (`data_collection/collected/`) | `fetch_comments.py` + `filter_corpus.py` | YouTube API key; several days of free-tier quota |
| Silver splits | No (`processed_silver/`) | `llm_label_corpus.py` → `build_silver_datasets.py` | Gemini API key |
| Transformer checkpoints | No | the Colab notebooks in `notebooks/` | GPU; ~1–3 h per model |

**The gold track reproduces end to end from a clean clone with no API keys**:

```bash
pip install -r requirements.txt
python preprocess/preprocess_all.py     # -> processed/
python training/train_all.py            # -> models/, metrics/
python evaluation/evaluate.py           # baseline numbers in the Results table
python -m pytest tests/ -q              # 86 passed, 6 skipped
```

Preprocessing is deterministic and should print exactly the split sizes in the
*Dataset* table above. The silver track additionally needs `YOUTUBE_API_KEY`
and `GEMINI_API_KEY` in a repo-root `.env`; the metric JSONs it produced are
committed under `metrics/`, so the cross-evaluation tables can be re-derived
with `python evaluation/cross_eval_report.py` without re-collecting anything.

---

## Quick Start — Gold Track

All scripts resolve paths relative to the repository root and run from any
working directory:

```bash
python preprocess/preprocess_all.py     # raw CSVs -> processed/
python training/train_all.py            # baselines -> models/, metrics/
python evaluation/evaluate.py           # evaluate saved models (--lang, --split)
python evaluation/predict.py tamil      # live demo (--interactive)
python evaluation/compare_models.py     # benchmark comparison table
```

Runtime: preprocessing ~1 min, baseline training ~3 min, evaluation seconds.

---

## Silver Track — Data Collection & LLM Labeling

Requires `YOUTUBE_API_KEY` and `GEMINI_API_KEY` in a repo-root `.env`
(both free tier).

```bash
# 1. Collect comments (official Data API; quota-aware, resumable)
python data_collection/fetch_comments.py --lang english   # + tamil, malayalam

# 2. Filter to the target language (script + romanized lexicons)
python data_collection/filter_corpus.py --lang english

# 3. Validate the LLM labeler against gold BEFORE trusting it
python data_collection/llm_label_validate.py --lang english --few-shot 30

# 4. Batch-label the corpus (resumable across quota days)
python data_collection/llm_label_corpus.py --lang english

# 5. Build contamination-controlled silver splits
python data_collection/build_silver_datasets.py

# 6. Train + cross-evaluate the silver baseline (2x2 matrix)
python training/train_silver_baseline.py

# 7. Aggregate all matrices into the final report
python evaluation/cross_eval_report.py
```

---

## Transformer Fine-tuning (Colab)

The notebooks in `notebooks/` run on a free Colab T4 GPU. They read
`processed/` and `processed_silver/` from Google Drive at
`MyDrive/hope_speech/` and write models + metrics JSONs back to Drive
(copy the metrics into `metrics/` afterwards):

| Notebook | Purpose | ~Time/lang |
|---|---|---|
| `xlmr_finetune.ipynb` | XLM-R on gold data | 15–45 min |
| `muril_finetune.ipynb` | MuRIL on gold data (Tamil/Malayalam) | 25–40 min |
| `dapt_tamil_xlmr.ipynb` | Tamil domain-adaptive pretraining, with a matched-recipe control arm | 60 min |
| `xlmr_gold_crosseval.ipynb` | XLM-R trained on gold, scored on both standards | 20–50 min |
| `muril_gold_crosseval.ipynb` | MuRIL trained on gold, scored on both standards | 20–50 min |
| `muril_silver_crosseval.ipynb` | MuRIL trained on silver, scored on both standards | 20–50 min |
| `hyperparam_sweep.ipynb` | D1 learning-rate sweep and multi-seed runs | 2–4 h |
| `finetune_earlystop.ipynb` | Fine-tuning with dev-based early stopping (budget 12, patience 3) | 30–60 min |
| `epoch_extension.ipynb` | 16-epoch replication, testing for undertraining | 1–2 h |
| `baselines.ipynb` | Control arms: epoch-0 and frozen-encoder | 10–20 min |
| `Train_DemoModels.ipynb` | Trains the Tamil gold/silver demo checkpoints | 40–70 min |
| `FinalDemo_HopeSpeech.ipynb` | Final demonstration notebook | 5 min |

All use class-weighted loss, fp16, early stopping, and best-epoch selection
by dev macro F1.

---

## Testing

```bash
python preprocess/preprocess_all.py   # tests read processed/, so run this first
python -m pytest tests/ -q            # expect: 86 passed, 6 skipped
```

The 6 skips are the transformer-model tests, which are skipped unless the
fine-tuned checkpoints are present locally (they are too large for GitHub —
see *Reproducing the results* above).

Covers the processed-data contract (strictly binary labels, no
not-in-language rows, no URL/mention artifacts, no duplicates, casing
preserved), training utilities (pipeline construction, rule overrides across
scripts and emoji, metrics), and saved-model integrity (including a
regression test for the historical rules-pickle corruption bug).

---

## Documentation

**The generated API documentation is committed to this repository** — open
[`doc/index.html`](doc/index.html) in a browser, no build required.

Sphinx `autodoc` + `napoleon` generate the module reference directly from the
Google-style docstrings in `preprocess/`, `training/`, `evaluation/`, and
`data_collection/` — 18 modules in total. The source lives in `docs/source/`
and the rendered HTML in `doc/`.

To regenerate it after editing docstrings:

```bash
pip install sphinx sphinx-rtd-theme
sphinx-build -b html docs/source doc
```

`sphinx.ext.viewcode` embeds the annotated source of every documented module,
so `doc/_modules/` is browsable alongside the API reference.

---

## Ethics & Data Notes

- Comments collected via the **official YouTube Data API** within quota — no
  HTML scraping. They are referred to throughout as API-collected, not scraped.
- **Anonymized at collection**: author names/ids are never read or stored;
  only comment text, like count, and video id (for dedup) are kept, and raw
  collected data stays out of version control.
- **Silver labels are LLM-generated and disclosed as such**; quality is
  quantified by per-language gold-agreement validation (0.545–0.855) and a
  manual audit of a random 100-comment English sample (90/100 verified; the
  figure is English-only and is not claimed for Tamil or Malayalam).
- Gold-label criticism is supported by concrete audited examples, not
  aggregate numbers alone.

---

## License

MIT License.

## Authors

**Anjana Kopparthi** — DSCI-601/602, Rochester Institute of Technology.

## Citation

```bibtex
@misc{kopparthi2026hope,
  title={Multilingual Hope Speech Detection: Benchmark Label Quality and an
         LLM-Labeled Silver Standard},
  author={Kopparthi, Anjana},
  year={2026}
}
```

Dataset: Chakravarthi, B. R. (2020). *HopeEDI: A multilingual hope speech
detection dataset for equality, diversity, and inclusion.* PEOPLES @ COLING.
