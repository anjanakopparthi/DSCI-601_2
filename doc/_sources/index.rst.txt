Multilingual Hope Speech Detection
==================================

Binary hope speech classification (``0 = Non_hope_speech``, ``1 = Hope_speech``)
for **English**, **Tamil**, and **Malayalam** YouTube comments, based on the
HopeEDI dataset (LT-EDI shared task) — extended with an investigation of the
benchmark's label quality and an LLM-labeled **silver standard** built from a
separately collected corpus (not a re-annotation of HopeEDI itself).

The project has three phases:

1. **Gold pipeline.** A rebuilt binary preprocessing/training/evaluation
   pipeline and a TF-IDF + Logistic Regression baseline, followed by
   fine-tuned **XLM-R**, **MuRIL**, and **MuRIL + domain-adaptive pretraining
   (DAPT)** on 4,894 romanised in-domain Tamil comments collected via the
   YouTube Data API.
2. **Label-quality investigation.** LLM labeling was validated against gold
   before use. Agreement with the HopeEDI labels varied substantially across languages —
   Malayalam 0.855, English 0.782 (few-shot), Tamil 0.545 (κ = 0.09) — and a
   manual audit of Tamil disagreements found gold ``Hope_speech`` labels on
   insults, jokes, and neutral questions, which suggests a possible explanation
   for the performance ceiling all gold-trained models converge to.
3. **Silver track.** 46,875 topic-matched YouTube comments were collected via
   the official Data API, filtered per language (script detection + romanized
   lexicons), labeled with the validated LLM setup
   (``gemini-3.1-flash-lite`` + 30 gold few-shot examples), audited by hand
   (**90/100 human-verified accuracy** on a random English sample; English only), split with
   gold-contamination control, and used to retrain both model families for a
   full gold-vs-silver cross-evaluation.

Results — gold benchmark (test macro F1)
----------------------------------------

Transformer figures are means ± one standard deviation over three seeds at
the dev-selected learning rate. The TF-IDF baseline is deterministic.

.. list-table::
   :header-rows: 1

   * - Language
     - Baseline
     - XLM-R
     - MuRIL
     - MuRIL + DAPT
   * - English
     - 0.707
     - **0.7727 ± 0.0019**
     - —
     - —
   * - Tamil
     - 0.630
     - 0.6164 ± 0.0184
     - 0.6359 ± 0.0008
     - **0.6489 ± 0.0021**
   * - Malayalam
     - 0.763
     - **0.8101 ± 0.0085**
     - 0.8000 ± 0.0107
     - —

Trained and tested on the silver standard under the corrected recipe, XLM-R
reaches 0.8679 ± 0.0022 (English), 0.8467 ± 0.0060 (Tamil) and
0.8586 ± 0.0119 (Malayalam).

Results — transfer penalty
--------------------------

Each row is one gold-trained model scored on both test sets, so the training
recipe, library version and seed cancel within the subtraction. Negative is
the expected cost of switching label conventions.

.. list-table::
   :header-rows: 1

   * - Language
     - Model
     - Transfer penalty
   * - Malayalam
     - MuRIL
     - −0.198 ± 0.004 (loses)
   * - Tamil
     - MuRIL
     - +0.082 ± 0.016 (gains)
   * - Tamil
     - XLM-R
     - +0.101 ± 0.002 (gains)
   * - English
     - XLM-R
     - negative, single seed, no interval

The full four-cell gold/silver matrices from the committed artifacts are in
``metrics/cross_evaluation_report.md``; those are single runs under the
earlier four-epoch budget.

Key findings
------------

- Across seven modelling approaches, Tamil test macro F1 remained between
  0.616 and 0.649 — a range comparable to the 0.0342 seed spread measured on
  a single configuration.
- Domain-adaptive pretraining on 4,894 romanised Tamil comments cut
  masked-LM perplexity by 98.3 % (1472.97 → 24.64) but moved downstream
  macro F1 only from 0.6359 ± 0.0008 to 0.6489 ± 0.0021.
- A blind audit of 205 comments found disagreement with the gold labels of
  52.0 % (Tamil), 31.0 % (English) and 28.9 % (Malayalam).
- Human–gold agreement was lowest for Tamil (κ = 0.062), while two
  independent LLM annotators agreed with each other at κ ≈ 0.84 in all three
  languages.
- Lexical profiling of 54,504 comments found EDI vocabulary in only 0.4 % of
  Tamil comments against a 44.4 % Hope rate, versus 15.6 % for English.
- Tamil's transfer penalty reverses sign: a gold-trained Malayalam MuRIL
  loses 0.198 ± 0.004 macro F1 under the second label standard, while Tamil
  gains (MuRIL +0.082 ± 0.016, XLM-R +0.101 ± 0.002).
- Under the second standard the cross-language XLM-R spread falls from 0.194
  to 0.021.
- Together these indicate that annotation practice and corpus composition
  contribute substantially to the Tamil performance gap. MuRIL's advantage
  holds on Tamil but not on Malayalam, where XLM-R scores higher.

Limitations
-----------

- The annotation audit relies on a single human annotator, with machine
  translation used for Tamil and Malayalam.
- The silver labels are an alternative annotation standard, not independently
  established ground truth.
- The gold and silver corpora differ in topic distribution, class balance and
  comment source, so cross-standard comparisons are not like-for-like.
- Lexical profiling may under-represent EDI expressions written in native
  script, since the lexicons were built from romanised and English forms.
- Most transformer results rest on three seeds, which limits the statistical
  power of the comparisons.

Pipeline
--------

Gold track (local)::

    python preprocess/preprocess_all.py        # raw CSVs -> processed/ (binary)
    python training/train_all.py               # TF-IDF baselines -> models/
    python evaluation/evaluate.py              # evaluate saved models
    python evaluation/predict.py tamil         # live 0/1 demo
    python evaluation/compare_models.py        # gold-benchmark model table
    python -m pytest tests/                    # test suite

Silver track (local + Colab)::

    python data_collection/fetch_comments.py --lang english     # collect
    python data_collection/filter_corpus.py  --lang english     # clean/filter
    python data_collection/llm_label_validate.py --lang english --few-shot 30
    python data_collection/llm_label_corpus.py --lang english   # batch label
    python data_collection/build_silver_datasets.py             # silver splits
    python training/train_silver_baseline.py                    # TF-IDF 2x2
    python evaluation/cross_eval_report.py                      # final matrices

Diagnostic investigation (local)::

    python evaluation/build_audit_sheets.py                     # blind sheets
    python evaluation/score_audit.py tamil                      # score a sheet
    python evaluation/finalize_audit.py tamil                    # fold verdicts in
    python evaluation/check_domain.py                           # corpus profile
    python evaluation/ceiling.py                                # noise ceiling
    python evaluation/rebuild_summary.py                        # sweep summary

Transformer fine-tuning runs on Google Colab (T4) via ``notebooks/``:

``xlmr_finetune.ipynb`` and ``muril_finetune.ipynb`` (gold fine-tuning),
``dapt_tamil_xlmr.ipynb`` (Tamil domain-adaptive pretraining with a
matched-recipe control), ``xlmr_gold_crosseval.ipynb``,
``muril_gold_crosseval.ipynb`` and ``muril_silver_crosseval.ipynb``
(cross-standard evaluation), ``hyperparam_sweep.ipynb`` (D1 learning-rate
sweep and multi-seed runs), ``finetune_earlystop.ipynb`` (dev-based early
stopping at budget 12, patience 3), ``epoch_extension.ipynb`` (16-epoch
replication testing for undertraining), and ``baselines.ipynb`` (epoch-0 and
frozen-encoder control arms).

The final demonstration and the Tamil demo-model training run from
``FinalDemo_HopeSpeech.ipynb`` and ``Train_DemoModels.ipynb``.

Module reference
----------------

Preprocessing (``preprocess/preprocess_all.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: preprocess_all
   :members:
   :undoc-members:

Baseline training (``training/train_all.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: train_all
   :members:
   :undoc-members:

Silver baseline + cross-eval (``training/train_silver_baseline.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: train_silver_baseline
   :members:
   :undoc-members:

Evaluation (``evaluation/evaluate.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: evaluate
   :members:
   :undoc-members:

Prediction demo (``evaluation/predict.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: predict
   :members:
   :undoc-members:

Model comparison (``evaluation/compare_models.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: compare_models
   :members:
   :undoc-members:

Cross-evaluation report (``evaluation/cross_eval_report.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: cross_eval_report
   :members:
   :undoc-members:

Comment collection (``data_collection/fetch_comments.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: fetch_comments
   :members:
   :undoc-members:

Corpus filtering (``data_collection/filter_corpus.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: filter_corpus
   :members:
   :undoc-members:

LLM label validation (``data_collection/llm_label_validate.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: llm_label_validate
   :members:
   :undoc-members:

Batch LLM labeling (``data_collection/llm_label_corpus.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: llm_label_corpus
   :members:
   :undoc-members:

Silver dataset construction (``data_collection/build_silver_datasets.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: build_silver_datasets
   :members:
   :undoc-members:

Diagnostic investigation
------------------------

These modules implement the label-quality investigation, which is the main
research contribution of the project: the blind annotation audit, the corpus
domain profile, and the label-noise ceiling estimate.

Audit sheet construction (``evaluation/build_audit_sheets.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: build_audit_sheets
   :members:
   :undoc-members:

Audit scoring (``evaluation/score_audit.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: score_audit
   :members:
   :undoc-members:

Audit finalisation (``evaluation/finalize_audit.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: finalize_audit
   :members:
   :undoc-members:

Corpus domain profile (``evaluation/check_domain.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: check_domain
   :members:
   :undoc-members:

Label-noise ceiling (``evaluation/ceiling.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: ceiling
   :members:
   :undoc-members:

Sweep summary rebuild (``evaluation/rebuild_summary.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: rebuild_summary
   :members:
   :undoc-members:

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
