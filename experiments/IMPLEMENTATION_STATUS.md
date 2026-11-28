# Implementation and execution status

Snapshot: 26 November 2026. This file distinguishes implementation from completed
experiments. The live status is `artifacts/suite_status.json`; measured results
are in each run's `result.json` and the generated `comparison.csv`.

Implemented and checked:

- CRLF-safe validation loading: all 4,535 original LOC strings match their spans.
- A fixed 1,536/513/514 development/calibration/audit partition.
- Seven targeted unit tests, including window coverage and single supervision.
- Hugging Face Trainer token classification and offline W&B.
- Three encoder candidates and six controlled screening configurations.
- BIO, adjacent merging, line-safe merging and a calibration-only threshold grid.
- Original-offset windowed prediction, local submission CSV and checksum export.
- Loss/F1/LR plots, per-layer gradient snapshots, occurrence-boundary error
  counts, seen/unseen scores and an unreviewed 200-case review export.
- CPU integration: training, checkpoint restoration, decoder selection, separate
  audit and local test export. Tiny random models are plumbing tests, not useful
  NER results, and are excluded from scientific comparison.
- Streaming full-corpus preparation and Arrow-backed tokenized training data.
- Sequential, restartable GPU queue and a full-corpus selected-model stage.

Measured initial real run:

- XLM-R on 24,000 training rows, epoch 1 / step 1,500.
- Development F1 .78961856; precision .76758410; recall .81295547;
  exact span F1 .77895855. Fixed BIO decoding and threshold .5.
- Training continues. This is neither the selected final model nor audit F1.

Pending until the queue completes:

- Finished encoder/optimizer/scheduler comparisons and locked recipe selection.
- Full-corpus training, final audit, complete curves and final error analysis.
- Same-backbone round-3 AV if mDeBERTa is selected (XLM-R/ukr AV already exists).
- Evidence-based final model assessment using completed measurements.

Intentionally absent:

- Ensembling/stacking, excluded by the user.
- Kaggle upload, explicitly disallowed by the user. Public LB and measured
  local/LB correlation therefore remain unknown, not zero and not estimated.

The original EDA, metric critique, alternative metric and AV results remain in
the root README and notebooks. The new code does not turn tokenizer measurements
into claims of NER quality or infer exact public-subset size from F1 changes.
