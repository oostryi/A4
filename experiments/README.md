# Independent A4 Transformer experiments

No ensembling, stacking or automatic Kaggle submission is implemented.

## Data and evaluation protocol

The original notebooks and split CSVs are preserved. `data.py` reads embedded CRLF
as LF and requires every saved character span to reproduce its location string.
The existing 2,563 synthetic validation posts are grouped by normalized text and
split 60/20/20 into 1,536 development, 513 calibration and 514 audit posts.
Development selects epochs. Calibration selects the threshold and merging rule.
Audit is opened once, after the final model is locked. This is a held-out portion
of an already studied synthetic dataset, not new independent real Telegram gold.

All model comparisons use the same fixed 24,000 training IDs, sampled in the
available UA/RU proportions. This is screening, not full-corpus training. The
selected recipe is then trained for up to three epochs on **all 1,798,712 training
rows** by default (`--final-rows 0`). Early stopping has patience two evaluations.
The original source/group exclusions are inherited from `train_rows.csv`.
Near-duplicate/semantic leakage is not ruled out by exact-text checks.

Long inputs use 256-token overlapping windows (64-token stride). No tail is
discarded. Each original offset is supervised once across overlapping windows;
window probabilities are averaged at inference. Special tokens/padding and
unrepresentable partial-boundary gold spans are masked in token loss. Original
gold is retained in entity metrics, and incompatibility counts are exported.

## Models and controlled comparisons

1. XLM-R base + AdamW + linear warmup/decay.
2. Ukrainian RoBERTa + same settings (language specialist control; Russian
   tokenizer fragmentation does not establish strong Russian model support).
3. Multilingual mDeBERTa-v3 base + same settings.
4. XLM-R + cosine scheduler.
5. XLM-R + Adafactor.
6. XLM-R + LR 1e-5 / weight decay .05 (a combined hyperparameter trial, not an
   isolated estimate of either change).

Existing AV includes XLM-R and Ukrainian RoBERTa. If the selected final encoder
is mDeBERTa, repeat round-3 AV with that exact backbone before claiming the
same-model AV requirement is fully covered. AV uses a sequence-classification
head, whereas NER uses a token-classification head; compare the backbone, not
the head. Tokenizer efficiency alone is not a model-quality measurement.

The decoder compares BIO, adjacent-entity merging and line-safe BIO at thresholds
0, .3, .5, .6, .7, .8, .9 and .95. Threshold is the mean P(B)+P(I) of a proposed
span; confidence is not guaranteed calibrated. No decoder is selected on audit.

## Run

Install a CUDA PyTorch build suitable for the GPU, then `requirements.txt`.
Run commands from the A4 repository root:

```powershell
python -m unittest experiments.test_pipeline -v
python -m experiments.suite --raw-data D:/A3/A3/data --cache PATH_TO_HF_CACHE
```

The full-corpus stage can take many hours on a laptop GPU. Models run sequentially.
Completed runs are reused; epoch checkpoints allow an interrupted suite to resume.
Additional checkpoints are requested every 1,000 optimizer updates during long
full-corpus epochs. View current progress without loading the GPU model:

```powershell
python -m experiments.status
```

No credentials are embedded. W&B defaults to **offline**; set `WANDB_MODE=online`
and authenticate separately to enable online tracking. Do not publish raw text
or credentials. Dataset/weights/artifacts are excluded from Git.

The original split rows have no timestamp, so a reliable time split is unavailable.
Synthetic posts still differ from Telegram (round-3 AV AUC about .934 for XLM-R).
The public subset size/labels are unknown: do not convert .01 F1 into a precise
number of entity errors or claim local/LB correlation without measured pairs.

## Outputs

- `artifacts/screening/comparison.csv`: measured runs only; public LB remains blank.
- `runs/NAME/history.json`, `learning_curves.png`, `gradient_flow.png`: optimization.
  Layer snapshots are taken before the optimizer, after gradient clipping;
  the Trainer's `grad_norm` logs retain the norm used for clipping.
- `alignment.json`: compatible/incompatible spans and window counts.
- `decoder.json`: calibration threshold/merger grid and locked choice.
- `*_errors.json`: full-context FP/FN/boundary/novelty review inputs.
- `full_training/runs/NAME/audit.json`: final held-out metrics.
- `full_training/submissions/`: CSV, original character spans and checksums;
  **created locally, never uploaded**.

Results use the exact competition normalizer, including its regex bug. Report
precision/recall, exact span F1, macro F1, empty-text FP rate and seen/unseen
surface F1 alongside the main metric. The previous README documents strengths,
weaknesses and a conservative alternative target metric; those are not replaced.

An adequate final model needs stable optimization, meaningful held-out precision
and recall, good behavior on empty/new-name/long-post slices, and ultimately
real leaderboard validation. Local synthetic F1 alone cannot establish that.

Primary references: [HF token classification](https://huggingface.co/docs/transformers/tasks/token_classification),
[HF Trainer](https://huggingface.co/docs/transformers/main_classes/trainer),
[XLM-R](https://huggingface.co/FacebookAI/xlm-roberta-base),
[Ukrainian RoBERTa](https://huggingface.co/youscan/ukr-roberta-base),
[mDeBERTa](https://huggingface.co/microsoft/mdeberta-v3-base).

## AI assistance

This experimental infrastructure, tests and documentation were created with
OpenAI Codex assistance. The user requested completion of the non-ensemble A4
work, then authorized full local training without Kaggle submission. Preserve
the chat transcript with the submission and review/understand the code before
defense. Generated code and prepared experiments do not imply successful runs;
only saved measured results establish completion.
