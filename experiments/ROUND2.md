# Round 2: model, language-mixture, paired-post and scale experiments

Authorized on 26 November 2026. Single models only; audit remains unopened.
The already measured XLM-R submission is 0.62008 Public F1. The current Kaggle
reference rows are Ukrainian BERT 0.59296 and `sota_submission.csv` 0.64918.
There is no promise that better synthetic validation F1 beats the latter.

## Numerical repair

mDeBERTa failed before completing its first optimizer update with reentrant
activation checkpointing (a second-backward error). New runs explicitly use
`gradient_checkpointing_kwargs={"use_reentrant": false}`. The actual pretrained
model passed six backward calls / three optimizer updates with BF16 and gradient
accumulation; see `artifacts/mdeberta_backward_check.json`. The completed old
XLM-R and Ukrainian RoBERTa runs are preserved. This repairs execution, not labels.

Reference: [PyTorch checkpoint documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).

## Sequence

1. Finish the original six runs on the same 24,000 source sentences: repaired
   mDeBERTa, XLM-R cosine, Adafactor, and LR/weight-decay trial.
2. XLM-R language ablation: 24,000 UA-only sentences; 22,320 UA + 1,680 RU;
   compare with the existing 13,343 UA + 10,657 RU baseline.
3. Pair-post ablation: reuse each of the exact baseline 24,000 sentences once,
   join pairs with a blank line, shift spans, assert a Counter of all original
   LOC strings is unchanged. No emoji or new entity labels are generated.
4. Scale the best development-scoring recipe to 100,000 source sentences with
   the same chosen mixture/augmentation. This is an intermediate scale test;
   the already prepared 1.8M-row corpus remains available for a later full run.
5. Optionally export and submit the strongest new 24k candidate and its 100k
   version (at most two new uploads), only if their development F1 is at least
   the original XLM-R's. Existing submitted models are not uploaded again.

All variants inherit the exact same development/calibration/audit files and
only select IDs from `data/split/train_rows.csv`. Larger UA subsets retain the
baseline UA anchors; smaller RU subsets retain a fixed subset of RU anchors.
Selection is independent of validation labels beyond the original split design.

For the paired experiment, batch 4 × accumulation 2 × 2 sentences per post
matches the baseline batch 8 × accumulation 2 in source sentences per update.
Both train for three epochs. Extra overflow windows can slightly change the
actual number of updates. Padding/context length and contextual interaction
necessarily change; this is a practical post-format ablation, not an isolation
of the newline character alone. Pairing is mostly within-language; at most one
pair is mixed when both language counts are odd. Each source sentence occurs once.

The study uses one seed. Differences are exploratory; confidence intervals and
seed repeats would be required for strong claims about small gains. Thresholds
and merger rules are selected on calibration, models on development, never on
audit. Public LB is a limited external check, not a training target.
Changing the RU fraction also changes LOC density and lexical coverage. Treat
these as practical mixture effects, not an isolated causal effect of language.

## Commands and outputs

```powershell
python -m unittest experiments.test_pipeline experiments.test_data_variants -v
python -m experiments.followup --raw-data D:/A3/A3/data --cache PATH_TO_CACHE --submit-shortlist
```

`--submit-shortlist` explicitly enables the uploads authorized for this round.
Without it all outputs stay local. Credentials are read by the Kaggle SDK and
are never written into source files. Every accepted upload receives a SHA256
receipt/reference before polling; upload itself is not automatically retried.

- `artifacts/followup_status.json`: current stage/failure/complete state.
- `artifacts/round2_comparison.csv`: measured results, actual source sentence and
  training-document counts, mixture, threshold, merging and Public score.
- `artifacts/data_*/prepared/source_ids.json`: exact source IDs for each ablation.
- `artifacts/scale_100k/`: selected scaling experiment.
- `leaderboard.csv`: measured submissions, including the original 0.62008.

The initial notebooks contain executed AV for XLM-R and Ukrainian RoBERTa.
If the selected submitted recipe uses mDeBERTa, the controller runs round-3 AV
with the same backbone before its upload. No ensembling or audit evaluation
is performed in this round.
