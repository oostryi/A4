# A4: multilingual location extraction

Named Entity Recognition for the Kaggle competition `kse-ua-location-extraction-2026`. The task is to extract location names from Ukrainian, Russian and mixed-language posts. Results below are measured runs, not claims about which architecture is universally best.

## Project layout

The maintained code is organized into six logical modules and one experiment entry point within that set:

| File | Responsibility |
|---|---|
| `models/data.py` | Dataset I/O, frozen splits, tokenizer routing, original Unicode offsets, BIO windows and GLiNER training examples. |
| `models/metrics.py` | Published normalization, TP/FP/FN, entity/span metrics, decoding, calibration and masked document loss. |
| `models/training.py` | Encoder and GLiNER/LoRA training, shared Trainer settings, resume validation, batch benchmarks and GPU serialization. |
| `models/predictions.py` | Saved-model inference, overlap merging, ensemble exports, integrity checks and explicit Kaggle uploads. |
| `models/tracking.py` | History/gradient callbacks, GLiNER checkpoint selection, figures and local/Public correlations. |
| `models/run.py` | Argument parsing, command dispatch and sequential job queues. |
| `README.md` | Data, methods, commands, results and limitations. |

`models/__init__.py` is only the package initializer. The modules use ordinary explicit imports with no embedded source dictionaries or dynamic loaders. `data.py` and `metrics.py` form the shared foundation; inference uses those helpers, tracking adds diagnostics, and training assembles the components. `run.py` selects actions without implementing model logic.

Historical Colab orchestration, dataset builders, candidate probes and expanded metric-search scripts remain in provenance snapshots. All prepared data, weights, predictions and measured results are preserved. The previous two readable files are backed up in `artifacts/reorganization/before_module_split.json`.

```text
A4/
  models/                    six logical modules plus package initializer
  figures/                   plots; manifest.json maps previous locations
  data/                      original split manifests and adversarial input tables
  artifacts/                 prepared datasets, complete runs, weights, histories, reports
    analysis/                measured dataset and leaderboard analyses
    reorganization/          exact cleanup plan, original sources/docs, integrity receipts
    leaderboard.csv          verified single-model Public/local pairs
  predictions/
    ensemble/                complete predictions for 16 models and shared texts
    submissions/<phase>/     exact submitted CSVs, metadata and Kaggle receipts
  adversarial_validation/    preserved byte-for-byte, including notebooks and outputs
  colab/                     historical notebooks; original self-contained packages retained
  eda_and_split.ipynb        original EDA/split notebook, preserved
```

`adversarial_validation/` was not changed, moved or cleaned. Its before/after SHA-256 inventories are recorded under `artifacts/reorganization/`. Colab notebooks are historical self-contained workflows; they are not three additional maintained training entry points. Their packages under `artifacts/colab_package/` remain available.

## Environment

Use the existing CUDA-enabled PyTorch environment rather than replacing its torch build. The successful local runs used PyTorch 2.11.0+cu130, Transformers 4.57.6 and BF16 on an RTX 5070 Ti Laptop GPU. Hugging Face Trainer and PyTorch are used; PyTorch Lightning is not used. W&B logs are offline unless explicitly configured otherwise.

```powershell
python models/run.py --help
python models/run.py verify-exports
```

Encoder dependencies: Transformers 4.57.6, Accelerate, datasets, sentencepiece, protobuf, numpy, pandas, scipy, scikit-learn, matplotlib, wandb and Kaggle API. GLiNER additionally needs `gliner` and `peft`; use the separate recorded GLiNER environment when available. Credentials are not bundled.

## Data and EDA

The source files contain 1,010,000 Ukrainian sentences, 8,028,840 Russian sentences grouped by `doc_id`, and 477 unlabelled Kaggle test posts. The project uses the existing Russian document sample and leak-filtered split manifest, giving a training pool of **1,798,712 rows**: 999,999 UA and 798,713 RU. These are pool sizes, not the number of texts with LOC annotations.

Only LOC spans are targets. Empty annotations are legitimate negative examples and are different from unlabelled Kaggle texts. Gold labels use Python Unicode character offsets `[start,end)`; offsets are not byte positions. Model vocabulary/tokenizer construction never uses validation labels.

Key EDA findings from the original notebook:

- Training starts as single news sentences; Kaggle contains longer Telegram-like posts. Median lengths: approximately 91 characters for UA sentences, 110 for RU sentences and 264 for test posts.
- About 85% of test posts contain line breaks and 62% contain emoji, unlike the original sentences. Synthetic multi-line validation reduces but does not remove this shift.
- Locations are sparse: roughly 23% of UA sentences are LOC-positive. A low token loss can therefore coexist with poor entity recall.
- Duplicate texts, conflicting annotations and tokenizer/span incompatibilities were inspected. Duplicate and document grouping must be respected when sampling or splitting.
- Tokenizer comparisons cover XLM-R, Ukrainian RoBERTa, mDeBERTa and other candidate encoders. The maintained pipeline uses overlapping windows even though only a minority of test posts exceed 512 pieces.

The supplied normalizer is intentionally reproduced literally, including its unusual punctuation-regex behavior. It lowercases and removes digits and some characters; distinct strings can collapse to the same normalized value. Changing it would change the metric being compared with the competition.

### Additional tokenizer comparison

We used 20,000 Ukrainian sentences, 142 Russian validation posts as a proxy for the unavailable Russian corpus, and all 477 test posts.

| Tokenizer | UA pieces/word | RU proxy pieces/word | Test pieces/word | Test unknown tokens | UA gold spans cut |
|---|---:|---:|---:|---:|---:|
| XLM-R | 1.880 | 1.864 | 1.972 | 0.258% | 0.459% |
| ModernLiBERTa / LiBERTa-v2 | 1.468 | 2.804 | 1.759 | 0.000% | 0.311% |
| mmBERT | 2.344 | 2.039 | 2.502 | 0.000% | 0.355% |
| GLiNER-x-large / mT5 | 2.301 | 2.143 | 2.331 | 0.093% | 0.592% |

ModernLiBERTa uses the fewest pieces per word on Ukrainian and test text. GLiNER's row measures its mT5 tokenizer, not its inference chunk budget.

## Validation and datasets

The original 2,563 held-out texts are frozen and grouped into:

| Part | Texts | Purpose |
|---|---:|---|
| Development | 1,536 | Select checkpoint/epoch. |
| Calibration | 513 | Select confidence threshold and entity-merging rule. |
| Audit | 514 | Reserved final check; not used for repeated tuning or model selection. |
| Kaggle test | 477 | Inference only; no labels. |

`data/split/train_rows.csv` and `data/split/val_testlike.csv` are the original manifests. Prepared variants have their own `identity.json`, `train_ids.json` and `validation_partition.json`. The 100k/4k/2k/4k split discussed earlier belongs to A3, not this A4 validation layout.

Important training variants:

| Variant | Contents / outcome |
|---|---|
| Original mixed 24k | 6,274 LOC-positive texts, 9,203 LOC mentions; 10,657 Russian texts. Used for most comparable encoder and GLiNER experiments. |
| Expanded 50k | All original 24k unchanged plus 26k new texts; 27,798 UA / 22,202 RU; 13,070 positive texts and 20,403 mentions. Added rows have no canonical overlap with validation. |
| Earlier mixed 100k | 93k UA / 7k RU; 23,602 positives and 34,728 mentions. |
| UA 90k/10k | 90k positive UA texts plus 10k empty UA texts; a different training distribution, not a larger version of the mixed 24k recipe. |
| Positive subset | 23,602 positive plus 2,360 empty texts; retained for reproduction. |

The 50k expansion matched language, positive/negative and length strata and increased training-name diversity. It improved some local metrics but did not improve the measured Public scores of ModernLiBERTa or LiBERTa-v2. More rows are not evidence of better target-domain performance.

## Models and training

Encoders include XLM-R-base/large, mDeBERTa-v3-base, Ukrainian RoBERTa, mmBERT-base/small, LiBERTa-large-v2 and ModernLiBERTa-large. A three-class token head predicts `O`, `B-LOC`, `I-LOC`. Padding/special tokens use ignore index -100; overlap tokens are supervised once and inference probabilities are averaged across windows. Default windows are 256 tokens with stride 64.

Training uses AdamW or Adafactor, linear/cosine scheduling, warmup, clipping and checkpoint selection on development. Recent optimized local runs use fused AdamW, BF16 and effective batch 16. Historical batch migrations used verified checkpoint copies. The compact CLI resumes only with the same batch, accumulation, optimizer hyperparameters, scheduler and epoch budget; it does not migrate batch geometry. Per-document mean token loss preserves the original batch-1 weighting when the physical batch increases. Evaluation remains batch 1 for comparability. Windows data-loader workers are disabled to avoid the previously observed memory pressure during finalization.

GLiNER multi-v2.1 and GLiNER-x-large were trained with LoRA on the encoder and a trainable NER head. Their saved final models are already merged; do not apply LoRA again when reloading them. These results are **not zero-shot**. GLiNER exports contain scored candidate spans rather than fabricated BIO probabilities.

The 50k local physical-batch benchmarks improved throughput substantially for ModernLiBERTa and LiBERTa-v2. Short benchmark updates were discarded; actual training resumed from verified checkpoints. Benchmark throughput and sustained training throughput are different measurements. Peak GPU utilization is not a guarantee of continuous utilization.

## Commands

Run commands from A4. Use a new run name for a new configuration. The following commands do not submit to Kaggle automatically.

```powershell
# Encode/train with the existing 50k data. A cached pretrained path can replace the model ID.
python models/run.py encoder train --output artifacts/expanded_50k_from_24k --raw-data D:/A3/A3/data --model FacebookAI/xlm-roberta-large --name xlmr_large_new --epochs 3 --batch-size 1 --accumulation 16 --optimizer adamw_torch_fused --scheduler cosine

# Benchmark a disposable model instance; all benchmark updates are discarded.
python models/run.py benchmark --output artifacts/expanded_50k_from_24k --model FacebookAI/xlm-roberta-large

# Resume with the original geometry and recipe. Trainer checkpoint retention still applies.
python models/run.py encoder train --output artifacts/expanded_50k_from_24k --name xlmr_large_adamw_cosine_50k --model FacebookAI/xlm-roberta-large --resume artifacts/expanded_50k_from_24k/runs/xlmr_large_adamw_cosine_50k/checkpoints/checkpoint-404 --batch-size 1 --accumulation 16 --scheduler cosine

# GLiNER LoRA, using the original 24k prepared split and recorded cached assets.
python models/run.py gliner --output artifacts/gliner_training --model knowledgator/gliner-x-large --name gliner_xlarge_new --batch-size 4 --accumulation 4

# Generate verified local/test exports; the submission command copies the CSV to predictions/submissions/<phase>/.
python models/run.py encoder submission --output artifacts/expanded_50k_from_24k --raw-data D:/A3/A3/data --name modern_liberta_50k_expanded_local --batch-size 1

# Explicit single-model upload; this requires Kaggle credentials and consumes an entry.
python models/run.py submit --output artifacts/expanded_50k_from_24k --raw-data D:/A3/A3/data --name modern_liberta_50k_expanded_local --allow-upload

# CPU verification and updated local/Public analysis; no new Kaggle submissions.
python models/run.py verify-exports
python models/run.py metrics
```

`export --output <phase> --name <run>` creates predictions for a completed encoder or GLiNER run. Existing verified exports cannot be overwritten. `encoder submission` is an alias for this full export. The submit command checks IDs, schema, file hash and prior receipt before uploading. Reusing an existing name with changed predictions is rejected. A `STOP_AND_SAVE` file in a running encoder's run directory requests a checkpoint and clean pause at an optimizer boundary.

For a sequential queue, create a JSON array of objects with an `args` list, then run `python models/run.py queue --manifest path/to/jobs.json`. Each child is a separate process so its RAM and GPU allocations are released at exit. The queue accepts only encoder/GLiNER training and batch benchmarks.

## Verified Public results

Development/calibration values below use each run's calibration-selected decoder. They are not the fixed-threshold epoch scores. Paired XLM-R has 12k paired examples, not 12k original source sentences.

| Run | Training examples | Development F1 | Calibration F1 | Kaggle Public F1 |
|---|---:|---:|---:|---:|
| `gliner_xlarge_lora_24k` | 24,000 | 0.80751 | 0.81683 | **0.64962** |
| `modern_liberta_adamw_linear_24k` | 24,000 | 0.85791 | 0.85521 | **0.64253** |
| `xlmr_large_adamw_cosine_24k` | 24,000 | 0.85128 | 0.86291 | **0.63540** |
| `xlmr_adamw_cosine` | 24,000 | 0.85015 | 0.86286 | **0.62790** |
| `modern_liberta_50k_expanded_local` | 50,000 | 0.87529 | 0.88010 | **0.62709** |
| `xlmr_adamw_linear` | 24,000 | 0.87254 | 0.87424 | **0.62008** |
| `liberta_v2_adamw_linear_24k` | 24,000 | 0.87759 | 0.87067 | **0.61828** |
| `liberta_v2_adamw_linear_50k` | 50,000 | 0.87658 | 0.87208 | **0.60843** |
| `mmbert_base_24k` | 24,000 | 0.86553 | 0.86582 | **0.60322** |
| `gliner_multi_lora_24k` | 24,000 | 0.73746 | 0.75770 | **0.60237** |
| `xlmr_paired_baseline` | 12,000 | 0.87485 | 0.87105 | **0.60148** |
| `xlmr_ua_only` | 24,000 | 0.87805 | 0.86792 | **0.59216** |
| `xlmr_ua93_ru07` | 24,000 | 0.88285 | 0.87634 | **0.57784** |

The best submitted single model remains **GLiNER-x-large + LoRA, 24k: 0.64962**. Its threshold is 0.6 with greedy non-overlapping span selection. The all-empty CSV scored 0.00000; this does not imply every test text contains a location.

The fresh optimized XLM-R-large 50k run also completed; it is not automatically assigned a Public score:

- Development F1: **0.85614**.
- Calibration F1: **0.86028**.
- Decoder: {'threshold': 0.9, 'algorithm': 'merge_adjacent'}.
- Kaggle: **not submitted**.

ModernLiBERTa 24k peaked at epoch 2 (fixed-threshold F1 0.84015), then declined. Its 50k run improved from 0.81514 to 0.86035 to 0.86261; final evaluation loss increased while F1 barely improved. LiBERTa-v2 50k peaked at epoch 1 (0.86970), with epoch 3 almost tied (0.86965). These are signs to inspect overfitting and calibration, not reasons to keep adding epochs.

## Leaderboard correlation: limitations

The current analysis covers **13** receipt-verified single-model submissions and **106** candidate local metrics, including the latest GLiNER multi result. The earlier 12-model report is superseded. Its inverse-UA-recall finding weakened after the next submission: inverse rank correlation is now **0.687**, with correct ordering in **63/78** pairs.


No dependable local surrogate for Public improvement has been established. In particular, maximizing inverse recall would prefer the all-empty predictor, which scores zero. Related experiments, retrospective metric selection and small language slices prevent interpreting exploratory coefficients as a guarantee. The compact `metrics` command verifies receipts and computes Pearson/Spearman for ten standard local metrics; the historical 106-candidate search is retained as data rather than active code. Current conclusions and full statistics live in `artifacts/analysis/leaderboard_metric_audit_all/`; graphs are in `figures/analysis/`.

Use a frozen independently annotated target-domain validation set for future model selection. Do not tune on Kaggle labels or repeatedly use the reserved audit. A lower local F1 is not a recommendation to submit a model.

## Ensemble handover

`predictions/ensemble/` retains all 16 verified exports. `shared/` contains identical development/calibration texts and labels and the 477 test texts. Each model contains `development.jsonl`, `calibration.jsonl`, `test.jsonl`, `submission.csv`, `decoder.json`, `config.json`, `metadata.json` and `result.json`.

- Encoder token rows contain probabilities in `[O,B-LOC,I-LOC]` order after overlap averaging.
- GLiNER rows contain `candidate_spans` with confidence (export floor 0.05), plus final `spans`.
- Spans use `[start,end)` character indices into the exact shared text; text hashes detect mismatches.
- Public scores in exported metadata have been updated only where a verified receipt exists.
- No audit labels, credentials or model weights are included in prediction delivery archives.

Run `verify-exports` to reproduce normalized and exact-span local metrics from these exports. `predictions/ensemble_predictions.zip` is the single refreshed delivery archive.

## Ensembling

We compared span voting, confidence fusion and character-aligned BIO probability averaging using the same validation splits. We did not train a stacking model. See [ensemble.ipynb](experiments/ensemble.ipynb) for the implementation and [experiment history](artifacts/analysis/ensemble_history.csv) for all recorded configurations. Blank Public scores indicate runs with no recorded submission score.

| Ensemble | Development F1 | Calibration F1 | Kaggle Public F1 |
|---|---:|---:|---:|
| Top 3 majority + Telegram footer filter | 0.86502 | 0.86881 | **0.67706** |
| GLiNER anchor + Group B rescue | 0.82456 | 0.84110 | 0.66273 |
| Top 3 majority | 0.86502 | 0.86881 | 0.66057 |
| Group B repeated vote | 0.88087 | 0.87862 | 0.64427 |
| Group B + mmBERT balanced vote | 0.89016 | 0.88324 | 0.63407 |
| Group C confidence fusion | 0.88889 | 0.88350 | 0.63142 |
| Diverse mixed confidence | 0.88966 | 0.88996 | 0.61494 |
| Diverse BIO majority | 0.89623 | 0.88714 | 0.61176 |
| Group A BIO averaging | 0.88947 | 0.88048 | 0.58757 |

The final ensemble combines GLiNER-x-large LoRA, ModernLiBERTa 24k and XLM-R-large cosine. It accepts entities supported by at least two models, retains agreed repeated mentions and applies Telegram footer filtering. Public F1 improved from 0.64962 (best single model) to **0.67706**, above the 0.64918 benchmark. Calibration exact-span F1 is 0.86138.

For the 13 individual models, calibration F1 had Pearson correlation −0.112 and Spearman correlation −0.396 with Public F1. Across nine submitted ensembles, calibration F1 had Pearson correlation −0.653 and Spearman correlation −0.787 with Public F1. The team used Public scores to select the final ensemble, so 0.67706 is a post-selection result, not an independent estimate. Exact-backbone AV and the reserved Audit evaluation remain pending.

To reproduce the ensemble, use the team's Python environment with Jupyter and the 16 delivered prediction exports. From the repository root:

```bash
export A4_ENSEMBLE_EXPORTS=/path/to/A4_ensemble_exports
export A4_ENSEMBLE_OUTPUT=/path/to/local_results
export WANDB_MODE=offline
python -m unittest experiments.test_ensemble
```

Run `experiments/ensemble.ipynb` with the same environment. It produces five CSVs, metrics and plots. The 44 unit tests passed, and all five CSVs matched the original files byte-for-byte. Experiment tracking uses the [team W&B project](https://forge.coreweave.com/wandb/osstryi-kyiv-school-of-economics/ai301-a4-2026?nw=nwuserdtkach); online synchronization is pending.

## Cleanup and provenance

The exact proposed and resolved deletion lists are in `artifacts/reorganization/cleanup_plan.json` and `resolved_cleanup_plan.json`. Applied changes and recovered space are recorded in `cleanup_receipt.json`. Removed items are obsolete standalone scripts, duplicate root archives, disposable smoke runs and regenerable Python/Arrow caches. All full-run model weights, optimizer/scheduler/RNG checkpoints, prepared JSONL datasets, original split manifests, metric histories and submitted CSV/receipt pairs are preserved.

Historical recorded absolute paths in receipts/configs remain as provenance; `path_relocations.json` and the CLI resolver map them to the current layout. The original source/documentation snapshots are structured JSON artifacts, not extra active entry points. Existing EDA and adversarial notebooks remain intact.

AI assistance was used for implementation, experiments, debugging and documentation. Reported results are supported by saved histories and Kaggle receipts; incomplete Colab experiments are not counted as completed models.

The readable implementation passes 16 checks: the 12 existing regression/integration checks plus AST equivalence of scientific functions, identical HF training arguments, resume validation and GLiNER checkpoint selection. These include a real Trainer weight update, saved-model inference and cached GLiNER score reproduction. All 16 existing exports also pass independent offset/probability/metric checks. Verification receipts are in `artifacts/reorganization/compact_regression.json` and `compact_exports_verification.json`.

Shared run setup, checkpoint compatibility checks, training arguments, split evaluation and shared-text loading are factored into named helpers. GLiNER checkpoint monitoring is a separate callback class. Public CLI commands and saved prediction schemas are preserved. Readability verification is recorded in `artifacts/reorganization/readability_tests.json` and `readability_refactor_receipt.json`.

The module split preserves all existing function/class bodies apart from explicit import qualification. Sixteen regression/integration checks cover BIO alignment, loss weighting, scoring, Trainer updates, saved-model inference, checkpoint selection and equivalent Trainer arguments. All 16 exported models are independently rechecked. The split verification receipt is `artifacts/reorganization/module_split_receipt.json`. Both `python models/run.py --help` and `python -m models.run --help` are supported.
