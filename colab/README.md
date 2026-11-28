# A4: full-corpus Colab training

This run is separate from all 24k experiments. It starts from the same pinned pretrained encoder revisions, not from the 24k NER checkpoints.

| Partition | Rows |
|---|---:|
| Training | 1,798,712 (999,999 UA + 798,713 RU) |
| Development | 1,536 |
| Calibration | 513 |
| Audit, unopened | 514 |
| Kaggle test, unlabeled | 477 |

Every training row was checked against the original `train_rows.csv` manifest. There are no repeated training IDs and no exact canonical-text overlap with any validation partition. Character spans were checked for valid non-overlapping boundaries. There are 709,416 gold training spans. The prepared training JSONL SHA-256 is `e51ada64bcdcf1ce4fc5d128ef900a52e149a804f09d102af69df29a07153ce0`.

## Queue

1. ModernLiBERTa-large + AdamW + linear, the strongest measured 24k Public candidate.
2. XLM-R-large + AdamW + cosine.
3. LiBERTa-large-v2 + AdamW + linear.

Each model uses three full epochs, learning rate 2e-5, weight decay 0.01, effective batch 16, max length 256 and overlapping windows with stride 64. Every training row is included before tokenization; incompatible boundaries and unsupervised windows follow the existing audited preprocessing. There is no sampling cap and no early stopping. Length grouping reduces padding. The GPU microbatch is 16 on >=35 GiB devices, 8 on >=22 GiB devices and 4 otherwise, with gradient accumulation keeping effective batch 16.

Development selects the best checkpoint with fixed decoding, calibration tunes the final threshold and merging rule. Development/calibration are selection sets, not independent final performance estimates. Audit remains unopened. No Kaggle submission or ensemble is executed.

## Files

- `A4_Full_Corpus_Colab.ipynb`: ready-to-upload Colab notebook.
- `a4_full_data.zip`: the verified full prepared dataset, frozen manifests and unlabeled test.
- `a4_full_code.zip`: allowlisted training code and tests; no credentials or prior model weights.
- `colab_package_manifest.json`: archive hashes and data validation report.

Upload the notebook to Colab. Select an available GPU and high-RAM runtime; A100 is preferred if offered by the account. Run the cells in order. Google may require the user to approve Drive access. Select the two ZIP archives when the upload widget appears. Subsequent sessions reuse the copies saved in Drive.

The notebook keeps the runtime's CUDA PyTorch installation and installs the pinned Hugging Face stack. Remote model repositories are pinned and custom remote Python code is not executed. The LiBERTa tokenizer uses the verified local SentencePiece offset adapter.

## Persistence and resource checks

All persistent files are under `MyDrive/AI301_A4_full_20261128`. At least 40 GiB of free Drive storage is required for resumable AdamW checkpoints for all three large models, including safe replacement copies and selected model exports. Data and Arrow caches are on the runtime disk to avoid training from Drive. Colab compute units are consumed by the running GPU; the notebook never buys additional units or changes the subscription.

Checkpoints are written every 10,000 optimizer updates, at each epoch boundary and after 30 minutes without a save. Checkpoint copies are committed to Drive only after all files and a SHA-256 manifest are written. A prior checkpoint is removed only after its replacement and resume pointer are committed. Latest optimizer/RNG state and best-model weights are preserved. The same data hash is required on resume. A runtime failure can lose updates since the last fully mirrored checkpoint; no notebook can guarantee one uninterrupted Colab session.

Rerun the notebook after reconnecting to resume automatically. An interrupt in the training cell requests an optimizer-boundary checkpoint before stopping. Wait for `PAUSED_SAFELY`; do not force-delete the runtime while saving. A `STOP_AFTER_CHECKPOINT` file in the run's Drive folder also requests a pause; intentionally remove that task-owned marker before resuming.

Progress is in `queue_status.json` and `jobs/<run>/live_status.json`. Final models, full local metrics, error reports, curves, gradients and offline W&B logs are persisted. When all three runs complete successfully, the notebook disconnects the runtime to stop spending compute units, after committing outputs to Drive.

## Local validation

The data archive passed full row-membership, count, uniqueness, source balance, span-boundary and validation-overlap checks. The code passes syntax validation, the existing preprocessing tests and persistence tests covering checkpoint round-trip, checksum corruption detection, interrupted copy/retry and cleanup path bounds. Actual remote GPU compatibility and throughput must be checked in the selected Colab runtime before claiming that training has started.
