# Full candidate training queue

The active queue is `python -m experiments.all_models_queue`. It preserves the currently running XLM-R-large cosine experiment and waits for that worker before starting another GPU job.

All runs use the same frozen 24,000-source-text training subset, 1,536 development posts and 513 calibration posts. Audit is not evaluated. No Kaggle uploads occur in this queue.

| Model | Training |
|---|---|
| XLM-R-large | Full AdamW, cosine, 3 epochs |
| mmBERT-base | Reuse completed 24k/3-epoch experiment |
| mDeBERTa-v3-base | Reuse completed 24k/3-epoch experiment |
| mmBERT-small | Full AdamW, linear, 3 epochs |
| ModernLiBERTa-large | Full AdamW, linear, 3 epochs |
| LiBERTa-large-v2 | Full AdamW, linear, 3 epochs |
| GLiNER multi-v2.1 | LoRA encoder plus trainable NER head, AdamW, 3 epochs |
| GLiNER-x-large | LoRA encoder plus trainable NER head, AdamW, 3 epochs |

Encoder experiments select checkpoints using development F1 at fixed decoding, then tune decoding on calibration. GLiNER experiments select epochs using development competition F1 at threshold 0.5, then select an entity threshold on calibration. Full development and calibration diagnostics are saved; these selection sets are not independent final tests.

GLiNER uses its built-in regex/whitespace word splitter in both training and inference, replacing the checkpoint's original splitter explicitly. Cached source weights are not modified: a separate configuration and hard-linked weights are staged under `artifacts/gliner_training/assets`. Windows exceeding the token budget are split with overlap. Windows containing unsupported or crossing gold boundaries are excluded and counted; a rejection rate over 10% raises an error. External pretraining data overlap is not ruled out, so ready NER models remain additional experiments.

GLiNER LoRA uses rank 8, alpha 16, dropout 0.05 and attention query/value projections. Loss and gradients are checked for finite values; OOM batches are not silently skipped. Checkpoints include adapter and head weights and support resume. Final models have merged LoRA weights. Technical smoke results are stored separately and are not quality estimates.

Status: `experiments/artifacts/all_models_status.json`.
Results: `experiments/artifacts/all_models_results.json`.
Queue logs: `experiments/artifacts/all_models_stdout.log` and `all_models_stderr.log`.
The original ongoing XLM-R-large worker continues writing to `encoder_round3_stdout.log` and `encoder_round3_stderr.log`; subsequent workers write to the new queue logs.
