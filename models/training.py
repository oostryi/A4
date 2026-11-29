"""Encoder/GLiNER training, checkpoint compatibility and batch benchmarks."""

import gc
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from . import data, tracking
from . import metrics as scoring
from . import predictions as inference

# Initialize data's environment settings before importing training libraries.
# ruff: noqa: E402
# isort: split
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


def load_model(asset):
    """Load a pinned GLiNER asset and adapt its attention projections with LoRA."""
    from gliner import GLiNER
    from peft import LoraConfig, get_peft_model

    stage = (
        data.ROOT
        / "artifacts/gliner_training/assets"
        / asset["model"].replace("/", "__")
    )
    stage.mkdir(parents=True, exist_ok=True)
    for source in Path(asset["path"]).iterdir():
        target = stage / source.name
        if source.name == "gliner_config.json" or target.exists():
            continue
        if source.is_file():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    config = json.loads(
        (Path(asset["path"]) / "gliner_config.json").read_text(encoding="utf-8")
    )
    config["words_splitter_type"] = "whitespace"
    data.save_json(stage / "gliner_config.json", config)
    kwargs = dict(
        local_files_only=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        strict=True,
        cache_dir=r"D:/ai_lab_2/DL-assignment-2-cnn/tmp/a4_hf",
    )
    if asset["weight"] == "model.bf16.safetensors":
        kwargs.update(variant="bf16", dtype=torch.bfloat16)
    model = GLiNER.from_pretrained(str(stage), **kwargs)
    model.float()
    model.config.words_splitter_type = "whitespace"
    encoder = model.model.token_rep_layer.bert_layer.model
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False
    if hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    names = [
        name
        for name, module in encoder.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]
    candidates = [
        "q",
        "v",
        "query_proj",
        "value_proj",
        "query",
        "value",
        "q_proj",
        "v_proj",
    ]
    targets = [
        name for name in candidates if any(n.split(".")[-1] == name for n in names)
    ]
    if not targets:
        raise ValueError("No supported LoRA attention projections")
    adapted = get_peft_model(
        encoder,
        LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, target_modules=targets, bias="none"
        ),
    )
    model.model.token_rep_layer.bert_layer.model = adapted
    return model, targets


class LossTrainer(Trainer):
    """Train GLiNER and save the full LoRA state needed for checkpoint resume."""

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        target = model or self.model
        target.load_state_dict(
            torch.load(
                Path(resume_from_checkpoint) / "lora_full_state.pt",
                map_location="cpu",
                weights_only=True,
            )
        )

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        outputs = model(
            **inputs,
            reduction="mean",
            alpha=-1,
            gamma=0.0,
            negatives=1.0,
            masking="none",
        )
        loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("Non-finite GLiNER loss")
        return (loss, outputs) if return_outputs else loss

    def save_model(self, output_dir=None, _internal_call=False):
        path = Path(output_dir or self.args.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "lora_full_state.pt")
        torch.save(self.args, path / "training_args.bin")
        self.model.data_processor.transformer_tokenizer.save_pretrained(
            path / "tokenizer"
        )


class EncoderTrainer(Trainer):
    """Preserve per-document loss weighting across physical batch sizes."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if not model.training:
            result = super().compute_loss(
                model, inputs, return_outputs=return_outputs, **kwargs
            )
            loss = result[0] if return_outputs else result
            if (
                "labels" in inputs
                and bool((inputs["labels"] != -100).any())
                and not bool(torch.isfinite(loss))
            ):
                raise RuntimeError("Non-finite validation loss")
            return result
        batch = dict(inputs)
        labels = batch.pop("labels")
        outputs = model(**batch)
        loss = scoring.document_mean_token_loss(outputs.logits, labels)
        torch._assert_async(torch.isfinite(loss), "Non-finite loss")
        return (loss, outputs) if return_outputs else loss


def prepare_run_directory(args):
    """Create a run only when it cannot overwrite a completed experiment."""
    set_seed(args.seed)
    torch.set_num_threads(4)
    run_directory = Path(args.output) / "runs" / args.name
    run_directory.mkdir(parents=True, exist_ok=True)
    if (run_directory / "result.json").exists():
        raise ValueError("Completed run exists; use a new run name")
    if any((run_directory / "checkpoints").glob("checkpoint-*")) and not args.resume:
        raise ValueError("Checkpoint exists; use --resume or a new run name")
    return run_directory


def validate_resume_settings(args):
    """Reject changes that would silently alter a resumed optimization schedule."""
    if not args.resume:
        return
    saved = torch.load(
        Path(args.resume) / "training_args.bin", map_location="cpu", weights_only=False
    )
    expected = {
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.accumulation,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": args.scheduler,
        "num_train_epochs": args.epochs,
    }
    for name, requested in expected.items():
        recorded = getattr(saved, name)
        if name == "lr_scheduler_type":
            recorded = recorded.value
        if recorded != requested:
            raise ValueError(
                f"Cannot change {name} on resume: "
                f"checkpoint={recorded}, requested={requested}"
            )


def build_training_arguments(args, run_directory, *, encoder):
    """Keep optimizer, scheduler and logging defaults consistent across models."""
    parameters = {
        "output_dir": str(run_directory / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.accumulation,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "optim": args.optimizer,
        "lr_scheduler_type": args.scheduler,
        "warmup_ratio": 0.1,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "use_cpu": args.cpu,
        "logging_steps": 25,
        "disable_tqdm": True,
        "report_to": "wandb",
        "run_name": args.name,
        "seed": args.seed,
    }
    if encoder:
        parameters.update(
            {
                "per_device_eval_batch_size": 1,
                "eval_strategy": "epoch",
                "load_best_model_at_end": True,
                "metric_for_best_model": "f1",
                "max_grad_norm": 1.0,
                "bf16": not args.cpu and torch.cuda.is_bf16_supported(),
                "gradient_checkpointing": True,
                "gradient_checkpointing_kwargs": {"use_reentrant": False},
                "dataloader_num_workers": 0,
            }
        )
    else:
        parameters.update(
            {
                "bf16": not args.cpu,
                "remove_unused_columns": False,
            }
        )
    return TrainingArguments(**parameters)


def train(args):
    """Fine-tune an encoder, select its epoch, then calibrate the entity decoder."""
    run_directory = prepare_run_directory(args)
    if args.batch_size * args.accumulation != 16:
        raise ValueError("Use effective batch 16 for comparable experiments")
    prepared_directory = Path(args.output) / "prepared"
    dataset_identity = data.read_json(prepared_directory / "identity.json")
    if (
        dataset_identity.get("training_sha256")
        and data.digest(prepared_directory / "train.jsonl")
        != dataset_identity["training_sha256"]
    ):
        raise ValueError("Training hash mismatch")
    documents = {
        split_name: data.read_jsonl(prepared_directory / (split_name + ".jsonl"))
        for split_name in ["development", "calibration"]
    }
    seen_locations = {
        scoring.normalize(d["text"][a:b])
        for d in data.read_jsonl(prepared_directory / "train.jsonl")
        for a, b in d["spans"]
    }
    validate_resume_settings(args)
    run_config = {
        k: v
        for k, v in vars(args).items()
        if k not in ["action", "command", "resume", "cpu"]
    }
    data.save_json(run_directory / "config.json", run_config)
    data.save_json(
        run_directory / "provenance.json",
        dict(
            training_sha256=data.digest(prepared_directory / "train.jsonl"),
            validation_partition_sha256=data.digest(
                prepared_directory / "validation_partition.json"
            ),
            sources={
                f.name: data.digest(f) for f in (data.ROOT / "models").glob("*.py")
            },
        ),
    )
    data.save_json(run_directory / "seen_locations.json", sorted(seen_locations))
    os.environ["WANDB_DIR"] = str(run_directory.resolve())
    tokenizer = data.load_ner_tokenizer(args.model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=3,
        id2label={0: "O", 1: "B-LOC", 2: "I-LOC"},
        label2id={"O": 0, "B-LOC": 1, "I-LOC": 2},
    )
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    encoded_rows = {}
    window_metadata = {}
    for split_name, split_rows in documents.items():
        encoded_rows[split_name], window_metadata[split_name], _ = (
            data.encode_documents(split_rows, tokenizer, args.max_length, args.stride)
        )
    training_dataset = Dataset.from_generator(
        data.training_examples,
        gen_kwargs=dict(
            path=str(prepared_directory / "train.jsonl"),
            tokenizer=tokenizer,
            max_length=args.max_length,
            stride=args.stride,
            stats_path=str(run_directory / "train_alignment.json"),
        ),
        cache_dir=str(run_directory / "encoded_arrow"),
    )
    training_arguments = build_training_arguments(args, run_directory, encoder=True)

    def metric(pred):
        result, _ = scoring.evaluate(
            documents["development"],
            scoring.merge_probabilities(
                pred.predictions, window_metadata["development"]
            ),
        )
        return {
            key: result[key] for key in ["f1", "precision", "recall", "exact_span_f1"]
        }

    trainer = EncoderTrainer(
        model=model,
        args=training_arguments,
        train_dataset=training_dataset,
        eval_dataset=data.dataset(encoded_rows["development"]),
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(
            tokenizer, pad_to_multiple_of=8
        ),
        compute_metrics=metric,
        callbacks=[
            tracking.Diagnostics(run_directory, args.resume),
            EarlyStoppingCallback(early_stopping_patience=2),
        ],
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(str(run_directory / "model"))
    tokenizer.save_pretrained(run_directory / "model")
    trainer.compute_metrics = None
    predictions = {
        split_name: scoring.merge_probabilities(
            trainer.predict(data.dataset(split_rows)).predictions,
            window_metadata[split_name],
        )
        for split_name, split_rows in encoded_rows.items()
    }
    decoder, trials = scoring.tune(documents["calibration"], predictions["calibration"])
    data.save_json(
        run_directory / "decoder.json",
        dict(**decoder, trials=trials, selected_on="calibration"),
    )
    summaries = tracking.save_evaluation_metrics(
        run_directory, documents, predictions, decoder, seen_locations
    )
    training_documents = data.read_jsonl(prepared_directory / "train.jsonl")
    monitor_indices = np.random.default_rng(args.seed).choice(
        len(training_documents), min(256, len(training_documents)), replace=False
    )
    train_monitor_documents = [training_documents[int(i)] for i in monitor_indices]
    monitor_rows, monitor_metadata, _ = data.encode_documents(
        train_monitor_documents, tokenizer, args.max_length, args.stride
    )
    summaries["train_monitor"], _ = scoring.evaluate(
        train_monitor_documents,
        scoring.merge_probabilities(
            trainer.predict(data.dataset(monitor_rows)).predictions,
            monitor_metadata,
        ),
        **decoder,
    )
    data.save_json(
        run_directory / "result.json",
        dict(
            name=args.name,
            model=args.model,
            train_rows=dataset_identity["train_rows"],
            config=run_config,
            metrics=summaries,
            decoder=decoder,
            best_checkpoint=trainer.state.best_model_checkpoint,
            best_metric=trainer.state.best_metric,
            public_lb=None,
        ),
    )
    tracking.plots(run_directory)
    data.save_json(run_directory / "live_status.json", dict(status="complete"))
    print(json.dumps(summaries, indent=2))
    import wandb

    if wandb.run:
        wandb.finish()


def train_gliner(args):
    """Fine-tune GLiNER with LoRA and export the best development checkpoint."""
    run_directory = prepare_run_directory(args)
    validate_resume_settings(args)
    model_assets = data.read_json(data.ROOT / "artifacts/candidate_checks/assets.json")
    model_asset = next(
        model_asset
        for model_asset in model_assets
        if model_asset["model"] == args.model
    )
    model, lora_targets = load_model(model_asset)
    os.environ["WANDB_DIR"] = str(run_directory.resolve())
    prepared_directory = Path(args.output) / "prepared"
    if not prepared_directory.exists():
        prepared_directory = data.ROOT / "artifacts/screening/prepared"
    documents = {
        split_name: data.read_jsonl(prepared_directory / (split_name + ".jsonl"))
        for split_name in ["train", "development", "calibration"]
    }
    training_rows, alignment = data.examples(documents["train"], model)
    seen_locations = {
        scoring.normalize(d["text"][a:b])
        for d in documents["train"]
        for a, b in d["spans"]
    }
    data.save_json(
        run_directory / "config.json",
        dict(
            vars(args), train_mode="LoRA encoder + NER head", lora_targets=lora_targets
        ),
    )
    data.save_json(run_directory / "alignment.json", alignment)
    data.save_json(run_directory / "seen_locations.json", sorted(seen_locations))

    monitor = tracking.GLiNERDiagnostics(
        run_directory, documents["development"], seen_locations, args.resume
    )
    training_arguments = build_training_arguments(args, run_directory, encoder=False)
    trainer = LossTrainer(
        model=model,
        args=training_arguments,
        train_dataset=training_rows,
        data_collator=model._create_data_collator(),
        callbacks=[monitor],
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train(resume_from_checkpoint=args.resume or None)
    model.load_state_dict(
        torch.load(
            run_directory / "best_lora_state.pt", map_location="cpu", weights_only=True
        )
    )
    if args.cpu:
        model.cpu()
    else:
        model.cuda()
    predictions = {
        split_name: inference.predict_docs(model, documents[split_name])
        for split_name in ["development", "calibration"]
    }
    trials = [
        scoring.evaluate(
            documents["calibration"],
            predictions["calibration"],
            threshold=t,
            algorithm="score_greedy_nonoverlap",
        )[0]
        for t in [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    ]
    best_trial = max(trials, key=lambda x: (x["f1"], x["precision"]))
    decoder = {key: best_trial[key] for key in ["threshold", "algorithm"]}
    summaries = tracking.save_evaluation_metrics(
        run_directory, documents, predictions, decoder, seen_locations
    )
    model.model.token_rep_layer.bert_layer.model = (
        model.model.token_rep_layer.bert_layer.model.merge_and_unload()
    )
    model.save_pretrained(run_directory / "model")
    data.save_json(run_directory / "decoder.json", dict(**decoder, trials=trials))
    data.save_json(
        run_directory / "result.json",
        dict(
            name=args.name,
            model=args.model,
            train_rows=len(documents["train"]),
            metrics=summaries,
            decoder=decoder,
            public_lb=None,
        ),
    )
    tracking.plots(run_directory)
    import wandb

    if wandb.run:
        wandb.finish()


def benchmark(args):
    """Compare safe physical batches on a disposable model instance."""
    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
    )

    if args.cpu:
        raise ValueError("GPU benchmarking requires CUDA")
    set_seed(args.seed)
    torch.set_num_threads(4)
    model = (
        AutoModelForTokenClassification.from_pretrained(args.model, num_labels=3)
        .cuda()
        .train()
    )
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    tokenizer = data.load_ner_tokenizer(args.model)
    sample_documents = data.read_jsonl(Path(args.output) / "prepared/train.jsonl")[:256]
    encoded_rows, _, _ = data.encode_documents(
        sample_documents, tokenizer, args.max_length, args.stride
    )
    stress_case = max(encoded_rows, key=lambda r: len(r["input_ids"]))
    if len(stress_case["input_ids"]) < args.max_length:
        synthetic, _, _ = data.encode_documents(
            [dict(id="stress", text="Київ " * 1024, spans=[])],
            tokenizer,
            args.max_length,
            args.stride,
        )
        stress_case = max(synthetic, key=lambda r: len(r["input_ids"]))
    random_generator = np.random.default_rng(args.seed)
    benchmark_batches = [
        [encoded_rows[int(i)] for i in random_generator.choice(len(encoded_rows), 16)]
        for _ in range(4)
    ]
    collate_batch = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    candidate_results = []

    def step(batch_documents, microbatch_size):
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, 16, microbatch_size):
            batch = {
                k: v.cuda()
                for k, v in collate_batch(
                    batch_documents[start : start + microbatch_size]
                ).items()
            }
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = scoring.document_mean_token_loss(
                    model(**batch).logits, labels
                ) / (16 // microbatch_size)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite benchmark loss")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    for microbatch_size in [1, 2, 4, 8, 16]:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            step([stress_case] * 16, microbatch_size)
            torch.cuda.synchronize()
            free, _ = torch.cuda.mem_get_info()
            if free < 768 * 2**20:
                candidate_results.append(
                    dict(batch=microbatch_size, status="insufficient_headroom")
                )
                continue
            step(benchmark_batches[0], microbatch_size)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for batch_documents in benchmark_batches[1:]:
                step(batch_documents, microbatch_size)
            torch.cuda.synchronize()
            candidate_results.append(
                dict(
                    batch=microbatch_size,
                    status="passed",
                    examples_per_second=48 / (time.perf_counter() - started),
                )
            )
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            candidate_results.append(dict(batch=microbatch_size, status="oom"))
    successful_candidates = [r for r in candidate_results if r["status"] == "passed"]
    if not successful_candidates:
        raise RuntimeError("No safe batch found")
    report = dict(
        selected=max(successful_candidates, key=lambda r: r["examples_per_second"]),
        candidates=candidate_results,
        benchmark_updates_discarded=True,
    )
    data.save_json(Path(args.output) / "benchmark.json", report)
    print(json.dumps(report, indent=2))


@contextmanager
def gpu_lease(label):
    """Serialize project GPU jobs using an operating-system file lock."""
    root = Path(__file__).resolve().parents[1] / "artifacts"
    root.mkdir(exist_ok=True)
    path = root / "gpu.lock"
    stream = path.open("a+b")
    stream.seek(0, 2)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    while True:
        try:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except (OSError, BlockingIOError):
            time.sleep(2)
    owner = root / "gpu_owner.json"
    owner.write_text(
        json.dumps(dict(pid=os.getpid(), label=label, started=time.time())),
        encoding="utf-8",
    )
    try:
        yield
    finally:
        owner.write_text(json.dumps(dict(pid=None, label="idle")), encoding="utf-8")
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()
