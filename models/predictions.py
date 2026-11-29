"""Model inference, ensemble handover, export checks and explicit Kaggle uploads."""

import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

from . import data
from . import metrics as scoring

# ruff: noqa: E402
# isort: split
import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)


def predict_docs(model, docs):
    """Collect GLiNER candidates with original-text offsets before thresholding."""
    model.eval()
    all_predictions = {}
    tokenizer = model.data_processor.transformer_tokenizer
    with torch.no_grad():
        for index, doc in enumerate(docs):
            candidates = {}
            for start, end in data.char_windows(
                doc["text"], tokenizer, min(224, int(model.config.max_len) - 32)
            ):
                with torch.autocast(
                    "cuda",
                    dtype=torch.bfloat16,
                    enabled=next(model.parameters()).is_cuda,
                ):
                    entities = model.predict_entities(
                        doc["text"][start:end], ["location"], threshold=0.05
                    )
                for ent in entities:
                    a, b = start + int(ent["start"]), start + int(ent["end"])
                    if doc["text"][a:b] != ent["text"]:
                        raise ValueError("Invalid prediction offset")
                    candidates[a, b] = max(
                        candidates.get((a, b), 0.0), float(ent["score"])
                    )
            all_predictions[doc["id"]] = [(a, b, s) for (a, b), s in candidates.items()]
            if (index + 1) % 128 == 0:
                print("PREDICT", index + 1, "/", len(docs), flush=True)
    return all_predictions


def predict_encoder(folder, docs, batch_size=1, cpu=False):
    """Reload an encoder and average its overlapping-window probabilities."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    tokenizer = data.load_ner_tokenizer(folder / "model")
    model = AutoModelForTokenClassification.from_pretrained(folder / "model")
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    rows, metadata, _ = data.encode_documents(
        docs, tokenizer, config["max_length"], config["stride"]
    )
    args = TrainingArguments(
        output_dir=str(folder / "inference"),
        per_device_eval_batch_size=batch_size,
        bf16=not cpu and torch.cuda.is_bf16_supported(),
        use_cpu=cpu,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        data_collator=DataCollatorForTokenClassification(
            tokenizer, pad_to_multiple_of=8
        ),
    )
    return scoring.merge_probabilities(
        trainer.predict(data.dataset(rows)).predictions, metadata
    )


def load_shared_documents():
    """Load identical validation texts and ordered Kaggle IDs for every model."""
    shared_directory = data.ROOT / "predictions/ensemble/shared"
    documents = {
        name: data.read_jsonl(shared_directory / f"{name}.jsonl")
        for name in ("development", "calibration")
    }
    test_frame = pd.read_csv(shared_directory / "test.csv", keep_default_na=False)
    documents["test"] = [
        {"id": str(row.text_id), "text": row.text, "spans": []}
        for row in test_frame.itertuples()
    ]
    return shared_directory, documents


def export(args):
    """Export validation/test predictions without replacing verified exports."""
    run_directory = Path(args.output) / "runs" / args.name
    result = data.read_json(run_directory / "result.json")
    export_directory = data.ROOT / "predictions/ensemble" / args.name
    if (export_directory / "metadata.json").exists():
        raise ValueError(
            "Verified export exists; use a new run name "
            "to preserve submitted predictions"
        )
    export_directory.mkdir(parents=True, exist_ok=True)
    shared_directory, documents = load_shared_documents()
    is_gliner = result["decoder"]["algorithm"] == "score_greedy_nonoverlap"
    model = None
    if is_gliner:
        from gliner import GLiNER

        model = GLiNER.from_pretrained(
            str(run_directory / "model"), local_files_only=True
        ).to("cpu" if args.cpu else "cuda")
    for split_name, split_documents in documents.items():
        predictions = (
            predict_docs(model, split_documents)
            if is_gliner
            else predict_encoder(run_directory, split_documents, 1, args.cpu)
        )
        prediction_rows = []
        for doc in split_documents:
            candidate_predictions = predictions.get(doc["id"], [])
            spans, scores = scoring.decode(
                doc["text"], candidate_predictions, **result["decoder"]
            )
            row = dict(
                id=doc["id"],
                text_sha256=hashlib.sha256(doc["text"].encode()).hexdigest(),
                spans=[
                    dict(start=a, end=b, confidence=s)
                    for (a, b), s in zip(spans, scores)
                ],
            )
            row["candidate_spans" if is_gliner else "tokens"] = [
                dict(
                    start=a,
                    end=b,
                    **(
                        {"confidence": float(v)} if is_gliner else {"probs": v.tolist()}
                    ),
                )
                for a, b, v in candidate_predictions
            ]
            prediction_rows.append(row)
        (export_directory / (split_name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prediction_rows),
            encoding="utf-8",
        )
        if split_name != "test":
            actual, _ = scoring.evaluate(
                split_documents, predictions, **result["decoder"]
            )
            for key in ["f1", "precision", "recall", "exact_span_f1"]:
                if abs(actual[key] - result["metrics"][split_name][key]) > 1e-8:
                    raise ValueError(
                        "Export differs from stored result: " + split_name + "." + key
                    )
        else:
            test_prediction_rows = prediction_rows
    with (export_directory / "submission.csv").open(
        "w", encoding="utf-8", newline=""
    ) as csv_stream:
        csv_writer = csv.DictWriter(csv_stream, fieldnames=["text_id", "locations"])
        csv_writer.writeheader()
        csv_writer.writerows(
            dict(
                text_id=d["id"],
                locations=json.dumps(
                    [d["text"][s["start"] : s["end"]] for s in row["spans"]],
                    ensure_ascii=False,
                ),
            )
            for d, row in zip(documents["test"], test_prediction_rows)
        )
    for name in ["config.json", "decoder.json", "result.json"]:
        shutil.copyfile(run_directory / name, export_directory / name)
    data.save_json(
        export_directory / "metadata.json",
        dict(
            type="gliner" if is_gliner else "bio",
            run_name=args.name,
            decoder=result["decoder"],
            shared_sha256={
                csv_stream.name: data.digest(csv_stream)
                for csv_stream in shared_directory.iterdir()
                if csv_stream.is_file()
            },
            submission_sha256=data.digest(export_directory / "submission.csv"),
            candidate_floor=0.05 if is_gliner else None,
        ),
    )


def verify_exports():
    """Reproduce stored metrics and verify hashes, IDs, offsets and probabilities."""
    export_root = data.ROOT / "predictions/ensemble"
    verified_models = []
    shared_directory, documents = load_shared_documents()
    for export_directory in sorted(export_root.iterdir()):
        if not (export_directory / "metadata.json").exists():
            continue
        metadata = data.read_json(export_directory / "metadata.json")
        saved_result = data.read_json(export_directory / "result.json")
        for name, digest in metadata["shared_sha256"].items():
            assert data.digest(shared_directory / name) == digest
        for split_name, split_documents in documents.items():
            prediction_rows = data.read_jsonl(
                export_directory / (split_name + ".jsonl")
            )
            assert [r["id"] for r in prediction_rows] == [
                document["id"] for document in split_documents
            ]
            normalized_counts = np.zeros(3, int)
            exact_span_counts = normalized_counts.copy()
            for document, prediction in zip(split_documents, prediction_rows):
                assert (
                    hashlib.sha256(document["text"].encode()).hexdigest()
                    == prediction["text_sha256"]
                )
                for span in prediction["spans"] + prediction.get(
                    "tokens", prediction.get("candidate_spans", [])
                ):
                    assert 0 <= span["start"] < span["end"] <= len(document["text"])
                    if "probs" in span:
                        assert (
                            len(span["probs"]) == 3
                            and all(np.isfinite(span["probs"]))
                            and min(span["probs"]) >= 0
                            and abs(sum(span["probs"]) - 1) < 1e-5
                        )
                    else:
                        assert 0 <= span["confidence"] <= 1
                normalized_counts += scoring.counts(
                    [document["text"][a:b] for a, b in document["spans"]],
                    [
                        document["text"][s["start"] : s["end"]]
                        for s in prediction["spans"]
                    ],
                )
                exact_span_counts += scoring.counts(
                    document["spans"],
                    [(s["start"], s["end"]) for s in prediction["spans"]],
                    tuple,
                )
            if split_name != "test":
                actual_metrics = dict(
                    scoring.from_counts(*normalized_counts),
                    exact_span_f1=scoring.from_counts(*exact_span_counts)["f1"],
                )
                for key in ["f1", "precision", "recall", "exact_span_f1"]:
                    assert (
                        abs(
                            actual_metrics[key]
                            - saved_result["metrics"][split_name][key]
                        )
                        < 1e-8
                    ), (export_directory.name, split_name, key)
        assert (
            data.digest(export_directory / "submission.csv")
            == metadata["submission_sha256"]
        )
        verified_models.append(export_directory.name)
    print(
        json.dumps(
            dict(verified_models=verified_models, count=len(verified_models)), indent=2
        )
    )


def submit(args):
    """Upload one explicitly authorized CSV and persist its Kaggle receipt."""
    if not args.allow_upload:
        raise ValueError("Specify --allow-upload for a Kaggle upload")
    from kaggle.api.kaggle_api_extended import KaggleApi

    export_csv = data.ROOT / "predictions/ensemble" / args.name / "submission.csv"
    submission_directory = (
        data.ROOT / "predictions/submissions" / Path(args.output).resolve().name
    )
    submission_directory.mkdir(parents=True, exist_ok=True)
    submission_csv = submission_directory / (args.name + ".csv")
    receipt_path = submission_directory / (args.name + "_kaggle.json")
    if not submission_csv.exists():
        shutil.copyfile(export_csv, submission_csv)
    submission_frame = pd.read_csv(submission_csv, keep_default_na=False)
    test_frame = pd.read_csv(Path(args.raw_data) / "test.csv", keep_default_na=False)
    assert (
        list(submission_frame.columns) == ["text_id", "locations"]
        and len(submission_frame) == 477
        and submission_frame.text_id.is_unique
        and submission_frame.text_id.tolist() == test_frame.text_id.tolist()
    )
    for encoded_locations in submission_frame.locations:
        locations = json.loads(encoded_locations)
        assert isinstance(locations, list) and all(
            isinstance(x, str) and x.strip() for x in locations
        )
    digest = data.digest(submission_csv)
    submission_record = data.read_json(receipt_path) if receipt_path.exists() else {}
    api = KaggleApi()
    api.authenticate()
    if submission_record and submission_record["sha256"] != digest:
        raise ValueError("Previously submitted file changed")
    competition = "kse-ua-location-extraction-2026"
    submission_marker = f"A4 compact {args.name} sha={digest[:12]}"
    if not submission_record:
        previous_submissions = [
            s
            for s in api.competition_submissions(competition)
            if submission_marker in str(s.description)
        ]
        response = (
            previous_submissions[0]
            if previous_submissions
            else api.competition_submit(
                str(submission_csv), submission_marker, competition, quiet=True
            )
        )
        if getattr(response, "ref", None) is None:
            raise RuntimeError("Check Kaggle acceptance before retrying")
        submission_record = dict(
            ref=response.ref,
            sha256=digest,
            file=str(submission_csv),
            competition=competition,
            marker=submission_marker,
        )
        data.save_json(receipt_path, submission_record)
    for _ in range(20):
        row = next(
            (
                s
                for s in api.competition_submissions(competition)
                if str(s.ref) == str(submission_record["ref"])
            ),
            None,
        )
        if row:
            score = getattr(row, "public_score", None)
            submission_record.update(
                status=str(row.status),
                public_score=float(score) if score not in [None, ""] else None,
            )
            data.save_json(receipt_path, submission_record)
            if (
                submission_record["public_score"] is not None
                or "ERROR" in submission_record["status"].upper()
            ):
                break
        time.sleep(10)
    if submission_record.get("public_score") is None:
        print(json.dumps(submission_record))
        return
    result_path = Path(args.output) / "runs" / args.name / "result.json"
    result = data.read_json(result_path)
    result.update(
        public_lb=submission_record.get("public_score"),
        kaggle_submission_ref=submission_record["ref"],
    )
    data.save_json(result_path, result)
    ledger = data.ROOT / "artifacts/leaderboard.csv"
    ledger_rows = list(csv.DictReader(ledger.open(encoding="utf-8-sig")))
    ledger_entry = dict(
        model=args.name,
        train_rows=result["train_rows"],
        development_f1=result["metrics"]["development"]["f1"],
        calibration_f1=result["metrics"]["calibration"]["f1"],
        public_lb=submission_record.get("public_score"),
        submission_ref=submission_record["ref"],
    )
    ledger_rows = [
        r
        for r in ledger_rows
        if str(r["submission_ref"]) != str(submission_record["ref"])
    ] + [ledger_entry]
    with ledger.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ledger_entry))
        writer.writeheader()
        writer.writerows(ledger_rows)
    print(json.dumps(submission_record))
