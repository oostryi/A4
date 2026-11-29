"""Single entry point: python models/run.py --help or python -m models.run."""

import argparse
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ruff: noqa: E402
from models import data, tracking, training
from models import predictions as inference


def parse_arguments() -> argparse.Namespace:
    """Define the public CLI in one place, without starting any experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "encoder",
            "gliner",
            "export",
            "submit",
            "benchmark",
            "verify-exports",
            "metrics",
            "queue",
        ],
    )
    parser.add_argument(
        "action", nargs="?", choices=["train", "submission"], default="train"
    )
    for name, default in [
        ("output", "artifacts/expanded_50k_from_24k"),
        ("model", "FacebookAI/xlm-roberta-large"),
        ("name", "new_run"),
        ("raw-data", "D:/A3/A3/data"),
        ("resume", ""),
        ("manifest", ""),
    ]:
        parser.add_argument("--" + name, default=default)
    for name, default, kind in [
        ("batch-size", 1, int),
        ("accumulation", 16, int),
        ("epochs", 3.0, float),
        ("lr", 2e-5, float),
        ("weight-decay", 0.01, float),
        ("max-length", 256, int),
        ("stride", 64, int),
        ("seed", 42, int),
    ]:
        parser.add_argument("--" + name, type=kind, default=default)
    parser.add_argument(
        "--optimizer",
        choices=["adamw_torch_fused", "adamw_torch", "adafactor"],
        default="adamw_torch_fused",
    )
    parser.add_argument(
        "--scheduler",
        choices=["linear", "cosine", "constant_with_warmup"],
        default="linear",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--allow-upload", action="store_true")
    return parser.parse_args()


def main():
    """Dispatch explicit experiment commands; uploads are excluded from queues."""
    os.chdir(data.ROOT)
    args = parse_arguments()
    if args.command == "verify-exports":
        inference.verify_exports()
        return
    if args.command == "metrics":
        tracking.metrics()
        return
    if args.command == "queue":
        for job in data.read_json(Path(args.manifest)):
            if job["args"][0] not in ["encoder", "gliner", "benchmark"]:
                raise ValueError("Queue supports training and benchmarks only")
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), *job["args"]],
                check=True,
            )
        return
    if args.command == "submit":
        inference.submit(args)
        return
    gpu_context = (
        nullcontext()
        if args.cpu
        else training.gpu_lease(args.command + " " + args.name)
    )
    with gpu_context:
        if args.command == "benchmark":
            training.benchmark(args)
        elif args.command == "gliner":
            training.train_gliner(args)
        elif args.command == "export" or args.action == "submission":
            inference.export(args)
        else:
            training.train(args)


if __name__ == "__main__":
    main()
