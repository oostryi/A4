"""Training history, gradient diagnostics, plots and leaderboard comparisons."""

import csv
import json
import os
from pathlib import Path

from . import data
from . import metrics as scoring
from . import predictions as inference

# ruff: noqa: E402
# isort: split
import numpy as np
import torch
from transformers import TrainerCallback


class Diagnostics(TrainerCallback):
    """Persist training history, gradient norms and resumable stop requests."""

    def __init__(self, run_directory, resume=None):
        self.run_directory = run_directory
        self.logs = []
        self.gradients = []
        if resume:
            resume_step = data.read_json(Path(resume) / "trainer_state.json")[
                "global_step"
            ]
            for filename, attribute in [
                ("history.json", "logs"),
                ("gradient_flow.json", "gradients"),
            ]:
                if (run_directory / filename).exists():
                    setattr(
                        self,
                        attribute,
                        [
                            r
                            for r in data.read_json(run_directory / filename)
                            if r.get("step", 0) <= resume_step
                        ],
                    )

    def on_train_begin(self, args, state, control, **kwargs):
        data.save_json(
            self.run_directory / "training_budget.json",
            dict(
                step=state.global_step,
                max_steps=state.max_steps,
                batch_size=args.per_device_train_batch_size,
                accumulation=args.gradient_accumulation_steps,
                bf16=args.bf16,
            ),
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.logs.append(dict(logs or {}, step=state.global_step, epoch=state.epoch))
        data.save_json(self.run_directory / "history.json", self.logs)
        data.save_json(
            self.run_directory / "live_status.json",
            dict(
                status="training",
                pid=os.getpid(),
                step=state.global_step,
                max_steps=state.max_steps,
                logs=logs or {},
            ),
        )

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if state.global_step % 50:
            return
        layer_gradients = {}
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                layer_gradients.setdefault(".".join(name.split(".")[:4]), []).append(
                    parameter.grad.detach().float().norm()
                )
        gradient_norms = {
            attribute: float(torch.stack(gradients).mean())
            for attribute, gradients in layer_gradients.items()
        }
        if not all(np.isfinite(list(gradient_norms.values()))):
            raise RuntimeError("Non-finite gradients")
        self.gradients.append(dict(step=state.global_step, layers=gradient_norms))
        data.save_json(self.run_directory / "gradient_flow.json", self.gradients)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step and state.global_step % 1000 == 0:
            control.should_save = True
        if (self.run_directory / "STOP_AND_SAVE").exists():
            control.should_save = True
            control.should_training_stop = True
            control.should_evaluate = False
        return control

    def on_save(self, args, state, control, **kwargs):
        if (self.run_directory / "STOP_AND_SAVE").exists():
            data.save_json(
                self.run_directory / "live_status.json",
                dict(
                    status="paused", step=state.global_step, max_steps=state.max_steps
                ),
            )
            raise SystemExit(2)


class GLiNERDiagnostics(Diagnostics):
    """Select the best LoRA state using development F1 after each epoch."""

    def __init__(
        self, run_directory, development_documents, seen_locations, resume=None
    ):
        super().__init__(run_directory, resume)
        self.development_documents = development_documents
        self.seen_locations = seen_locations
        best_epoch_path = run_directory / "best_epoch.json"
        self.best_f1 = (
            data.read_json(best_epoch_path)["f1"] if best_epoch_path.exists() else -1.0
        )

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        predictions = inference.predict_docs(model, self.development_documents)
        scores, _ = scoring.evaluate(
            self.development_documents,
            predictions,
            algorithm="score_greedy_nonoverlap",
            seen=self.seen_locations,
        )
        self.on_log(
            args,
            state,
            control,
            {f"eval_{name}": scores[name] for name in ("f1", "precision", "recall")},
        )
        if scores["f1"] > self.best_f1:
            self.best_f1 = scores["f1"]
            torch.save(model.state_dict(), self.run_directory / "best_lora_state.pt")
            data.save_json(
                self.run_directory / "best_epoch.json",
                {
                    "f1": self.best_f1,
                    "epoch": state.epoch,
                    "step": state.global_step,
                },
            )
        model.train()


def save_evaluation_metrics(
    run_directory, documents, predictions, decoder, seen_locations
):
    """Evaluate the supplied splits and save their entity-level error records."""
    summaries = {}
    for split_name, split_predictions in predictions.items():
        summaries[split_name], errors = scoring.evaluate(
            documents[split_name], split_predictions, seen=seen_locations, **decoder
        )
        data.save_json(run_directory / f"{split_name}_errors.json", errors)
    return summaries


def plots(folder):
    """Save training and gradient plots under the central figures directory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logs = json.loads((folder / "history.json").read_text(encoding="utf-8"))
    target = (
        data.ROOT
        / "figures/artifacts"
        / folder.resolve().relative_to(data.ROOT / "artifacts")
    )
    target.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, keys in zip(axes, [["loss", "eval_loss"], ["eval_f1"], ["learning_rate"]]):
        for key in keys:
            points = [r for r in logs if key in r]
            ax.plot([r["step"] for r in points], [r[key] for r in points], label=key)
        ax.legend()
        ax.set_xlabel("Optimizer step")
    fig.savefig(target / "learning_curves.png", dpi=160)
    plt.close(fig)
    gradients = json.loads((folder / "gradient_flow.json").read_text(encoding="utf-8"))
    if gradients:
        names = sorted({k for row in gradients for k in row["layers"]})
        values = np.array(
            [[row["layers"].get(k, np.nan) for row in gradients] for k in names]
        )
        fig, ax = plt.subplots(
            figsize=(11, max(4, len(names) * 0.2)), layout="constrained"
        )
        image = ax.imshow(np.log10(np.maximum(values, 1e-12)), aspect="auto")
        fig.colorbar(image, ax=ax, label="log10 gradient norm")
        ax.set_yticks(range(len(names)), names, fontsize=6)
        fig.savefig(target / "gradient_flow.png", dpi=160)
        plt.close(fig)


def metrics():
    """Compute descriptive local/Public correlations from verified submission pairs."""
    from scipy.stats import pearsonr, spearmanr

    ledger = list(
        csv.DictReader(
            (data.ROOT / "artifacts/leaderboard.csv").open(encoding="utf-8-sig")
        )
    )
    paired_results = []
    for ledger_row in ledger:
        receipt_paths = list(
            (data.ROOT / "predictions/submissions").rglob(
                ledger_row["model"] + "_kaggle.json"
            )
        )
        assert len(receipt_paths) == 1
        submission_receipt = data.read_json(receipt_paths[0])
        assert (
            str(submission_receipt["ref"]) == ledger_row["submission_ref"]
            and data.digest(data.resolve_path(submission_receipt["file"]))
            == submission_receipt["sha256"]
        )
        result_paths = [
            f
            for f in (data.ROOT / "artifacts").rglob("result.json")
            if f.parent.name == ledger_row["model"] and f.parent.parent.name == "runs"
        ]
        assert len(result_paths) == 1
        run_result = data.read_json(result_paths[0])
        paired_results.append(
            dict(
                model=ledger_row["model"],
                public=float(ledger_row["public_lb"]),
                **{
                    part + "." + metric_name: run_result["metrics"][part][metric_name]
                    for part in ["development", "calibration"]
                    for metric_name in [
                        "f1",
                        "precision",
                        "recall",
                        "exact_span_f1",
                        "macro_f1",
                    ]
                },
            )
        )
    public_scores = [m["public"] for m in paired_results]
    correlation_statistics = {}
    for metric_name in paired_results[0]:
        if metric_name not in ["model", "public"]:
            correlation_statistics[metric_name] = dict(
                spearman=float(
                    spearmanr(
                        [m[metric_name] for m in paired_results], public_scores
                    ).statistic
                ),
                pearson=float(
                    pearsonr(
                        [m[metric_name] for m in paired_results], public_scores
                    ).statistic
                ),
            )
    report = dict(
        models=paired_results,
        statistics=correlation_statistics,
        warning=(
            "Retrospective related experiments; "
            "correlation does not guarantee Public improvement."
        ),
    )
    data.save_json(data.ROOT / "artifacts/analysis/compact_correlations.json", report)
    print(json.dumps(correlation_statistics, indent=2))
