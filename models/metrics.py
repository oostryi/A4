"""Competition-compatible scoring, entity decoding and calibration."""

import re
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F


def normalize(text: str) -> str:
    # Preserve the competition's literal regex, including its missing interpolation.
    """Reproduce the published normalizer literally, including its regex quirks."""
    text = re.sub(r"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\d", "", text)
    text = re.sub(r"\b\w\b\s?", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def counts(gold, predicted, process=normalize):
    """Count normalized unique surface forms within one document."""
    g, p = set(map(process, gold)), set(map(process, predicted))
    return len(g & p), len(p - g), len(g - p)


def from_counts(tp, fp, fn):
    """Calculate micro precision, recall and F1 with the established empty-set rules."""
    precision = tp / (tp + fp) if tp + fp else float(tp + fn == 0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    return dict(
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        precision=precision,
        recall=recall,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
    )


def merge_probabilities(logits, metadata):
    """Average softmax probabilities for source tokens shared by overflow windows."""
    result = defaultdict(dict)
    for values, meta in zip(logits, metadata):
        values = np.asarray(values[: len(meta["offsets"])], dtype=np.float64)
        values = np.exp(values - values.max(axis=-1, keepdims=True))
        values /= values.sum(axis=-1, keepdims=True)
        for pair, probability in zip(meta["offsets"], values):
            a, b = map(int, pair)
            if a == b:
                continue
            sums, n = result[meta["doc_id"]].get((a, b), (np.zeros(3), 0))
            result[meta["doc_id"]][a, b] = (sums + probability, n + 1)
    return {
        key: [(a, b, s / n) for (a, b), (s, n) in sorted(rows.items())]
        for key, rows in result.items()
    }


def decode(text, rows, threshold=0.5, algorithm="bio"):
    """Decode BIO probabilities or greedily select scored GLiNER spans."""
    if algorithm == "score_greedy_nonoverlap":
        selected = []
        for a, b, score in sorted(rows, key=lambda x: -x[2]):
            if score >= threshold and not any(a < d and b > c for c, d, _ in selected):
                selected.append((a, b, score))
        selected.sort()
        return [(a, b) for a, b, _ in selected], [s for _, _, s in selected]
    spans, probabilities = [], []
    active, scores = None, []

    def close():
        if active is not None and np.mean(scores) >= threshold:
            a, b = active
            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b - 1].isspace():
                b -= 1
            if a < b:
                spans.append((a, b))
                probabilities.append(float(np.mean(scores)))

    for a, b, p in rows:
        tag = int(np.argmax(p))
        if tag == 0:
            close()
            active, scores = None, []
            continue
        gap = text[active[1] : a] if active else ""
        split = active is None or (tag == 1 and algorithm != "merge_adjacent")
        if active and (a > active[1] and not gap.isspace()):
            split = True
        if active and algorithm == "line_safe" and ("\n" in gap or "\r" in gap):
            split = True
        if split:
            close()
            active, scores = (a, b), [p[1] + p[2]]
        else:
            active = (active[0], max(active[1], b))
            scores.append(p[1] + p[2])
    close()
    return spans, probabilities


def evaluate(docs, merged, threshold=0.5, algorithm="bio", seen=None):
    """Measure entity sets and exact spans without changing the supplied decoder."""
    totals = np.zeros(3, dtype=np.int64)
    span_totals = totals.copy()
    macro, exact, negatives, false_positive_negatives = [], 0, 0, 0
    slices = {
        "seen": np.zeros(3, dtype=np.int64),
        "unseen": np.zeros(3, dtype=np.int64),
    }
    errors = []
    for doc in docs:
        text = doc["text"]
        gold = [text[a:b] for a, b in doc["spans"]]
        spans, confidence = decode(
            text, merged.get(doc["id"], []), threshold, algorithm
        )
        predicted = [text[a:b] for a, b in spans]
        local = counts(gold, predicted)
        totals += local
        span_totals += counts(doc["spans"], spans, tuple)
        macro.append(from_counts(*local)["f1"])
        exact += set(map(normalize, gold)) == set(map(normalize, predicted))
        if not gold:
            negatives += 1
            false_positive_negatives += bool(predicted)
        if seen is not None:
            for name in slices:
                predicate = (
                    (lambda s: normalize(s) in seen)
                    if name == "seen"
                    else (lambda s: normalize(s) not in seen)
                )
                slices[name] += counts(
                    list(filter(predicate, gold)), list(filter(predicate, predicted))
                )
        if local[1] or local[2]:
            errors.append(
                dict(
                    id=doc["id"],
                    text=text,
                    gold=gold,
                    predicted=predicted,
                    gold_spans=doc["spans"],
                    predicted_spans=spans,
                    confidence=confidence,
                    tp=local[0],
                    fp=local[1],
                    fn=local[2],
                )
            )
    summary = dict(
        **from_counts(*totals),
        exact_span_f1=from_counts(*span_totals)["f1"],
        macro_f1=float(np.mean(macro)),
        exact_set_accuracy=exact / len(docs),
        empty_text_fp_rate=false_positive_negatives / negatives if negatives else None,
        rows=len(docs),
        threshold=threshold,
        algorithm=algorithm,
    )
    if seen is not None:
        summary["novelty"] = {k: from_counts(*v) for k, v in slices.items()}
    return summary, errors


def tune(docs, merged):
    """Choose a decoder on calibration only, breaking F1 ties by precision."""
    trials = []
    for algorithm in ["bio", "merge_adjacent", "line_safe"]:
        for threshold in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            summary, _ = evaluate(docs, merged, threshold, algorithm)
            trials.append(summary)
    best = max(trials, key=lambda r: (r["f1"], r["precision"]))
    return {k: best[k] for k in ["threshold", "algorithm"]}, trials


def document_mean_token_loss(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Give each document equal weight while ignoring padding and masked labels."""
    losses = F.cross_entropy(
        logits.float().transpose(1, 2), labels, reduction="none", ignore_index=-100
    )
    lengths = (labels != -100).sum(-1)
    per_doc = losses.sum(-1) / lengths.clamp_min(1)
    active = (lengths > 0).to(per_doc.dtype)
    return (per_doc * active).sum() / active.sum().clamp_min(1)
