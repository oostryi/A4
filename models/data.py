"""Dataset I/O, frozen splits, tokenizer offsets and NER training examples."""

import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# Set these before importing the ML stack, including when used from the CLI.
# ruff: noqa: E402
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("WANDB_MODE", "offline")
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import sentencepiece as spm
from datasets import Dataset
from transformers import AddedToken, AutoTokenizer, PreTrainedTokenizer

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: str | Path) -> Any:
    """Read one UTF-8 JSON document without changing newline or normalization rules."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path: str | Path) -> str:
    """Return a file SHA-256 for data identity and submission verification."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: str | Path, value: Any) -> None:
    """Write JSON atomically so an interrupted save does not leave partial metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temp.replace(path)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read documents in their stored order; offsets refer to these exact strings."""
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def dataset(rows, training=False):
    """Build a Hugging Face dataset, optionally excluding fully ignored windows."""
    if training:
        rows = [r for r in rows if any(t != -100 for t in r["labels"])]
    return Dataset.from_list(rows)


class LibertaOffsets(PreTrainedTokenizer):
    """Adapt SentencePiece to Unicode character offsets and overflow windows."""

    vocab_files_names = {"vocab_file": "spm.model"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, **kwargs):
        self.vocab_file = str(vocab_file)
        self.sp_model = spm.SentencePieceProcessor(model_file=str(vocab_file))
        super().__init__(
            unk_token="<unk>",
            pad_token="<pad>",
            cls_token="<cls>",
            sep_token="<sep>",
            bos_token="<cls>",
            eos_token="<sep>",
            mask_token=AddedToken("<mask>", lstrip=True),
            **kwargs,
        )

    @property
    def vocab_size(self):
        return self.sp_model.get_piece_size()

    def get_vocab(self):
        return {self.sp_model.id_to_piece(i): i for i in range(self.vocab_size)}

    def _tokenize(self, text):
        return self.sp_model.encode(text, out_type=str)

    def _convert_token_to_id(self, token):
        return self.sp_model.piece_to_id(token)

    def _convert_id_to_token(self, index):
        return self.sp_model.id_to_piece(index)

    def convert_tokens_to_string(self, tokens):
        return self.sp_model.decode(tokens)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        return (
            [self.cls_token_id]
            + token_ids_0
            + [self.sep_token_id]
            + ([] if token_ids_1 is None else token_ids_1 + [self.sep_token_id])
        )

    def save_vocabulary(self, save_directory, filename_prefix=None):
        import shutil

        path = Path(save_directory) / (
            (filename_prefix + "-" if filename_prefix else "") + "spm.model"
        )
        if path.resolve() != Path(self.vocab_file).resolve():
            shutil.copyfile(self.vocab_file, path)
        return (str(path),)

    def __call__(self, text, *args, **kwargs):
        if not kwargs.get("return_offsets_mapping"):
            return super().__call__(text, *args, **kwargs)
        if not isinstance(text, str):
            raise ValueError("Offset wrapper expects one original text")
        try:
            proto = self.sp_model.encode(text, return_type="proto")
        except TypeError:
            proto = self.sp_model.encode(text, out_type="immutable_proto")
        ids = [p.id for p in proto.pieces]
        # New SentencePiece proto exposes UTF-8 byte positions, while our gold
        # spans and Python slicing use Unicode code points.
        byte_to_char = {0: 0}
        position = 0
        for index, char in enumerate(text):
            position += len(char.encode("utf-8"))
            byte_to_char[position] = index + 1
        # Determine units for the entire sequence; choosing units per piece can
        # mix byte and character offsets on empty or repeated surfaces.
        direct = [(p.begin, p.end) for p in proto.pieces]
        direct_valid = all(
            0 <= a <= b <= len(text) and text[a:b] == p.surface
            for p, (a, b) in zip(proto.pieces, direct)
        )
        if direct_valid:
            offsets = direct
        else:
            if any(
                p.begin not in byte_to_char or p.end not in byte_to_char
                for p in proto.pieces
            ):
                raise ValueError("Non-character SentencePiece byte boundary")
            offsets = [
                (byte_to_char[p.begin], byte_to_char[p.end]) for p in proto.pieces
            ]
        if ids != super().__call__(text, add_special_tokens=False)["input_ids"]:
            raise ValueError("Special-token text requires explicit offset alignment")
        for piece, (a, b) in zip(proto.pieces, offsets):
            if text[a:b] != piece.surface:
                raise ValueError("SentencePiece offset unit mismatch")
        width = kwargs.get("max_length", 256) - 2
        stride = kwargs.get("stride", 64)
        if not 0 <= stride < width:
            raise ValueError("Invalid window stride")
        rows = []
        masks = []
        positions = []
        for a in range(0, max(1, len(ids)), width - stride):
            b = min(a + width, len(ids))
            row = [self.cls_token_id] + ids[a:b] + [self.sep_token_id]
            rows.append(row)
            masks.append([1] * len(row))
            positions.append([(0, 0)] + offsets[a:b] + [(0, 0)])
            if b == len(ids):
                break
        return dict(input_ids=rows, attention_mask=masks, offset_mapping=positions)


def load_ner_tokenizer(model, cache_dir=None):
    """Use the custom adapter only for LiBERTa, not every SentencePiece model."""
    path = Path(model)
    config_path = path / "tokenizer_config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {}
    )
    is_liberta = (
        "liberta" in str(config.get("tokenizer_class", "")).lower()
        or "liberta" in json.dumps(config.get("auto_map", {})).lower()
    )
    if (path / "spm.model").exists() and is_liberta:
        return LibertaOffsets(path / "spm.model", model_max_length=8192)
    return AutoTokenizer.from_pretrained(model, cache_dir=cache_dir, use_fast=True)


def encode_document(doc, tokenizer, max_length=256, stride=64):
    """Align LOC character spans to BIO labels and supervise overlap tokens once."""
    encoded = tokenizer(
        doc["text"],
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        padding=False,
    )
    # Some byte-level pieces include a preceding space in their offsets.
    for offsets in encoded["offset_mapping"]:
        for i, (a, b) in enumerate(offsets):
            while a < b and doc["text"][a].isspace():
                a += 1
            offsets[i] = (a, b)
    windows, metadata = [], []
    # Byte-level tokenizers may have multiple pieces at identical char offsets.
    unique = sorted(
        {
            tuple(pair)
            for offsets in encoded["offset_mapping"]
            for pair in offsets
            if pair[1] > pair[0]
        }
    )
    tags = {pair: 0 for pair in unique}
    compatible, incompatible = 0, 0
    previous_end = -1
    for a, b in sorted(doc.get("spans", [])):
        if not (0 <= a < b <= len(doc["text"])) or a < previous_end:
            raise ValueError(f'Invalid/overlapping gold spans: {doc["id"]}')
        previous_end = b
        while a < b and doc["text"][a].isspace():
            a += 1
        while b > a and doc["text"][b - 1].isspace():
            b -= 1
        hits = [p for p in unique if p[0] < b and p[1] > a]
        if (
            not hits
            or hits[0][0] != a
            or max(p[1] for p in hits) != b
            or any(p[0] < a or p[1] > b for p in hits)
        ):
            incompatible += 1
            for p in hits:
                tags[p] = -100
            continue
        compatible += 1
        for i, p in enumerate(hits):
            tags[p] = 1 if i == 0 else 2
    seen = set()
    for wi, offsets in enumerate(encoded["offset_mapping"]):
        labels = []
        for p in map(tuple, offsets):
            labels.append(tags[p] if p[1] > p[0] and p not in seen else -100)
            if p[1] > p[0]:
                seen.add(p)
        item = {k: encoded[k][wi] for k in ["input_ids", "attention_mask"]}
        if "token_type_ids" in encoded:
            item["token_type_ids"] = encoded["token_type_ids"][wi]
        item["labels"] = labels
        windows.append(item)
        metadata.append(dict(doc_id=doc["id"], offsets=offsets))
    return (
        windows,
        metadata,
        dict(compatible=compatible, incompatible=incompatible, windows=len(windows)),
    )


def encode_documents(docs, tokenizer, max_length=256, stride=64):
    """Encode a document collection while retaining per-window source offsets."""
    rows, metadata = [], []
    counts = dict(compatible=0, incompatible=0, windows=0, unsupervised_windows=0)
    for doc in docs:
        encoded, meta, stats = encode_document(doc, tokenizer, max_length, stride)
        rows.extend(encoded)
        metadata.extend(meta)
        for k, value in stats.items():
            counts[k] += value
        counts["unsupervised_windows"] += sum(
            all(t == -100 for t in r["labels"]) for r in encoded
        )
    return rows, metadata, counts


def training_examples(path, tokenizer, max_length, stride, stats_path):
    """Stream supervised training windows and record alignment statistics."""
    totals = dict(compatible=0, incompatible=0, windows=0, unsupervised_windows=0)
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            doc = json.loads(line)
            rows, _, stats = encode_document(doc, tokenizer, max_length, stride)
            for k, v in stats.items():
                totals[k] += v
            for row in rows:
                if any(t != -100 for t in row["labels"]):
                    yield row
                else:
                    totals["unsupervised_windows"] += 1
    save_json(stats_path, totals)


def char_windows(text, tokenizer, max_tokens):
    """Create overlapping character chunks within the GLiNER tokenizer budget."""
    words = list(re.finditer(r"\S+", text))
    result = []
    for i in range(0, max(1, len(words)), 64):
        a = words[i].start() if words else 0
        b = words[min(i + 96, len(words)) - 1].end() if words else len(text)
        pending = [(a, b)]
        while pending:
            start, end = pending.pop(0)
            length = len(
                tokenizer(text[start:end], add_special_tokens=True)["input_ids"]
            )
            if length <= max_tokens:
                result.append((start, end))
            elif end - start > 16:
                mid = (start + end) // 2
                overlap = min(32, (end - start) // 8)
                pending.extend([(start, mid + overlap), (mid - overlap, end)])
            else:
                raise ValueError(
                    "Unrepresentable short chunk exceeds GLiNER token limit"
                )
        if i + 96 >= len(words):
            break
    return result


def examples(docs, model):
    """Convert character annotations to aligned GLiNER word-span training windows."""
    tokenizer = model.data_processor.transformer_tokenizer
    rows = []
    stats = dict(
        source_documents=len(docs), windows=0, excluded_unaligned=0, excluded_crossing=0
    )
    for doc in docs:
        for start, end in char_windows(
            doc["text"], tokenizer, min(224, int(model.config.max_len) - 32)
        ):
            stats["windows"] += 1
            if any(
                a < end and b > start and not start <= a < b <= end
                for a, b in doc["spans"]
            ):
                stats["excluded_crossing"] += 1
                continue
            text = doc["text"][start:end]
            pieces = list(model.data_processor.words_splitter(text))
            if not pieces:
                continue
            starts = {a: i for i, (_, a, b) in enumerate(pieces)}
            ends = {b: i for i, (_, a, b) in enumerate(pieces)}
            labels = []
            invalid = False
            for a, b in doc["spans"]:
                if not start <= a < b <= end:
                    continue
                if a - start not in starts or b - start not in ends:
                    invalid = True
                    break
                i, j = starts[a - start], ends[b - start]
                if j - i + 1 > model.config.max_width:
                    invalid = True
                    break
                labels.append((i, j, "location"))
            if invalid:
                stats["excluded_unaligned"] += 1
                continue
            rows.append(
                dict(
                    tokenized_text=[p[0] for p in pieces],
                    ner=labels,
                    ner_labels=["location"],
                )
            )
    stats["training_windows"] = len(rows)
    if not rows:
        raise ValueError("No valid training windows")
    # Do not silently train on a severely incompatible label conversion.
    if (stats["excluded_unaligned"] + stats["excluded_crossing"]) / max(
        1, stats["windows"]
    ) > 0.1:
        raise ValueError(
            "More than 10% of windows have unsupported entity boundaries: " + str(stats)
        )
    return rows, stats


def resolve_path(value):
    """Resolve historical receipt paths after the artifact-directory reorganization."""
    path = Path(value)
    if path.exists():
        return path
    text = str(value).replace("\\", "/").replace("experiments/artifacts/", "artifacts/")
    if "/artifacts/" in text and "/submissions/" in text:
        phase, tail = text.split("/artifacts/", 1)[1].split("/submissions/", 1)
        return ROOT / "predictions/submissions" / phase / tail
    return Path(text)


def canonical(text):
    return " ".join(text.lower().split())


def read_validation(path):
    # Git/Windows can convert embedded LF to CRLF without updating stored offsets.
    """Validate stored character annotations, including CRLF-safe text loading."""
    with Path(path).open(encoding="utf-8", newline=None) as stream:
        frame = pd.read_csv(stream, keep_default_na=False)
    docs = []
    for row in frame.itertuples():
        spans = [tuple(s) for s in ast.literal_eval(row.spans)]
        locations = ast.literal_eval(row.locations)
        if len(spans) != len(locations):
            raise ValueError("Span/location count mismatch")
        for (a, b), location in zip(spans, locations):
            if not (0 <= a < b <= len(row.text)) or row.text[a:b] != location:
                raise ValueError(f"Corrupt validation offsets in text {row.text_id}")
        docs.append(
            dict(
                id=f"val:{row.text_id}",
                text=row.text,
                spans=spans,
                language=row.language,
            )
        )
    if len({d["id"] for d in docs}) != len(docs):
        raise ValueError("Repeated validation IDs")
    return docs


def partition_validation(docs, path, seed=42):
    # Group identical normalized posts; stratify by language and LOC presence.
    """Freeze duplicate-grouped splits stratified by language and LOC presence."""
    groups = {}
    for doc in docs:
        groups.setdefault(canonical(doc["text"]), []).append(doc)
    strata = {}
    for key, values in groups.items():
        strata.setdefault((values[0]["language"], bool(values[0]["spans"])), []).append(
            key
        )
    rng = np.random.default_rng(seed)
    parts = {name: [] for name in ["development", "calibration", "audit"]}
    for keys in strata.values():
        rng.shuffle(keys)
        a, b = int(len(keys) * 0.6), int(len(keys) * 0.8)
        for name, selected in zip(parts, [keys[:a], keys[a:b], keys[b:]]):
            parts[name].extend(doc for key in selected for doc in groups[key])
    record = dict(
        seed=seed,
        policy="60/20/20 grouped by normalized post, stratified by language/LOC",
        ids={k: [d["id"] for d in v] for k, v in parts.items()},
    )
    path = Path(path)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != record:
        raise ValueError("Existing validation partition changed")
    save_json(path, record)
    return parts
