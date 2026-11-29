"""Loading, evaluation and CPU ensembling for the Part 3 prediction exports."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import json
from math import fsum
from pathlib import Path
import re

import pandas as pd

from models.data import digest
from models.metrics import counts, decode, from_counts, normalize


SHARED_FILES = {
    'development': 'development.jsonl',
    'calibration': 'calibration.jsonl',
    'test': 'test.csv',
}
BIO_CLASSES = ['O', 'B-LOC', 'I-LOC']
METRIC_TOLERANCE = 1e-8
PROBABILITY_TOLERANCE = 1e-5
TELEGRAM_CUE = re.compile(
    r'пряма трансляція|прямой эфир|підпис(?:атися|уйся|уйтеся)|'
    r'подпис(?:аться|ывайтесь)|надіслати новину|надсилайте новини|send news',
    re.I,
)


def _read_object(path):
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def _read_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f'{path}:{line_number}: {exc}') from exc


def _index_by_id(rows, source):
    indexed = {}
    for number, row in enumerate(rows, 1):
        doc_id = row.get('id') if isinstance(row, dict) else None
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f'{source}: missing or invalid ID at row {number}')
        if doc_id in indexed:
            raise ValueError(f'{source}: duplicate ID {doc_id!r}')
        indexed[doc_id] = row
    return indexed


def _shared_path(root, partition):
    if partition not in SHARED_FILES:
        raise ValueError(f'Unsupported partition {partition!r}')
    return Path(root) / 'shared' / SHARED_FILES[partition]


def _check_offsets(start, end, text, source):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f'{source}: invalid character offsets ({start!r}, {end!r})')


def _is_probability(value):
    # A closed interval also rejects NaN and infinities. JSON booleans are invalid.
    return type(value) in (int, float) and 0 <= value <= 1


def discover_models(root):
    """Return a mapping of run names to metadata for exports marked verified."""
    models = {}
    for path in sorted(Path(root).iterdir()):
        metadata_path = path / 'metadata.json'
        if not metadata_path.is_file():
            continue
        metadata = _read_object(metadata_path)
        if metadata.get('status') != 'verified':
            continue
        if metadata.get('run_name') != path.name:
            raise ValueError(f'{metadata_path}: run_name must match the directory')
        models[path.name] = metadata
    return models


def load_documents(root, partition):
    """Return shared documents in file order, with test IDs converted to strings."""
    path = _shared_path(root, partition)
    if partition == 'test':
        # Use the same CSV parser and newline/NA handling as the original submission.
        frame = pd.read_csv(path, keep_default_na=False, dtype={'text': str})
        if not {'text_id', 'text'} <= set(frame.columns):
            raise ValueError(f'{path}: expected text_id and text columns')
        rows = (dict(id=str(row.text_id), text=row.text, spans=[])
                for row in frame.itertuples())
    else:
        rows = _read_rows(path)
    documents = list(_index_by_id(rows, path).values())
    if not documents:
        raise ValueError(f'{path}: no documents')
    for doc in documents:
        source = f"{path}: {doc['id']!r}"
        text, spans = doc.get('text'), doc.get('spans')
        if not isinstance(text, str) or not isinstance(spans, list):
            raise ValueError(f'{source}: expected text and gold spans')
        for span in spans:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError(f'{source}: expected gold span [start, end]')
            _check_offsets(*span, text, source)
    return documents


def _validate_prediction(row, text, raw_field, source):
    if row.get('text_sha256') != hashlib.sha256(text.encode('utf-8')).hexdigest():
        raise ValueError(f'{source}: missing or incorrect text_sha256')
    other_field = 'candidate_spans' if raw_field == 'tokens' else 'tokens'
    if other_field in row:
        raise ValueError(f'{source}: unexpected {other_field} for this model type')
    for field in ('spans', raw_field):
        for _, _, entry in _entries(row.get(field), text, source, field):
            if field == 'tokens':
                probs = entry.get('probs')
                if (not isinstance(probs, list) or len(probs) != len(BIO_CLASSES)
                        or not all(_is_probability(p) for p in probs)
                        or abs(sum(probs) - 1) >= PROBABILITY_TOLERANCE):
                    raise ValueError(f'{source}: invalid BIO probabilities {probs!r}')
            elif not _is_probability(entry.get('confidence')):
                raise ValueError(f'{source}: invalid confidence in {field}')


def _model_folder(root, model):
    if not model or Path(model).name != model or model in {'.', '..'}:
        raise ValueError(f'Invalid model directory name {model!r}')
    return Path(root) / model


def _load_rows(folder, partition, metadata, documents, shared_file, shared_hash, include_raw):
    metadata_path = folder / 'metadata.json'
    if metadata.get('status') != 'verified' or metadata.get('run_name') != folder.name:
        raise ValueError(f'{metadata_path}: expected a verified export for {folder.name!r}')
    kind = metadata.get('type')
    if kind not in ('bio', 'gliner'):
        raise ValueError(f'{metadata_path}: unsupported model type {kind!r}')
    if kind == 'bio' and metadata.get('class_order') != BIO_CLASSES:
        raise ValueError(f'{metadata_path}: incompatible BIO class_order')
    decoder = metadata.get('decoder')
    if (not isinstance(decoder, dict) or not _is_probability(decoder.get('threshold'))
            or not isinstance(decoder.get('algorithm'), str) or not decoder['algorithm'].strip()):
        raise ValueError(f'{metadata_path}: invalid decoder configuration')
    hashes = metadata.get('shared_sha256')
    if not isinstance(hashes, dict) or hashes.get(shared_file) != shared_hash:
        raise ValueError(f'{metadata_path}: shared SHA-256 mismatch for {shared_file}')
    sizes = metadata.get('counts')
    size = sizes.get(partition) if isinstance(sizes, dict) else None
    if type(size) is not int or size != len(documents):
        raise ValueError(f'{metadata_path}: document count mismatch for {partition}')

    path = folder / f'{partition}.jsonl'
    by_id = {doc['id']: doc for doc in documents}
    raw_field = 'tokens' if kind == 'bio' else 'candidate_spans'

    def validated_rows():
        for row in _read_rows(path):
            doc_id = row.get('id') if isinstance(row, dict) else None
            if isinstance(doc_id, str) and doc_id in by_id:
                _validate_prediction(row, by_id[doc_id]['text'], raw_field, f'{path}: {doc_id!r}')
                if not include_raw:
                    row.pop(raw_field)
            yield row

    predictions = _index_by_id(validated_rows(), path)
    missing = by_id.keys() - predictions.keys()
    extra = predictions.keys() - by_id.keys()
    if missing or extra:
        raise ValueError(f'{path}: missing IDs ({len(missing)}): {sorted(missing)[:5]}; '
                         f'unexpected IDs ({len(extra)}): {sorted(extra)[:5]}')
    return [predictions[doc_id] for doc_id in by_id]


def load_predictions(root, model, partition, *, include_raw=True):
    """Return (documents, predictions) aligned to shared document order."""
    folder = _model_folder(root, model)
    metadata = _read_object(folder / 'metadata.json')
    documents, rows, _ = load_partition(
        root, partition, {model: metadata}, {model} if include_raw else set(),
    )
    return documents, rows[model]


def load_partition(root, partition, models, raw_models=()):
    """Load selected exports and fingerprint the inputs, reading shared data once."""
    path = _shared_path(root, partition)
    documents, shared_hash = load_documents(root, partition), digest(path)
    rows, hashes = {}, {}
    for name, metadata in models.items():
        folder = _model_folder(root, name)
        rows[name] = _load_rows(folder, partition, metadata, documents, path.name,
                                shared_hash, name in raw_models)
        hashes[name] = digest(folder / f'{partition}.jsonl')
    return documents, rows, dict(shared=shared_hash, predictions=hashes)


def _entries(entries, text, source, field):
    if not isinstance(entries, list):
        raise ValueError(f'{source}: expected a list for {field}')
    previous = (-1, -1)
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f'{source}: expected an object in {field}')
        start, end = entry.get('start'), entry.get('end')
        _check_offsets(start, end, text, source)
        if field == 'tokens' and (start, end) <= previous:
            raise ValueError(f'{source}: BIO token offsets must be ordered and unique')
        previous = (start, end)
        yield start, end, entry


def _span_entries(doc, row, field):
    doc_id = row.get('id') if isinstance(row, dict) else None
    if doc_id != doc['id']:
        raise ValueError(f"Expected prediction for {doc['id']!r}, got {doc_id!r}")
    return _entries(row.get(field), doc['text'], doc['id'], field)


def _decoded_offsets(doc, row):
    return [(a, b) for a, b, _ in _span_entries(doc, row, 'spans')]


def evaluate_spans(documents, predictions):
    """Score decoded prediction rows aligned with the shared labelled documents."""
    total = [0, 0, 0]
    exact = [0, 0, 0]
    for doc, row in zip(documents, predictions, strict=True):
        text = doc['text']
        gold_spans = doc['spans']
        predicted_spans = _decoded_offsets(doc, row)
        gold = [text[start:end] for start, end in gold_spans]
        predicted = [text[start:end] for start, end in predicted_spans]
        for i, value in enumerate(counts(gold, predicted, normalize)):
            total[i] += value
        for i, value in enumerate(counts(gold_spans, predicted_spans, tuple)):
            exact[i] += value
    return dict(from_counts(*total), exact_span_f1=from_counts(*exact)['f1'])


def _model_weights(n_models, weights):
    if not n_models:
        raise ValueError('Voting or fusion requires at least one model')
    if weights is None:
        return [1] * n_models
    try:
        weights = list(weights)
    except TypeError as exc:
        raise ValueError('Supply one weight per model') from exc
    if (len(weights) != n_models or not all(
            type(w) in (int, float) and 0 <= w < float('inf') for w in weights)
            or not any(weights)):
        raise ValueError('Supply one finite, nonnegative weight per model with a positive total')
    return weights


def _span_priority(span, support):
    start, end = span
    return -support, end - start, start


def _nonoverlapping(ranked):
    selected = []
    for a, b in ranked:
        if not any(a < d and c < b for c, d in selected):
            selected.append((a, b))
    return selected


def _decoded_row(doc, offsets):
    return dict(id=doc['id'], spans=[dict(start=a, end=b) for a, b in sorted(offsets)])


def vote_spans(documents, model_predictions, method='majority', *, weights=None, threshold=None,
               repeated_mentions=False):
    """Return decoded rows in document order, with original start/end offsets.

    Supply one aligned sequence of prediction rows per model. Weighted voting
    requires nonnegative weights with a positive total and accepts support at
    or above the threshold fraction of total weight (default 0.5).
    Majority requires more than half.
    repeated_mentions retains nonoverlapping boundaries shared by two models.
    """
    models = list(model_predictions)
    n_models = len(models)
    if not n_models:
        raise ValueError('Voting requires at least one model')
    minimum_support = {'union': 1, 'intersection': n_models, 'majority': n_models // 2 + 1}
    if method == 'weighted':
        if weights is None:
            raise ValueError('Supply one weight per model')
        weights = _model_weights(n_models, weights)
        threshold = 0.5 if threshold is None else threshold
        if not _is_probability(threshold) or threshold == 0:
            raise ValueError('Weighted threshold must be in (0, 1]')
        # Compare the supplied decimal values exactly, including threshold ties.
        weights = [Fraction(str(w)) if isinstance(w, float) else Fraction(w) for w in weights]
        minimum = sum(weights) * Fraction(str(threshold))
    elif method in minimum_support:
        if weights is not None or threshold is not None:
            raise ValueError('Weights and threshold apply only to weighted voting')
        weights = [1] * n_models
        minimum = minimum_support[method]
    else:
        raise ValueError(f'Unknown voting method {method!r}')

    single_voter = sum(weight > 0 for weight in weights) == 1
    result = []
    for doc, *rows in zip(documents, *models, strict=True):
        text = doc['text']
        support = Counter()
        boundaries = defaultdict(Counter)
        for weight, row in zip(weights, rows, strict=True):
            model_entities = defaultdict(set)
            for start, end in _decoded_offsets(doc, row):
                model_entities[normalize(text[start:end])].add((start, end))
            if weight == 0:
                continue
            for entity, offsets in model_entities.items():
                support[entity] += weight
                boundaries[entity].update(offsets)

        selected = []
        for entity, votes in support.items():
            if votes < minimum:
                continue
            offsets = boundaries[entity]
            if single_voter:
                # Preserve every distinct mention and thus exact-span equivalence.
                selected.extend(offsets)
            else:
                ranked = sorted(offsets, key=lambda span: _span_priority(span, offsets[span]))
                agreed = [span for span in ranked if offsets[span] >= 2]
                selected.extend(_nonoverlapping(agreed) if repeated_mentions and agreed else ranked[:1])
        result.append(_decoded_row(doc, selected))
    return result


def _in_telegram_footer(text, start, end):
    line_start = text.rfind('\n', 0, start) + 1
    line_end = text.find('\n', start)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end].strip()
    return (end <= line_end and len(line) <= 95 and bool(TELEGRAM_CUE.search(line))
            and sum(bool(line.strip()) for line in text[line_end:].splitlines()) <= 1)


def filter_telegram_footers(documents, predictions):
    """Drop spans contained in short Telegram cue lines among the last two nonempty lines."""
    result = []
    for doc, row in zip(documents, predictions, strict=True):
        kept = [span for a, b, span in _span_entries(doc, row, 'spans')
                if not _in_telegram_footer(doc['text'], a, b)]
        result.append(dict(row, spans=kept))
    return result


def verify_metrics(root, model, partition, *, loaded=None):
    """Recompute decoded validation metrics and check them against result.json."""
    if partition not in ('development', 'calibration'):
        raise ValueError(f'No labelled metrics for partition {partition!r}')
    documents, predictions = load_predictions(root, model, partition) if loaded is None else loaded
    actual = evaluate_spans(documents, predictions)

    path = Path(root) / model / 'result.json'
    metrics = _read_object(path).get('metrics')
    expected = metrics.get(partition) if isinstance(metrics, dict) else None
    if not isinstance(expected, dict):
        raise ValueError(f'{path}: missing metrics for {partition}')
    for key, value in actual.items():
        stored = expected.get(key)
        if type(stored) not in (int, float) or not abs(stored - value) < METRIC_TOLERANCE:
            raise ValueError(f'{path}: {partition} {key} mismatch: '
                             f'recomputed {value}, stored {stored!r}')
    return actual


def _relative_weights(n_models, weights):
    values = [Fraction(w) for w in _model_weights(n_models, weights)]
    total = sum(values)
    relative = [float(w / total) for w in values]
    if any(w and not r for w, r in zip(values, relative)):
        raise ValueError('Weight ratios are too small for floating-point fusion')
    return relative


def _confidence_support(confidence, cutoff):
    if confidence < cutoff:
        return 0.5 * confidence / cutoff
    return 0.5 + 0.5 * (confidence - cutoff) / (1 - cutoff) if cutoff < 1 else 0.5


def _overlap_groups(offsets):
    """Group intersecting boundaries for one normalized entity."""
    group, end = [], 0
    for span in sorted(offsets):
        start, stop = span
        if group and start >= end:
            yield group
            group, end = [], 0
        group.append(span)
        end = max(end, stop)
    if group:
        yield group


def fuse_confidence(documents, model_predictions, model_types, model_cutoffs, *,
                    threshold, weights=None):
    """Fuse decoded BIO spans and GLiNER candidates using relative confidence.

    Each confidence is mapped relative to its saved decoder cutoff. Within an
    overlapping mention a model contributes its maximum support. Missing votes
    contribute zero. Scores are heuristic support fractions.
    """
    models = list(model_predictions)
    fields = {'bio': 'spans', 'gliner': 'candidate_spans'}
    if len(model_types) != len(models) or any(kind not in fields for kind in model_types):
        raise ValueError('Supply one BIO or GLiNER type per model')
    if len(model_cutoffs) != len(models) or not all(map(_is_probability, model_cutoffs)):
        raise ValueError('Supply one decoder cutoff in [0, 1] per model')
    if not _is_probability(threshold) or threshold == 0:
        raise ValueError('Confidence fusion threshold must be in (0, 1]')
    weights = _relative_weights(len(models), weights)
    result = []
    for doc, *rows in zip(documents, *models, strict=True):
        entities = defaultdict(lambda: defaultdict(dict))
        text = doc['text']
        for i, (row, kind, cutoff, weight) in enumerate(zip(rows, model_types, model_cutoffs, weights)):
            for a, b, span in _span_entries(doc, row, fields[kind]):
                confidence = span.get('confidence')
                if not _is_probability(confidence):
                    raise ValueError(f"{doc['id']!r}: invalid candidate confidence")
                if weight:
                    support = _confidence_support(confidence, cutoff)
                    voters = entities[normalize(text[a:b])][a, b]
                    voters[i] = max(voters.get(i, 0), support)

        ranked = []
        for offsets in entities.values():
            for group in _overlap_groups(offsets):
                best_by_model = {}
                for span in group:
                    for i, support in offsets[span].items():
                        best_by_model[i] = max(best_by_model.get(i, 0), support)
                score = fsum(weights[i] * support for i, support in best_by_model.items())
                if score >= threshold:
                    boundary = min(group, key=lambda s: _span_priority(s, len(offsets[s])))
                    agreement = fsum(weights[i] for i in best_by_model)
                    ranked.append((-score, *_span_priority(boundary, agreement), boundary))
        # As in GLiNER's decoder, accept higher-scoring spans before overlapping ones.
        result.append(_decoded_row(doc, _nonoverlapping(item[-1] for item in sorted(ranked))))
    return result


def _bio_tokens(doc, row):
    for a, b, token in _span_entries(doc, row, 'tokens'):
        yield a, b, token['probs']


def _atomic_probabilities(text, streams, weights):
    boundaries = {point for tokens in streams for a, b, _ in tokens for point in (a, b)}
    for match in re.finditer(r'\s+', text):
        boundaries.update(match.span())
    boundaries = sorted(boundaries)
    streams = [iter(tokens) for tokens in streams]
    upcoming = [next(tokens, None) for tokens in streams]
    active = [[] for _ in streams]
    for a, b in zip(boundaries, boundaries[1:]):
        contributions = []
        whitespace = text[a:b].isspace()
        for i, (tokens, weight) in enumerate(zip(streams, weights)):
            active[i] = [item for item in active[i] if item[0] > a]
            while upcoming[i] is not None and upcoming[i][0] <= a:
                start, end, (outside, begin, inside) = upcoming[i]
                surface = text[start:end]
                first_content = start + len(surface) - len(surface.lstrip())
                active[i].append((end, first_content, outside, begin, inside))
                upcoming[i] = next(tokens, None)
            if active[i] and not whitespace:
                n = len(active[i])
                # Interior intervals carry continuation mass, including original B mass.
                outside = fsum(token[2] for token in active[i]) / n
                begin = fsum(token[3] for token in active[i] if token[1] == a) / n
                inside = fsum(t[4] + (0 if t[1] == a else t[3]) for t in active[i]) / n
                contributions.append((weight, (outside, begin, inside)))
        if contributions:
            total = fsum(weight for weight, _ in contributions)
            yield a, b, [fsum((w / total) * p[k] for w, p in contributions) for k in range(3)]


def align_probabilities(documents, model_predictions, *, weights=None):
    """Align loaded BIO probabilities by Unicode character boundaries.

    Overlapping tokens contribute their mean within a model, and only covering
    models contribute for a given interval. Pure whitespace stays a decoder gap.
    A single active model keeps its original token stream and decoder behavior.
    """
    models = list(model_predictions)
    weights = _relative_weights(len(models), weights)
    merged = {}
    for doc, *rows in zip(documents, *models, strict=True):
        covered = [(weight, list(_bio_tokens(doc, row))) for row, weight in zip(rows, weights)]
        active = [(weight, tokens) for weight, tokens in covered if weight]
        if len(active) == 1:
            merged[doc['id']] = active[0][1]
        else:
            local_weights, streams = zip(*active)
            merged[doc['id']] = list(_atomic_probabilities(doc['text'], streams, local_weights))
    return merged


def decode_probabilities(documents, merged, *, threshold, algorithm):
    """Decode aligned probabilities with the existing team decoder."""
    if not _is_probability(threshold) or algorithm not in ('bio', 'merge_adjacent', 'line_safe'):
        raise ValueError('Invalid BIO decoder threshold or algorithm')
    return [_decoded_row(doc, decode(doc['text'], merged[doc['id']], threshold, algorithm)[0])
            for doc in documents]


def configuration_id(config):
    """Fingerprint a JSON experiment specification independent of key order."""
    payload = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def write_submission(path, documents, predictions, *, expected_rows=None):
    """Write the team's local Kaggle CSV format and verify its parsed contents."""
    rows, ids = [], set()
    for doc, row in zip(documents, predictions, strict=True):
        doc_id = doc['id']
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in ids:
            raise ValueError(f'Invalid or duplicate submission ID {doc_id!r}')
        ids.add(doc_id)
        rows.append((doc_id, [doc['text'][a:b] for a, b in _decoded_offsets(doc, row)]))
    if not rows or (expected_rows is not None and len(rows) != expected_rows):
        raise ValueError(f'Unexpected submission row count {len(rows)}')
    columns = ['text_id', 'locations']
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows((doc_id, json.dumps(entities, ensure_ascii=False)) for doc_id, entities in rows)
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader) != columns or [(doc_id, json.loads(locations))
                                      for doc_id, locations in reader] != rows:
            raise ValueError(f'{path}: submission round-trip verification failed')
    return dict(rows=len(rows), sha256=digest(path), entities=sum(len(entities) for _, entities in rows),
                empty_rows=sum(not entities for _, entities in rows))
