"""Original-character-offset data loading and complete sliding-window BIO."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def canonical(text):
    return ' '.join(text.lower().split())


def read_validation(path):
    # Git/Windows can convert embedded LF to CRLF without updating stored offsets.
    with Path(path).open(encoding='utf-8', newline=None) as stream:
        frame = pd.read_csv(stream, keep_default_na=False)
    docs = []
    for row in frame.itertuples():
        spans = [tuple(s) for s in ast.literal_eval(row.spans)]
        locations = ast.literal_eval(row.locations)
        if len(spans) != len(locations):
            raise ValueError('Span/location count mismatch')
        for (a, b), location in zip(spans, locations):
            if not (0 <= a < b <= len(row.text)) or row.text[a:b] != location:
                raise ValueError(f'Corrupt validation offsets in text {row.text_id}')
        docs.append(dict(id=f'val:{row.text_id}', text=row.text, spans=spans,
                         language=row.language))
    if len({d['id'] for d in docs}) != len(docs):
        raise ValueError('Repeated validation IDs')
    return docs


def partition_validation(docs, path, seed=42):
    # Group identical normalized posts; stratify by language and LOC presence.
    groups = {}
    for doc in docs:
        groups.setdefault(canonical(doc['text']), []).append(doc)
    strata = {}
    for key, values in groups.items():
        strata.setdefault((values[0]['language'], bool(values[0]['spans'])), []).append(key)
    rng = np.random.default_rng(seed)
    parts = {name: [] for name in ['development', 'calibration', 'audit']}
    for keys in strata.values():
        rng.shuffle(keys)
        a, b = int(len(keys)*.6), int(len(keys)*.8)
        for name, selected in zip(parts, [keys[:a], keys[a:b], keys[b:]]):
            parts[name].extend(doc for key in selected for doc in groups[key])
    record = dict(seed=seed, policy='60/20/20 grouped by normalized post, stratified by language/LOC',
                  ids={k: [d['id'] for d in v] for k, v in parts.items()})
    path = Path(path)
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != record:
        raise ValueError('Existing validation partition changed')
    save_json(path, record)
    return parts


def sample_training(split_path, raw_dir, rows=100000, seed=42):
    manifest = pd.read_csv(split_path)
    if manifest.duplicated(['source', 'row_id']).any():
        raise ValueError('Repeated training source IDs')
    if rows <= 0 or rows >= len(manifest):
        selected = manifest
    else:
        # Preserve available UA/RU proportions; never sample held-out source rows.
        selected = manifest.groupby('source', group_keys=False).sample(frac=rows/len(manifest), random_state=seed)
    docs = []
    counts = {}
    for source, part in selected.groupby('source'):
        wanted = set(part.row_id.astype(int))
        start = 0
        path = Path(raw_dir)/('uk_geo_dataset.csv' if source == 'ua' else 'ru_geo_dataset.csv')
        for chunk in pd.read_csv(path, chunksize=50000, usecols=['text', 'loc_markers'], keep_default_na=False):
            for row in chunk.loc[chunk.index.isin(wanted)].itertuples():
                docs.append(dict(id=f'{source}:{row.Index}', text=row.text,
                                 spans=[tuple(s) for s in ast.literal_eval(row.loc_markers)], language=source))
            start += len(chunk)
            if start > max(wanted):
                break
        counts[source] = len(wanted)
    if len(docs) != len(selected):
        raise ValueError('Missing raw training rows')
    np.random.default_rng(seed).shuffle(docs)
    return docs, counts


def stream_training(split_path,raw_dir,destination):
    """Prepare the full corpus without keeping 1.8M Python documents in RAM."""
    manifest=pd.read_csv(split_path)
    if manifest.duplicated(['source','row_id']).any(): raise ValueError('Repeated training IDs')
    counts={};found=0
    with Path(destination).open('w',encoding='utf-8',newline='\n') as stream:
        for source,part in manifest.groupby('source'):
            wanted=set(part.row_id.astype(int));counts[source]=0
            name='uk_geo_dataset.csv' if source=='ua' else 'ru_geo_dataset.csv'
            for chunk in pd.read_csv(Path(raw_dir)/name,chunksize=50000,usecols=['text','loc_markers'],keep_default_na=False):
                for row in chunk.loc[chunk.index.isin(wanted)].itertuples():
                    doc=dict(id=f'{source}:{row.Index}',text=row.text,
                             spans=ast.literal_eval(row.loc_markers),language=source)
                    stream.write(json.dumps(doc,ensure_ascii=False)+'\n')
                    counts[source]+=1;found+=1
    if found!=len(manifest): raise ValueError('Missing full-corpus rows')
    return found,counts


def training_examples(path,tokenizer,max_length,stride,stats_path):
    totals=dict(compatible=0,incompatible=0,windows=0,unsupervised_windows=0)
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            doc=json.loads(line)
            rows,_,stats=encode_document(doc,tokenizer,max_length,stride)
            for k,v in stats.items(): totals[k]+=v
            for row in rows:
                if any(t!=-100 for t in row['labels']): yield row
                else: totals['unsupervised_windows']+=1
    save_json(stats_path,totals)


def encode_document(doc, tokenizer, max_length=256, stride=64):
    encoded = tokenizer(doc['text'], return_offsets_mapping=True,
                        return_overflowing_tokens=True, truncation=True,
                        max_length=max_length, stride=stride, padding=False)
    # Some byte-level pieces include a preceding space in their offsets.
    for offsets in encoded['offset_mapping']:
        for i, (a,b) in enumerate(offsets):
            while a < b and doc['text'][a].isspace(): a += 1
            offsets[i] = (a,b)
    windows, metadata = [], []
    # Byte-level tokenizers may have multiple pieces at identical char offsets.
    unique = sorted({tuple(pair) for offsets in encoded['offset_mapping'] for pair in offsets if pair[1] > pair[0]})
    tags = {pair: 0 for pair in unique}
    compatible, incompatible = 0, 0
    previous_end = -1
    for a, b in sorted(doc.get('spans', [])):
        if not (0 <= a < b <= len(doc['text'])) or a < previous_end:
            raise ValueError(f'Invalid/overlapping gold spans: {doc["id"]}')
        previous_end = b
        while a < b and doc['text'][a].isspace(): a += 1
        while b > a and doc['text'][b-1].isspace(): b -= 1
        hits = [p for p in unique if p[0] < b and p[1] > a]
        if not hits or hits[0][0] != a or max(p[1] for p in hits) != b or any(p[0] < a or p[1] > b for p in hits):
            incompatible += 1
            for p in hits: tags[p] = -100
            continue
        compatible += 1
        for i, p in enumerate(hits): tags[p] = 1 if i == 0 else 2
    seen = set()
    for wi, offsets in enumerate(encoded['offset_mapping']):
        labels = []
        for p in map(tuple, offsets):
            labels.append(tags[p] if p[1] > p[0] and p not in seen else -100)
            if p[1] > p[0]: seen.add(p)
        item = {k: encoded[k][wi] for k in ['input_ids', 'attention_mask']}
        if 'token_type_ids' in encoded: item['token_type_ids'] = encoded['token_type_ids'][wi]
        item['labels'] = labels
        windows.append(item)
        metadata.append(dict(doc_id=doc['id'], offsets=offsets))
    return windows, metadata, dict(compatible=compatible, incompatible=incompatible, windows=len(windows))


def encode_documents(docs, tokenizer, max_length=256, stride=64):
    rows, metadata = [], []
    counts = dict(compatible=0, incompatible=0, windows=0, unsupervised_windows=0)
    for doc in docs:
        encoded, meta, stats = encode_document(doc, tokenizer, max_length, stride)
        rows.extend(encoded); metadata.extend(meta)
        for k, value in stats.items(): counts[k] += value
        counts['unsupervised_windows'] += sum(all(t == -100 for t in r['labels']) for r in encoded)
    return rows, metadata, counts
