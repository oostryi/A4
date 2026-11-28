"""Nested language-mixture and paired-post ablations on frozen training IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from experiments.data import digest,save_json


def planned_ids(manifest,anchors,rows,ru_fraction,seed=42):
    if not 0<=ru_fraction<=1: raise ValueError('Invalid RU fraction')
    target={'ru':round(rows*ru_fraction)};target['ua']=rows-target['ru']
    rng=np.random.default_rng(seed);chosen=[]
    for source in ['ua','ru']:
        available=manifest.loc[manifest.source.eq(source),'row_id'].to_numpy(dtype=np.int64)
        anchor=[int(s.split(':')[1]) for s in anchors if s.startswith(source+':')]
        wanted=target[source]
        keep=anchor[:wanted]
        if wanted>len(keep):
            remaining=available[~np.isin(available,np.asarray(anchor,dtype=np.int64))]
            extra=rng.choice(remaining,wanted-len(keep),replace=False)
            keep.extend(map(int,extra))
        if len(set(keep))!=len(keep) or not set(keep)<=set(map(int,available)):
            raise ValueError('Variant uses duplicate or non-training IDs')
        chosen.extend(f'{source}:{index}' for index in keep)
    if len(chosen)!=rows: raise ValueError('Wrong variant size')
    return chosen,target


def pair_documents(docs,seed=42):
    if len(docs)%2: raise ValueError('Pair augmentation requires an even source count')
    rng=np.random.default_rng(seed);groups={}
    for doc in docs: groups.setdefault(doc['language'],[]).append(doc)
    ordered=[];remainders=[]
    for values in groups.values():
        indices=rng.permutation(len(values));values=[values[i] for i in indices]
        if len(values)%2: remainders.append(values.pop())
        ordered.extend(values)
    ordered.extend(remainders)
    result=[];before=Counter();after=Counter()
    for doc in docs: before.update(doc['text'][a:b] for a,b in doc['spans'])
    for i in range(0,len(ordered),2):
        first,second=ordered[i:i+2];shift=len(first['text'])+2
        spans=[list(s) for s in first['spans']]+[[a+shift,b+shift] for a,b in second['spans']]
        text=first['text']+'\n\n'+second['text']
        result.append(dict(id=f'pair:{i//2}',text=text,spans=spans,
            language=first['language'] if first['language']==second['language'] else 'mixed',
            source_ids=[first['id'],second['id']]))
        after.update(text[a:b] for a,b in spans)
    if before!=after: raise ValueError('Pair augmentation changed gold location strings')
    return result


def prepare_variant(project,artifacts,output,rows,ru_fraction,paired=False,seed=42):
    root=Path(artifacts);output=Path(output);folder=output/'prepared';folder.mkdir(parents=True,exist_ok=True)
    baseline=root/'screening/prepared'
    plan=dict(source_sentences=rows,ru_fraction=ru_fraction,paired=paired,seed=seed)
    if (folder/'identity.json').exists():
        old=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
        if old['variant_plan']!=plan: raise ValueError('Existing variant differs')
        return old
    with (baseline/'train.jsonl').open(encoding='utf-8') as stream:
        anchor_docs=[json.loads(line) for line in stream]
    anchors=[d['id'] for d in anchor_docs]
    manifest=pd.read_csv(Path(project)/'data/split/train_rows.csv')
    ids,counts=planned_ids(manifest,anchors,rows,ru_fraction,seed)
    wanted=set(ids)
    docs_by_id={d['id']:d for d in anchor_docs if d['id'] in wanted}
    missing=set(ids)-set(docs_by_id)
    if missing:
        # Read the verified, streaming-prepared full corpus, never source holdouts.
        full=root/'full_training/prepared'
        expected=json.loads((full/'train_ids.json').read_text(encoding='utf-8'))['train_jsonl_sha256']
        if digest(full/'train.jsonl')!=expected: raise ValueError('Full-corpus cache changed')
        with (root/'full_training/prepared/train.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                doc=json.loads(line)
                if doc['id'] in missing:
                    docs_by_id[doc['id']]=doc;missing.remove(doc['id'])
                    if not missing: break
    if missing: raise ValueError('Missing variant source rows')
    docs=[docs_by_id[key] for key in ids]
    if paired: docs=pair_documents(docs,seed)
    np.random.default_rng(seed).shuffle(docs)
    with (folder/'train.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
        for doc in docs: stream.write(json.dumps(doc,ensure_ascii=False)+'\n')
    for name in ['development.jsonl','calibration.jsonl','audit.jsonl','validation_partition.json']:
        shutil.copyfile(baseline/name,folder/name)
        if digest(baseline/name)!=digest(folder/name): raise ValueError('Validation copy changed')
    identity=json.loads((baseline/'identity.json').read_text(encoding='utf-8'))
    identity.update(variant_plan=plan,source_counts=counts,source_sentences=rows,
                    train_rows=len(docs),validation_parent=digest(baseline/'validation_partition.json'),
                    training_sha256=digest(folder/'train.jsonl'))
    save_json(folder/'source_ids.json',ids)
    save_json(folder/'train_ids.json',dict(train_jsonl_sha256=identity['training_sha256'],rows=len(docs)))
    save_json(folder/'identity.json',identity)
    return identity


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--project',default='.');parser.add_argument('--artifacts',default='experiments/artifacts')
    parser.add_argument('--rows',type=int,default=24000);parser.add_argument('--ru-fraction',type=float,required=True)
    parser.add_argument('--paired',action='store_true');args=parser.parse_args()
    print(json.dumps(prepare_variant(args.project,args.artifacts,args.output,args.rows,args.ru_fraction,args.paired),indent=2))
