"""Pinned encoder readiness checks and pretrained NER mini-development checks."""
import argparse
import gc
import json
from pathlib import Path
import re
import sys
import time
import traceback

if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
import numpy as np
import torch
from transformers import AutoConfig,AutoTokenizer,AutoModelForTokenClassification,DataCollatorForTokenClassification,set_seed
from experiments.data import encode_documents,save_json,digest
from experiments.evaluation import counts,from_counts
from experiments.liberta_offsets import LibertaOffsets

ROOT=Path('experiments/artifacts/candidate_checks')


def samples():
    path=Path('experiments/artifacts/screening/prepared/development.jsonl')
    docs=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    rng=np.random.default_rng(42);mini=[]
    for lang,n in [('ua',96),('ru',32)]:
        part=[d for d in docs if d['language']==lang]
        mini.extend(part[int(i)] for i in rng.choice(len(part),n,replace=False))
    train=[]
    with Path('experiments/artifacts/screening/prepared/train.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            d=json.loads(line)
            if d['spans'] and sum(x['language']==d['language'] for x in train)<8: train.append(d)
            if len(train)==16: break
    save_json(ROOT/'sample_manifest.json',dict(development_ids=[d['id'] for d in mini],
        train_ids=[d['id'] for d in train],note='128 development posts, 96 UA / 32 RU. Not population-weighted full-validation F1; audit untouched.'))
    return train,mini


def load_tokenizer(asset):
    path=Path(asset['path'])
    if asset['model'].startswith('Goader/'):
        return LibertaOffsets(path/'spm.model',model_max_length=8192 if 'modern' in asset['model'] else 512)
    return AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)


def tokenizer_check(asset,train,mini):
    tokenizer=load_tokenizer(asset)
    _,_,alignment=encode_documents(mini,tokenizer)
    unknown=total=over512=0;parts={}
    for language in ['ua','ru']:
        pieces=words=0
        for doc in [d for d in mini if d['language']==language]:
            ids=tokenizer(doc['text'],add_special_tokens=False)['input_ids']
            unknown+=sum(t==tokenizer.unk_token_id for t in ids);total+=len(ids)
            pieces+=len(ids);words+=len(doc['text'].split());over512+=len(ids)>512
        parts[language]=pieces/max(1,words)
    return dict(offsets_work=True,alignment=alignment,unknown_fraction=unknown/max(1,total),
        pieces_per_whitespace_word=parts,posts_over512=over512,posts=len(mini),
        adapter='SentencePiece immutable_proto; source IDs and surfaces verified' if isinstance(tokenizer,LibertaOffsets) else 'HF fast tokenizer')


def encoder_check(asset,train,lora=False):
    tokenizer=load_tokenizer(asset)
    config=AutoConfig.from_pretrained(asset['path'],local_files_only=True)
    if hasattr(config,'reference_compile'): config.reference_compile=False
    config.num_labels=3;config.id2label={0:'O',1:'B-LOC',2:'I-LOC'};config.label2id={'O':0,'B-LOC':1,'I-LOC':2}
    kwargs=dict(config=config,local_files_only=True,attn_implementation='sdpa')
    model=AutoModelForTokenClassification.from_pretrained(asset['path'],**kwargs)
    if lora:
        from peft import get_peft_model,LoraConfig,TaskType
        targets=['Wqkv'] if config.model_type=='modernbert' else ['query','value']
        model=get_peft_model(model,LoraConfig(task_type=TaskType.TOKEN_CLS,r=8,lora_alpha=16,lora_dropout=.05,target_modules=targets))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if lora: model.enable_input_require_grads()
    model.cuda().train()
    rows,_,alignment=encode_documents(train,tokenizer,max_length=128,stride=32)
    rows=[r for r in rows if any(v!=-100 for v in r['labels'])]
    collator=DataCollatorForTokenClassification(tokenizer,pad_to_multiple_of=8)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,foreach=False)
    losses=[];gradients=[]
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        for i in range(2):
            batch={k:v.cuda() for k,v in collator([rows[(step*2+i)%len(rows)]]).items()}
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(**batch).loss/2
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            loss.backward();losses.append(float(loss.detach())*2)
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        if not np.isfinite(norm): raise RuntimeError('Non-finite gradient')
        gradients.append(norm);optimizer.step()
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        output=model(**{k:v.cuda() for k,v in collator([rows[0]]).items()})
    if output.logits.shape[-1]!=3 or not torch.isfinite(output.logits).all(): raise RuntimeError('Invalid BIO output')
    return dict(status='passed',mode='LoRA' if lora else 'full AdamW',optimizer_steps=3,backward_calls=6,
        batch_size=1,accumulation=2,max_tokens=128,losses=losses,gradient_norms=gradients,
        parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        alignment=alignment,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        note='Readiness test with a newly initialized BIO head; not NER quality or a full 24k training result.')


def char_windows(text,tokenizer,max_tokens):
    words=list(re.finditer(r'\S+',text));result=[]
    for i in range(0,max(1,len(words)),64):
        a=words[i].start() if words else 0;b=words[min(i+96,len(words))-1].end() if words else len(text)
        pending=[(a,b)]
        while pending:
            start,end=pending.pop(0)
            length=len(tokenizer(text[start:end],add_special_tokens=True)['input_ids'])
            if length<=max_tokens: result.append((start,end))
            elif end-start>16:
                mid=(start+end)//2;overlap=min(32,(end-start)//8)
                pending.extend([(start,mid+overlap),(mid-overlap,end)])
            else: raise ValueError('Unrepresentable short chunk exceeds GLiNER token limit')
        if i+96>=len(words): break
    return result


def ner_check(asset,mini):
    from gliner import GLiNER
    kwargs=dict(local_files_only=True,cache_dir=r'D:\ai_lab_2\DL-assignment-2-cnn\tmp\a4_hf',
        dtype=torch.bfloat16,low_cpu_mem_usage=True,strict=True)
    if asset['weight']=='model.bf16.safetensors': kwargs['variant']='bf16'
    model=GLiNER.from_pretrained(asset['path'],**kwargs).cuda().eval()
    tokenizer=model.data_processor.transformer_tokenizer
    limit=min(384,int(model.config.max_len)-32)
    totals=np.zeros(3,dtype=int);by_lang={};predictions=[];windows=0;fallback=False
    for doc in mini:
        candidates={}
        ranges=char_windows(doc['text'],tokenizer,limit)
        for start,end in ranges:
            try:
                found=model.predict_entities(doc['text'][start:end],['location'],threshold=.5)
            except RuntimeError as error:
                if 'bfloat16' not in str(error).lower() and 'cudnn' not in str(error).lower(): raise
                model.float();fallback=True
                found=model.predict_entities(doc['text'][start:end],['location'],threshold=.5)
            for entity in found:
                a,b=start+int(entity['start']),start+int(entity['end'])
                if not 0<=a<b<=len(doc['text']) or doc['text'][a:b]!=entity['text']:
                    raise ValueError('GLiNER returned mismatched original offsets')
                candidates[a,b]=max(float(entity['score']),candidates.get((a,b),0.))
        chosen=[]
        for (a,b),score in sorted(candidates.items(),key=lambda item:-item[1]):
            if not any(a<d and b>c for c,d in chosen): chosen.append((a,b))
        chosen.sort();gold=[doc['text'][a:b] for a,b in doc['spans']];pred=[doc['text'][a:b] for a,b in chosen]
        local=np.asarray(counts(gold,pred),dtype=int);totals+=local;by_lang.setdefault(doc['language'],np.zeros(3,dtype=int));by_lang[doc['language']]+=local
        predictions.append(dict(id=doc['id'],language=doc['language'],gold=gold,predicted=pred,spans=chosen))
        windows+=len(ranges)
    safe={k:float(v) if k not in ['tp','fp','fn'] else int(v) for k,v in from_counts(*totals).items()}
    language={k:{key:float(value) if key not in ['tp','fp','fn'] else int(value) for key,value in from_counts(*v).items()} for k,v in by_lang.items()}
    return dict(status='passed',mode='pretrained zero-shot',metrics=safe,language=language,posts=len(mini),
        windows=windows,threshold=.5,entity_types=['location'],float32_fallback=fallback,
        parameters=sum(p.numel() for p in model.parameters()),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        predictions=predictions,note='128 stratified development posts, not full validation; no tuning, audit or Kaggle upload. External training overlap is not ruled out.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    parser.add_argument('--stage',choices=['tokenizer','gpu'],required=True);parser.add_argument('--lora',action='store_true')
    args=parser.parse_args();set_seed(42);torch.set_num_threads(4)
    asset=next(a for a in json.loads((ROOT/'assets.json').read_text()) if a['model']==args.model)
    name=args.model.replace('/','__');suffix=args.stage+('_lora' if args.lora else '')
    train,mini=samples();started=time.monotonic()
    result=dict(model=args.model,revision=asset.get('revision'),stage=suffix)
    try:
        if args.stage=='tokenizer': result.update(tokenizer_check(asset,train,mini),status='passed')
        else:
            torch.cuda.reset_peak_memory_stats()
            result.update(ner_check(asset,mini) if 'gliner' in args.model.lower() else encoder_check(asset,train,args.lora))
    except Exception as error:
        result.update(status='resource_limit' if isinstance(error,torch.cuda.OutOfMemoryError) else 'failed',
                      error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
    result['seconds']=time.monotonic()-started
    save_json(ROOT/(name+'_'+suffix+'.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['traceback','predictions']},ensure_ascii=False),flush=True)


if __name__=='__main__': main()
