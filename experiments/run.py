"""CLI for preparation, individual HF NER runs, comparison and prediction."""
import argparse
import csv
import gc
import inspect
import json
import os
import sys
from pathlib import Path
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('WANDB_MODE','offline')
os.environ.setdefault('WANDB_PROJECT','ai301-a4-transformers')
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset,load_dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
    DataCollatorForTokenClassification, EarlyStoppingCallback, Trainer,
    TrainerCallback, TrainingArguments, set_seed)

from experiments.data import (digest,save_json,read_validation,partition_validation,
                             sample_training,encode_documents,canonical,stream_training,training_examples)
from experiments.evaluation import evaluate,merge_probabilities,tune,normalize,decode
from experiments.analysis import error_report


class Diagnostics(TrainerCallback):
    def __init__(self,folder): self.folder=Path(folder); self.gradients=[]; self.logs=[]
    def on_step_end(self,args,state,control,**kwargs):
        # Full-corpus epochs are long: retain a resumable checkpoint between evaluations.
        if state.global_step and state.global_step%1000==0: control.should_save=True
        return control
    def on_pre_optimizer_step(self,args,state,control,model=None,**kwargs):
        if state.global_step % 50: return
        layers={}
        for name,parameter in model.named_parameters():
            if parameter.grad is not None:
                key='.'.join(name.split('.')[:4])
                value=float(parameter.grad.detach().float().norm())
                if not np.isfinite(value): raise RuntimeError('Non-finite gradient: '+name)
                layers.setdefault(key,[]).append(value)
        self.gradients.append(dict(step=state.global_step,layers={k:float(np.mean(v)) for k,v in layers.items()}))
    def on_log(self,args,state,control,logs=None,**kwargs):
        row=dict(logs or {})
        row.update(step=state.global_step,epoch=state.epoch)
        self.logs.append(row)
        save_json(self.folder/'history.json',self.logs)
        save_json(self.folder/'gradient_flow.json',self.gradients)
        print(json.dumps(row),flush=True)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream: return [json.loads(line) for line in stream]


def write_jsonl(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='\n') as stream:
        for row in rows: stream.write(json.dumps(row,ensure_ascii=False)+'\n')


def prepare(args):
    folder=Path(args.output)/'prepared'; folder.mkdir(parents=True,exist_ok=True)
    split=Path(args.project)/'data/split'
    docs=read_validation(split/'val_testlike.csv')
    parts=partition_validation(docs,folder/'validation_partition.json')
    if args.rows==0:
        train_count,counts=stream_training(split/'train_rows.csv',args.raw_data,folder/'train.jsonl')
    else:
        training,counts=sample_training(split/'train_rows.csv',args.raw_data,args.rows,args.seed)
        write_jsonl(folder/'train.jsonl',training);train_count=len(training)
    for part,values in parts.items(): write_jsonl(folder/(part+'.jsonl'),values)
    identity=dict(seed=args.seed,requested_rows=args.rows,train_rows=train_count,source_counts=counts,
        split_hashes={p.name:digest(p) for p in split.glob('*.csv')},
        raw_hashes={name:digest(Path(args.raw_data)/name) for name in ['uk_geo_dataset.csv','ru_geo_dataset.csv','test.csv']},
        validation_sizes={k:len(v) for k,v in parts.items()},
        note='Training rows sampled only from existing manifest. Audit is grouped and frozen before model training.')
    save_json(folder/'identity.json',identity)
    # Save fixed IDs, enabling exact reproduction without relying on sampling implementation.
    # Streaming digest covers both order and content without a second million-ID list.
    save_json(folder/'train_ids.json',dict(train_jsonl_sha256=digest(folder/'train.jsonl'),rows=train_count))
    print(json.dumps(identity,indent=2),flush=True)


def dataset(rows,training=False):
    if training: rows=[r for r in rows if any(t!=-100 for t in r['labels'])]
    return Dataset.from_list(rows)


class CheckedTrainer(Trainer):
    def create_optimizer(self):
        optimizer=super().create_optimizer()
        if isinstance(optimizer,torch.optim.AdamW):
            for group in optimizer.param_groups: group['foreach']=False
        return optimizer
    def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
        result=super().compute_loss(model,inputs,return_outputs=return_outputs,**kwargs)
        loss=result[0] if return_outputs else result
        # Fully ignored inference windows have undefined token CE but valid logits.
        has_targets='labels' in inputs and bool((inputs['labels']!=-100).any())
        if has_targets and not bool(torch.isfinite(loss)):
            raise RuntimeError('Non-finite token loss; stop instead of hiding an unstable run')
        return result


def plots(folder,diagnostics):
    logs=diagnostics.logs
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for key in ['loss','eval_loss']:
        rows=[r for r in logs if key in r]
        axes[0].plot([r['step'] for r in rows],[r[key] for r in rows],label=key)
    rows=[r for r in logs if 'eval_f1' in r]
    axes[1].plot([r['step'] for r in rows],[r['eval_f1'] for r in rows],label='development F1')
    rows=[r for r in logs if 'learning_rate' in r]
    axes[2].plot([r['step'] for r in rows],[r['learning_rate'] for r in rows],label='learning rate')
    for ax in axes: ax.legend(); ax.set_xlabel('Optimizer step')
    fig.savefig(folder/'learning_curves.png',dpi=160);plt.close(fig)
    if diagnostics.gradients:
        names=sorted(set(k for row in diagnostics.gradients for k in row['layers']))
        values=np.array([[row['layers'].get(k,np.nan) for row in diagnostics.gradients] for k in names])
        fig,ax=plt.subplots(figsize=(11,max(4,len(names)*.22)),layout='constrained')
        im=ax.imshow(np.log10(np.maximum(values,1e-12)),aspect='auto')
        ax.set_yticks(range(len(names)),names,fontsize=6);ax.set_xlabel('Sampled optimizer steps')
        fig.colorbar(im,ax=ax,label='log10 gradient norm');fig.savefig(folder/'gradient_flow.png',dpi=160);plt.close(fig)


def training_arguments(args,folder):
    return TrainingArguments(output_dir=str(folder/'checkpoints'),num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,learning_rate=args.lr,
        weight_decay=args.weight_decay,optim=args.optimizer,lr_scheduler_type=args.scheduler,
        warmup_ratio=.1,eval_strategy='epoch',save_strategy='epoch',save_total_limit=1,
        load_best_model_at_end=True,metric_for_best_model='f1',greater_is_better=True,
        max_grad_norm=1.,bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,dataloader_num_workers=0,logging_steps=25,report_to=['wandb'],
        run_name=args.name,seed=args.seed,data_seed=args.seed,disable_tqdm=True,
        gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        save_safetensors=True,use_cpu=args.cpu)


def train(args):
    set_seed(args.seed);torch.set_num_threads(4)
    if not args.cpu and not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required, or explicitly use --cpu for smoke tests')
    folder=Path(args.output)/'runs'/args.name
    if (folder/'result.json').exists():
        print('Completed run exists:',folder,flush=True);return
    folder.mkdir(parents=True,exist_ok=True)
    config={k:v for k,v in vars(args).items() if k!='resume'}
    previous=folder/'config.json'
    if previous.exists():
        old=json.loads(previous.read_text(encoding='utf-8'));old.setdefault('cpu',False)
        if old!=config: raise ValueError('Run configuration changed; choose a different run name')
    if list((folder/'checkpoints').glob('checkpoint-*')) and not args.resume:
        raise ValueError('Checkpoint exists: use --resume')
    save_json(folder/'config.json',config)
    os.environ['WANDB_DIR']=str(folder.resolve())
    prepared=Path(args.output)/'prepared'
    preparation_identity=json.loads((prepared/'identity.json').read_text(encoding='utf-8'))
    if 'training_sha256' in preparation_identity and digest(prepared/'train.jsonl')!=preparation_identity['training_sha256']:
        raise ValueError('Variant training content changed after preparation')
    docs={p:read_jsonl(prepared/(p+'.jsonl')) for p in ['development','calibration']}
    docs['train']=load_dataset('json',data_files=str(prepared/'train.jsonl'),split='train',
                               cache_dir=str(prepared/'arrow'))
    from experiments.tokenizer_factory import load_ner_tokenizer
    tokenizer=load_ner_tokenizer(args.model,cache_dir=args.cache)
    model=AutoModelForTokenClassification.from_pretrained(args.model,cache_dir=args.cache,
        num_labels=3,id2label={0:'O',1:'B-LOC',2:'I-LOC'},label2id={'O':0,'B-LOC':1,'I-LOC':2})
    if hasattr(model.config,'reference_compile'): model.config.reference_compile=False
    rows,metadata,alignment={},{},{}
    for part,values in docs.items():
        if part=='train': continue
        rows[part],metadata[part],alignment[part]=encode_documents(values,tokenizer,args.max_length,args.stride)
    training_data=Dataset.from_generator(training_examples,gen_kwargs=dict(path=str(prepared/'train.jsonl'),
        tokenizer=tokenizer,max_length=args.max_length,stride=args.stride,stats_path=str(folder/'train_alignment.json')),
        cache_dir=str(folder/'encoded_arrow'))
    alignment['train']=json.loads((folder/'train_alignment.json').read_text())
    save_json(folder/'alignment.json',alignment)
    seen={normalize(d['text'][a:b]) for d in docs['train'] for a,b in d['spans']}
    save_json(folder/'seen_locations.json',sorted(seen))
    provenance_path=folder/'provenance.json'
    if provenance_path.exists():
        previous_provenance=json.loads(provenance_path.read_text(encoding='utf-8'))
        if previous_provenance['prepared']!=digest(prepared/'identity.json') or previous_provenance['train_ids']!=digest(prepared/'train_ids.json'):
            raise ValueError('Prepared data changed beneath an existing run')
    save_json(provenance_path,dict(prepared=digest(prepared/'identity.json'),
        train_ids=digest(prepared/'train_ids.json'),model=args.model,
        resolved_revision=getattr(model.config,'_commit_hash',None),torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        sources={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}))
    def compute_metrics(prediction):
        merged=merge_probabilities(prediction.predictions,metadata['development'])
        summary,_=evaluate(docs['development'],merged,.5,'bio')
        return {k:summary[k] for k in ['f1','precision','recall','exact_span_f1','macro_f1']}
    diagnostics=Diagnostics(folder)
    trainer=CheckedTrainer(model=model,args=training_arguments(args,folder),
        train_dataset=training_data,eval_dataset=dataset(rows['development']),
        processing_class=tokenizer,data_collator=DataCollatorForTokenClassification(tokenizer,pad_to_multiple_of=8),
        compute_metrics=compute_metrics,callbacks=[diagnostics,EarlyStoppingCallback(early_stopping_patience=2)])
    started=time.monotonic()
    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(str(folder/'model'));tokenizer.save_pretrained(folder/'model')
    trainer.compute_metrics=None
    outputs={}
    for part in ['development','calibration']:
        prediction=trainer.predict(dataset(rows[part]))
        outputs[part]=merge_probabilities(prediction.predictions,metadata[part])
    decoder,trials=tune(docs['calibration'],outputs['calibration'])
    save_json(folder/'decoder.json',dict(**decoder,selected_on='calibration',trials=trials))
    summaries={}
    for part in ['development','calibration']:
        summary,errors=evaluate(docs[part],outputs[part],seen=seen,**decoder)
        summaries[part]=summary;save_json(folder/(part+'_errors.json'),errors)
        error_report(folder,part)
    monitor_indices=np.random.default_rng(args.seed).choice(len(docs['train']),min(256,len(docs['train'])),replace=False)
    monitor=[docs['train'][int(i)] for i in monitor_indices]
    monitor_rows,monitor_meta,_=encode_documents(monitor,tokenizer,args.max_length,args.stride)
    monitor_p=trainer.predict(dataset(monitor_rows))
    summaries['train_monitor'],_=evaluate(monitor,merge_probabilities(monitor_p.predictions,monitor_meta),**decoder)
    result=dict(name=args.name,model=args.model,config=config,decoder=decoder,metrics=summaries,
        train_rows=len(docs['train']),seconds=time.monotonic()-started,
        best_checkpoint=trainer.state.best_model_checkpoint,best_metric=trainer.state.best_metric,
        public_lb=None,status='trained; local development and calibration evaluated; audit unopened')
    result['train_development_gap']=summaries['train_monitor']['f1']-summaries['development']['f1']
    save_json(folder/'result.json',result);plots(folder,diagnostics)
    import wandb
    if wandb.run: wandb.run.summary.update({'calibration_f1':summaries['calibration']['f1']});wandb.finish()
    print(json.dumps(result,indent=2),flush=True)
    del trainer,model;gc.collect();torch.cuda.empty_cache()


def audit(args):
    folder=Path(args.output)/'runs'/args.name
    result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    if (folder/'audit.json').exists(): raise ValueError('Audit already evaluated; do not tune repeatedly')
    docs=read_jsonl(Path(args.output)/'prepared/audit.jsonl')
    merged=predict(args,folder,docs)
    seen=set(json.loads((folder/'seen_locations.json').read_text(encoding='utf-8')))
    summary,errors=evaluate(docs,merged,seen=seen,**result['decoder'])
    save_json(folder/'audit.json',summary);save_json(folder/'audit_errors.json',errors)
    error_report(folder,'audit')
    print(json.dumps(summary,indent=2),flush=True)


def predict(args,folder,docs):
    config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    from experiments.tokenizer_factory import load_ner_tokenizer
    tokenizer=load_ner_tokenizer(folder/'model')
    model=AutoModelForTokenClassification.from_pretrained(folder/'model')
    if hasattr(model.config,'reference_compile'): model.config.reference_compile=False
    rows,metadata,_=encode_documents(docs,tokenizer,config['max_length'],config['stride'])
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=str(folder/'inference'),
        per_device_eval_batch_size=args.batch_size,report_to='none',disable_tqdm=True,use_cpu=args.cpu,
        bf16=not args.cpu and torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        data_collator=DataCollatorForTokenClassification(tokenizer,pad_to_multiple_of=8))
    return merge_probabilities(trainer.predict(dataset(rows)).predictions,metadata)


def submission(args):
    folder=Path(args.output)/'runs'/args.name
    result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    frame=pd.read_csv(Path(args.raw_data)/'test.csv',keep_default_na=False)
    if len(frame)!=477 or not frame.text_id.is_unique or frame.text_id.isna().any():
        raise ValueError('Unexpected test schema/IDs')
    docs=[dict(id=str(r.text_id),text=r.text,spans=[]) for r in frame.itertuples()]
    merged=predict(args,folder,docs)
    rows=[];span_rows=[]
    for doc,text_id in zip(docs,frame.text_id):
        spans,scores=decode(doc['text'],merged[doc['id']],**result['decoder'])
        rows.append(dict(text_id=text_id,locations=json.dumps([doc['text'][a:b] for a,b in spans],ensure_ascii=False)))
        span_rows.append(dict(text_id=text_id,spans=spans,confidence=scores))
    destination=Path(args.output)/'submissions';destination.mkdir(exist_ok=True)
    path=destination/(args.name+'.csv');pd.DataFrame(rows).to_csv(path,index=False)
    save_json(destination/(args.name+'_spans.json'),span_rows)
    save_json(destination/(args.name+'_metadata.json'),dict(sha256=digest(path),rows=len(rows),uploaded=False,decoder=result['decoder']))
    print('Created, NOT uploaded:',path,flush=True)


def report(args):
    root=Path(args.output); rows=[]
    for path in sorted((root/'runs').glob('*/result.json')):
        r=json.loads(path.read_text(encoding='utf-8'))
        for part in ['development','calibration']:
            if (path.parent/(part+'_errors.json')).exists() and not (path.parent/(part+'_error_summary.json')).exists():
                error_report(path.parent,part)
        audit_path=path.parent/'audit.json'
        a=json.loads(audit_path.read_text()) if audit_path.exists() else {}
        rows.append(dict(name=r['name'],model=r['model'],train_rows=r['train_rows'],
            development_f1=r['metrics']['development']['f1'],calibration_f1=r['metrics']['calibration']['f1'],
            audit_f1=a.get('f1'),public_lb=r.get('public_lb'),seconds=r['seconds'],**r['decoder']))
    columns=['name','model','train_rows','development_f1','calibration_f1','audit_f1','public_lb',
             'seconds','threshold','algorithm']
    pd.DataFrame(rows,columns=columns).to_csv(root/'comparison.csv',index=False)
    text='# Measured Transformer NER experiments\n\nNo ensembles. No Kaggle uploads. Missing scores are not zero.\n\n'
    for row in rows: text+='- '+json.dumps(row,ensure_ascii=False)+'\n'
    text+='\nDevelopment selects epochs; calibration selects decoder; audit is evaluated once after model selection.\n'
    audited=[r for r in rows if r['audit_f1'] is not None]
    if audited:
        selected=max(audited,key=lambda r:r['audit_f1'])
        text+='\n## Adequacy and limitations\n\n'
        text+=f"The locked model has held-out synthetic-post F1 {selected['audit_f1']:.6f}. "
        text+='Inspect precision/recall, exact boundaries, empty-post false positives, unseen-name slices, and gradient/loss curves in its run directory. '
        text+='This establishes measured local behavior, not adequacy on real Telegram posts. '
        text+='Round-3 adversarial validation still distinguishes synthetic posts from test. '
        text+='Local/Public LB pairs are listed when measured; one pair cannot establish correlation. '
        text+='Real-domain adequacy remains limited by test shift and public leaderboard uncertainty.\n'
    else: text+='\nNo final adequacy conclusion yet: training/model selection or audit is incomplete.\n'
    (root/'RESULTS.md').write_text(text,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train','audit','submission','report'])
    parser.add_argument('--project',default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--raw-data',default='data')
    parser.add_argument('--output',default='experiments/artifacts')
    parser.add_argument('--cache',default=None)
    parser.add_argument('--model',default='FacebookAI/xlm-roberta-base')
    parser.add_argument('--name',default='xlmr_adamw_linear')
    parser.add_argument('--rows',type=int,default=100000,help='0 = all manifest training rows')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=float,default=3)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--accumulation',type=int,default=2)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--weight-decay',type=float,default=.01)
    parser.add_argument('--optimizer',choices=['adamw_torch','adafactor'],default='adamw_torch')
    parser.add_argument('--scheduler',choices=['linear','cosine','constant_with_warmup'],default='linear')
    parser.add_argument('--max-length',type=int,default=256)
    parser.add_argument('--stride',type=int,default=64)
    parser.add_argument('--resume',default='')
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare': prepare(args)
    elif args.action in ['train','audit','submission']:
        from experiments.gpu_lease import gpu_lease
        if args.cpu:
            {'train':train,'audit':audit,'submission':submission}[args.action](args)
        else:
            with gpu_lease(args.action+' '+args.name):
                {'train':train,'audit':audit,'submission':submission}[args.action](args)
    else: report(args)


if __name__=='__main__': main()

