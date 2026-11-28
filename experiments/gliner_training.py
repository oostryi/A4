"""GLiNER LoRA fine-tuning on the frozen A4 split; no audit or uploads."""
import argparse
import json
import math
from pathlib import Path
import sys
import re
import os
import shutil
import numpy as np
import torch
from transformers import Trainer,TrainingArguments,TrainerCallback,set_seed
from gliner import GLiNER
from gliner.data_processing.tokenizer import WordsSplitter
from peft import get_peft_model,LoraConfig
from experiments.data import save_json,digest
from experiments.evaluation import counts,from_counts,normalize
from experiments.candidate_probe import char_windows
from experiments.gpu_lease import gpu_lease

for stream in (sys.stdout,sys.stderr):
    if hasattr(stream,'reconfigure'): stream.reconfigure(encoding='utf-8')

def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines()]

def load_model(asset):
    # Explicit regex/whitespace splitter avoids Stanza downloads and preserves offsets.
    stage=Path('experiments/artifacts/gliner_training/assets')/asset['model'].replace('/','__')
    stage.mkdir(parents=True,exist_ok=True)
    for source in Path(asset['path']).iterdir():
        target=stage/source.name
        if source.name=='gliner_config.json' or target.exists(): continue
        if source.is_file():
            try: os.link(source,target)
            except OSError: shutil.copy2(source,target)
    config=json.loads((Path(asset['path'])/'gliner_config.json').read_text(encoding='utf-8'))
    config['words_splitter_type']='whitespace'
    save_json(stage/'gliner_config.json',config)
    kwargs=dict(local_files_only=True,dtype=torch.float32,low_cpu_mem_usage=True,
                strict=True,
                cache_dir=r'D:/ai_lab_2/DL-assignment-2-cnn/tmp/a4_hf')
    if asset['weight']=='model.bf16.safetensors':
        kwargs.update(variant='bf16',dtype=torch.bfloat16)
    model=GLiNER.from_pretrained(str(stage),**kwargs)
    model.float()
    model.config.words_splitter_type='whitespace'
    encoder=model.model.token_rep_layer.bert_layer.model
    if hasattr(encoder.config,'use_cache'): encoder.config.use_cache=False
    if hasattr(encoder,'gradient_checkpointing_enable'):
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    names=[name for name,module in encoder.named_modules() if isinstance(module,torch.nn.Linear)]
    candidates=['q','v','query_proj','value_proj','query','value','q_proj','v_proj']
    targets=[name for name in candidates if any(n.split('.')[-1]==name for n in names)]
    if not targets: raise ValueError('No supported LoRA attention projections')
    adapted=get_peft_model(encoder,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
                                              target_modules=targets,bias='none'))
    model.model.token_rep_layer.bert_layer.model=adapted
    return model,targets

def examples(docs,model):
    tokenizer=model.data_processor.transformer_tokenizer
    rows=[]; stats=dict(source_documents=len(docs),windows=0,excluded_unaligned=0,excluded_crossing=0)
    for doc in docs:
        for start,end in char_windows(doc['text'],tokenizer,min(224,int(model.config.max_len)-32)):
            stats['windows']+=1
            if any(a<end and b>start and not start<=a<b<=end for a,b in doc['spans']):
                stats['excluded_crossing']+=1;continue
            text=doc['text'][start:end]
            pieces=list(model.data_processor.words_splitter(text))
            if not pieces: continue
            starts={a:i for i,(_,a,b) in enumerate(pieces)}
            ends={b:i for i,(_,a,b) in enumerate(pieces)}
            labels=[];invalid=False
            for a,b in doc['spans']:
                if not start<=a<b<=end: continue
                if a-start not in starts or b-start not in ends:
                    invalid=True;break
                i,j=starts[a-start],ends[b-start]
                if j-i+1>model.config.max_width: invalid=True;break
                labels.append((i,j,'location'))
            if invalid: stats['excluded_unaligned']+=1;continue
            rows.append(dict(tokenized_text=[p[0] for p in pieces],ner=labels,ner_labels=['location']))
    stats['training_windows']=len(rows)
    if not rows: raise ValueError('No valid training windows')
    # Do not silently train on a severely incompatible label conversion.
    if (stats['excluded_unaligned']+stats['excluded_crossing'])/max(1,stats['windows'])>.1:
        raise ValueError('More than 10% of windows have unsupported entity boundaries: '+str(stats))
    return rows,stats

def predict_docs(model,docs):
    model.eval(); all_predictions={}; tokenizer=model.data_processor.transformer_tokenizer
    with torch.no_grad():
        for index,doc in enumerate(docs):
            candidates={}
            for start,end in char_windows(doc['text'],tokenizer,min(224,int(model.config.max_len)-32)):
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=next(model.parameters()).is_cuda):
                    entities=model.predict_entities(doc['text'][start:end],['location'],threshold=.05)
                for ent in entities:
                    a,b=start+int(ent['start']),start+int(ent['end'])
                    if doc['text'][a:b]!=ent['text']: raise ValueError('Invalid prediction offset')
                    candidates[a,b]=max(candidates.get((a,b),0.),float(ent['score']))
            all_predictions[doc['id']]=[(a,b,s) for (a,b),s in candidates.items()]
            if (index+1)%128==0: print('PREDICT',index+1,'/',len(docs),flush=True)
    return all_predictions

def score(docs,predictions,threshold,seen):
    total=np.zeros(3,dtype=int);span_total=total.copy();slices={'seen':total.copy(),'unseen':total.copy()}
    macro=[];exact=neg=negfp=0;errors=[]
    for doc in docs:
        selected=[]
        for a,b,s in sorted(predictions[doc['id']],key=lambda x:-x[2]):
            if s>=threshold and not any(a<d and b>c for c,d in selected): selected.append((a,b))
        selected.sort();text=doc['text'];gold=[text[a:b] for a,b in doc['spans']];pred=[text[a:b] for a,b in selected]
        local=counts(gold,pred);total+=local;span_total+=counts(doc['spans'],selected,tuple)
        macro.append(from_counts(*local)['f1']);exact+=set(map(normalize,gold))==set(map(normalize,pred))
        if not gold: neg+=1;negfp+=bool(pred)
        for name in slices:
            predicate=lambda value:(normalize(value) in seen)==(name=='seen')
            slices[name]+=counts(list(filter(predicate,gold)),list(filter(predicate,pred)))
        if local[1] or local[2]: errors.append(dict(id=doc['id'],text=text,gold=gold,predicted=pred,
            gold_spans=doc['spans'],predicted_spans=selected,tp=local[0],fp=local[1],fn=local[2]))
    return dict(**from_counts(*total),exact_span_f1=from_counts(*span_total)['f1'],macro_f1=float(np.mean(macro)),
                exact_set_accuracy=exact/len(docs),empty_text_fp_rate=negfp/neg if neg else None,
                novelty={k:from_counts(*v) for k,v in slices.items()},rows=len(docs),threshold=threshold,
                algorithm='score_greedy_nonoverlap'),errors

class LossTrainer(Trainer):
    def _load_from_checkpoint(self,resume_from_checkpoint,model=None):
        target=model or self.model
        target.load_state_dict(torch.load(Path(resume_from_checkpoint)/'lora_full_state.pt',map_location='cpu',weights_only=True))
    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        outputs=model(**inputs,reduction='mean',alpha=-1,gamma=0.,negatives=1.,masking='none')
        loss=outputs.loss if hasattr(outputs,'loss') else outputs['loss']
        if loss is None or not torch.isfinite(loss): raise RuntimeError('Non-finite GLiNER loss')
        return (loss,outputs) if return_outputs else loss
    def save_model(self,output_dir=None,_internal_call=False):
        path=Path(output_dir or self.args.output_dir);path.mkdir(parents=True,exist_ok=True)
        torch.save(self.model.state_dict(),path/'lora_full_state.pt')
        torch.save(self.args,path/'training_args.bin')
        self.model.data_processor.transformer_tokenizer.save_pretrained(path/'tokenizer')

class Monitor(TrainerCallback):
    def __init__(self,folder,docs,seen,smoke=False):
        self.folder=folder;self.docs=docs;self.seen=seen;self.best=-1;self.history=[];self.smoke=smoke;self.gradients=[]
        if (folder/'best_epoch.json').exists(): self.best=json.loads((folder/'best_epoch.json').read_text(encoding='utf-8'))['f1']
        if (folder/'history.json').exists(): self.history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
        if (folder/'gradient_flow.json').exists(): self.gradients=json.loads((folder/'gradient_flow.json').read_text(encoding='utf-8'))
    def on_pre_optimizer_step(self,args,state,control,model=None,**kwargs):
        if state.global_step%50: return
        layers={}
        for name,parameter in model.named_parameters():
            if parameter.grad is not None:
                value=float(parameter.grad.detach().float().norm())
                if not np.isfinite(value): raise RuntimeError('Non-finite parameter gradient: '+name)
                layers[name]=value
        self.gradients.append(dict(step=state.global_step,layers=layers))
        save_json(self.folder/'gradient_flow.json',self.gradients)
    def on_log(self,args,state,control,logs=None,**kwargs):
        if logs:
            row=dict(logs,step=state.global_step,epoch=state.epoch);self.history.append(row)
            save_json(self.folder/'history.json',self.history);print(json.dumps(row),flush=True)
    def on_epoch_end(self,args,state,control,model=None,**kwargs):
        predictions=predict_docs(model,self.docs)
        metrics,_=score(self.docs,predictions,.5,self.seen)
        self.on_log(args,state,control,{f'eval_{k}':v for k,v in metrics.items() if isinstance(v,(int,float))})
        if metrics['f1']>self.best:
            self.best=metrics['f1']
            torch.save(model.state_dict(),self.folder/'best_lora_state.pt')
            save_json(self.folder/'best_epoch.json',dict(epoch=state.epoch,step=state.global_step,f1=self.best))
        model.train()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);parser.add_argument('--name',required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--accumulation',type=int,default=4)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    set_seed(42);torch.set_num_threads(4)
    asset=next(a for a in json.loads(Path('experiments/artifacts/candidate_checks/assets.json').read_text(encoding='utf-8')) if a['model']==args.model)
    output=Path('experiments/artifacts/gliner_training' if not args.smoke else 'experiments/artifacts/gliner_smoke')
    folder=output/'runs'/args.name;folder.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('WANDB_MODE','offline')
    os.environ['WANDB_DIR']=str(folder.resolve())
    if (folder/'result.json').exists(): print('Already trained',args.name);return
    existing=sorted((folder/'checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    if existing and not args.smoke:
        # These are checkpoints produced locally by this script, not untrusted files.
        if (existing[-1]/'training_args.bin').exists():
            previous_args=torch.load(existing[-1]/'training_args.bin',map_location='cpu',weights_only=False)
            args.batch_size=previous_args.per_device_train_batch_size
            args.accumulation=previous_args.gradient_accumulation_steps
        elif (folder/'pause_status.json').exists():
            pause=json.loads((folder/'pause_status.json').read_text(encoding='utf-8'))
            args.batch_size=pause['per_device_batch_size'];args.accumulation=pause['accumulation']
        else:
            saved=json.loads((existing[-1]/'trainer_state.json').read_text(encoding='utf-8'))
            previous=json.loads((folder/'config.json').read_text(encoding='utf-8'))
            args.batch_size=saved['train_batch_size']
            args.accumulation=previous['effective_batch']//args.batch_size
    prepared=Path('experiments/artifacts/screening/prepared')
    train=read(prepared/'train.jsonl');development=read(prepared/'development.jsonl');calibration=read(prepared/'calibration.jsonl')
    if args.smoke:
        train=[d for d in train if d['spans']][:64];development=development[:2];calibration=calibration[:2]
    model,targets=load_model(asset)
    cache=folder/'training_windows.jsonl';identity=folder/'training_windows_identity.json'
    expected=dict(train_sha256=digest(prepared/'train.jsonl'),revision=asset['revision'],splitter='whitespace',token_budget=224,max_width=model.config.max_width)
    if not args.smoke and cache.exists() and identity.exists() and json.loads(identity.read_text(encoding='utf-8'))==expected:
        rows=read(cache);alignment=json.loads((folder/'alignment.json').read_text(encoding='utf-8'))
    else:
        rows,alignment=examples(train,model);save_json(folder/'alignment.json',alignment)
        if not args.smoke:
            with cache.open('w',encoding='utf-8') as stream:
                for row in rows: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            save_json(identity,expected)
    if args.smoke: rows=rows[:2]
    seen={normalize(d['text'][a:b]) for d in train for a,b in d['spans']}
    config=dict(model=args.model,revision=asset['revision'],train_mode='LoRA encoder + trainable NER head',
                lora_r=8,lora_alpha=16,lora_targets=targets,source_texts=len(train),epochs=3,
                words_splitter='whitespace',seed=42,audit_opened=False,uploaded=False,
                optimizer='adamw_torch',scheduler='linear',lr=2e-5,weight_decay=.01,
                train_windows=len(rows),max_text_tokens=224,effective_batch=args.batch_size*args.accumulation,
                per_device_batch_size=args.batch_size,accumulation=args.accumulation,
                parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                train_manifest_sha256=digest(prepared/'train.jsonl'),
                validation_partition_sha256=digest(prepared/'validation_partition.json'))
    save_json(folder/'config.json',config)
    if args.prepare_only:
        print('PREPARED',args.name,json.dumps(alignment),flush=True);return
    collator=model._create_data_collator()
    monitor=Monitor(folder,development,seen,args.smoke)
    training_args=TrainingArguments(output_dir=str(folder/'checkpoints'),num_train_epochs=3,
        max_steps=2 if args.smoke else -1,per_device_train_batch_size=1 if args.smoke else args.batch_size,
        gradient_accumulation_steps=args.accumulation if not args.smoke else 1,
        learning_rate=2e-5,weight_decay=.01,lr_scheduler_type='linear',warmup_ratio=0. if args.smoke else .1,
        optim='adamw_torch',bf16=not args.cpu,use_cpu=args.cpu,remove_unused_columns=False,
        save_strategy='no' if args.smoke else 'epoch',save_total_limit=2,logging_steps=1 if args.smoke else 25,
        report_to='none' if args.smoke else 'wandb',run_name=args.name,dataloader_num_workers=0,
        max_grad_norm=1.,disable_tqdm=True,seed=42)
    trainer=LossTrainer(model=model,args=training_args,train_dataset=rows,data_collator=collator,callbacks=[monitor])
    trainer.model_accepts_loss_kwargs=False
    for group in trainer.create_optimizer().param_groups: group['foreach']=False
    tracked=next(p for n,p in model.named_parameters() if 'lora_B' in n)
    before=tracked.detach().cpu().clone() if args.smoke else None
    checkpoints=sorted((folder/'checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    if args.smoke:
        delta=float((tracked.detach().cpu()-before).norm())
        if not delta>0: raise RuntimeError('LoRA weights did not update')
        save_json(folder/'weight_update_check.json',dict(lora_weight_delta_norm=delta))
    model.load_state_dict(torch.load(folder/'best_lora_state.pt',map_location='cpu',weights_only=True))
    cal_predictions=predict_docs(model,calibration)
    trials=[score(calibration,cal_predictions,t,seen)[0] for t in [.1,.3,.5,.6,.7,.8,.9,.95]]
    best=max(trials,key=lambda r:(r['f1'],r['precision']));threshold=best['threshold']
    save_json(folder/'decoder.json',dict(threshold=threshold,algorithm='score_greedy_nonoverlap',selected_on='calibration',trials=trials))
    metrics={}
    for part,docs,predictions in [('development',development,predict_docs(model,development)),('calibration',calibration,cal_predictions)]:
        metrics[part],errors=score(docs,predictions,threshold,seen)
        save_json(folder/(part+'_errors.json'),errors);save_json(folder/(part+'_predictions.json'),predictions)
    if not args.smoke:
        encoder=model.model.token_rep_layer.bert_layer.model
        model.model.token_rep_layer.bert_layer.model=encoder.merge_and_unload()
        model.save_pretrained(folder/'model')
    save_json(folder/'result.json',dict(name=args.name,model=args.model,train_rows=len(train),config=config,
        metrics=metrics,decoder=dict(threshold=threshold,algorithm='score_greedy_nonoverlap'),public_lb=None,
        best_metric=monitor.best,best_checkpoint=str(folder/'best_lora_state.pt'),
        status='smoke_only' if args.smoke else 'trained; audit unopened'))
    if not args.smoke:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        loss_rows=[r for r in monitor.history if 'loss' in r]
        axes[0].plot([r['step'] for r in loss_rows],[r['loss'] for r in loss_rows]);axes[0].set_title('Training loss')
        eval_rows=[r for r in monitor.history if 'eval_f1' in r]
        axes[1].plot([r['epoch'] for r in eval_rows],[r['eval_f1'] for r in eval_rows],marker='o');axes[1].set_title('Development F1 at threshold 0.5')
        fig.tight_layout();fig.savefig(folder/'learning_curves.png',dpi=160);plt.close(fig)
        if monitor.gradients:
            fig,axis=plt.subplots(figsize=(9,4))
            steps=[r['step'] for r in monitor.gradients]
            for prefix in ('lora','head'):
                values=[]
                for row in monitor.gradients:
                    norms=[v for name,v in row['layers'].items() if ('lora_' in name)==(prefix=='lora')]
                    values.append(float(np.mean(norms)) if norms else float('nan'))
                axis.plot(steps,values,label=prefix)
            axis.set_yscale('log');axis.set_xlabel('Optimizer step');axis.set_ylabel('Mean parameter gradient norm after clipping')
            axis.legend();fig.tight_layout();fig.savefig(folder/'gradient_flow.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    if '--cpu' in sys.argv or '--prepare-only' in sys.argv: main()
    else:
        with gpu_lease('GLiNER training '+sys.argv[sys.argv.index('--name')+1]): main()

