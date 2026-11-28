"""Authorized round 2: screen, language/pair ablations, 100k, up to two uploads.

No ensembles and no audit evaluation. All long operations write durable status.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from experiments.data import save_json
from experiments.data_variants import prepare_variant


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--raw-data',required=True)
    parser.add_argument('--cache',required=True);parser.add_argument('--artifacts',default='experiments/artifacts')
    parser.add_argument('--wait-pid',type=int,default=0);parser.add_argument('--submit-shortlist',action='store_true')
    args=parser.parse_args();root=Path(args.artifacts);state=root/'followup_status.json'
    env=dict(os.environ,PYTHONIOENCODING='utf-8',WANDB_MODE='offline')
    def invoke(command,stage):
        save_json(state,dict(status='running',stage=stage,command=command,audit_opened=False))
        print('RUN',stage,command,flush=True)
        try: subprocess.run([sys.executable]+command,check=True,env=env)
        except subprocess.CalledProcessError as error:
            save_json(state,dict(status='failed',stage=stage,exit_code=error.returncode,audit_opened=False));raise
    if args.wait_pid:
        save_json(state,dict(status='waiting',stage='existing screening queue',pid=args.wait_pid,audit_opened=False))
        while psutil.pid_exists(args.wait_pid): time.sleep(20)
    invoke(['-m','experiments.suite','--raw-data',args.raw_data,'--cache',args.cache,
            '--output',str(root),'--skip-final'],'finish model/optimizer screening')
    baseline=root/'screening'
    base_data=json.loads((baseline/'prepared/identity.json').read_text(encoding='utf-8'))
    base_ratio=base_data['source_counts']['ru']/base_data['train_rows']
    variants=[('ua_only',0.,False),('ua93_ru07',.07,False),('paired_baseline',base_ratio,True)]
    phases=[baseline]
    def train(output,name,model='FacebookAI/xlm-roberta-base',optimizer='adamw_torch',scheduler='linear',lr=2e-5,wd=.01,paired=False):
        if (output/'runs'/name/'result.json').exists(): return
        extra=['-m','experiments.run','train','--raw-data',args.raw_data,'--cache',args.cache,'--output',str(output),
            '--name',name,'--model',model,'--optimizer',optimizer,'--scheduler',scheduler,'--lr',str(lr),
            '--weight-decay',str(wd),'--batch-size','4' if paired else '8']
        checkpoints=sorted((output/'runs'/name/'checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
        if checkpoints: extra+=['--resume',str(checkpoints[-1])]
        invoke(extra,'train '+name)
    def records():
        result=[]
        for phase in phases:
            for path in (phase/'runs').glob('*/result.json'):
                row=json.loads(path.read_text(encoding='utf-8'))
                result.append((phase,row))
        return result
    def report():
        import pandas as pd
        rows=[]
        for phase,r in records():
            identity=json.loads((phase/'prepared/identity.json').read_text(encoding='utf-8'))
            rows.append(dict(name=r['name'],model=r['model'],source_sentences=identity.get('source_sentences',identity['train_rows']),
                train_documents=r['train_rows'],ru_fraction=identity['source_counts']['ru']/sum(identity['source_counts'].values()),
                paired=identity.get('variant_plan',{}).get('paired',False),
                development_f1=r['metrics']['development']['f1'],calibration_f1=r['metrics']['calibration']['f1'],
                public_lb=r.get('public_lb'),threshold=r['decoder']['threshold'],merging=r['decoder']['algorithm']))
        pd.DataFrame(rows).to_csv(root/'round2_comparison.csv',index=False)
        return rows
    for label,fraction,paired in variants:
        phase=root/('data_'+label);phases.append(phase)
        save_json(state,dict(status='preparing',stage=label,audit_opened=False))
        prepare_variant('.',root,phase,24000,fraction,paired)
        train(phase,'xlmr_'+label,paired=paired);report()
    screened=records();selected_phase,selected=max(screened,key=lambda item:item[1]['metrics']['development']['f1'])
    source=json.loads((selected_phase/'prepared/identity.json').read_text(encoding='utf-8'))
    fraction=source['source_counts']['ru']/sum(source['source_counts'].values())
    paired=source.get('variant_plan',{}).get('paired',False)
    lock=dict(model=selected['model'],name=selected['name'],phase=str(selected_phase),
              development_f1=selected['metrics']['development']['f1'],ru_fraction=fraction,paired=paired,
              policy='Local development ranking only; audit unopened; 100k scaling is a separate experiment')
    lock_path=root/'round2_selection.json'
    if lock_path.exists() and json.loads(lock_path.read_text(encoding='utf-8'))!=lock:
        raise ValueError('Round-2 model selection changed')
    save_json(lock_path,lock)
    scaled=root/'scale_100k';phases.append(scaled)
    save_json(state,dict(status='preparing',stage='100k selected recipe',audit_opened=False))
    prepare_variant('.',root,scaled,100000,fraction,paired)
    c=selected['config'];name='scale100k_'+selected['name']
    train(scaled,name,selected['model'],c['optimizer'],c['scheduler'],c['lr'],c['weight_decay'],paired)
    report()
    candidates=[(selected_phase,selected),(scaled,json.loads((scaled/'runs'/name/'result.json').read_text(encoding='utf-8')))]
    receipts=[];baseline_f1=json.loads((baseline/'runs/xlmr_adamw_linear/result.json').read_text(encoding='utf-8'))['metrics']['development']['f1']
    if args.submit_shortlist:
        for phase,r in candidates:
            if r.get('public_lb') is not None or r['metrics']['development']['f1']<baseline_f1: continue
            if r['model']=='microsoft/mdeberta-v3-base':
                av=root/'selected_encoder_av'
                if not (av/'result.json').exists():
                    invoke(['-m','experiments.av_selected','--model',r['model'],'--output',str(av),'--cache',args.cache],'AV selected mDeBERTa')
            invoke(['-m','experiments.run','submission','--output',str(phase),'--name',r['name'],
                    '--raw-data',args.raw_data,'--batch-size','4'],'predict '+r['name'])
            invoke(['-m','experiments.kaggle_submit','--output',str(phase),'--name',r['name'],
                    '--raw-data',args.raw_data,'--allow-upload'],'Kaggle '+r['name'])
            receipts.append(str(phase/'submissions'/(r['name']+'_kaggle.json')));report()
    save_json(state,dict(status='complete',stage='round2',audit_opened=False,submission_receipts=receipts,
        note='100k stage completed; full 1.8M training remains a separate later decision after measured scaling results'))
    report()


if __name__=='__main__': main()
