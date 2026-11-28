"""Serial candidate checks alongside the existing GPU queue; no audit/uploads."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd
import psutil
from experiments.data import save_json
from experiments.gpu_lease import gpu_lease

ROOT=Path('experiments/artifacts/candidate_checks')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait-pid',type=int,default=0);args=parser.parse_args()
    repos=json.loads((ROOT/'repositories.json').read_text());state=ROOT/'status.json'
    rows=[]
    def report():
        save_json(ROOT/'results.json',rows)
        table=[]
        for r in rows:
            gpu=r.get('gpu',{});token=r.get('tokenizer',{})
            table.append(dict(model=r['model'],offsets=token.get('status'),gpu_status=gpu.get('status'),
                mode=gpu.get('mode'),mini_dev_f1=gpu.get('metrics',{}).get('f1'),
                peak_gib=gpu.get('peak_allocated_gib'),error=gpu.get('error',token.get('error'))))
        pd.DataFrame(table).to_csv(ROOT/'comparison.csv',index=False)
    def probe(model,stage,lora=False):
        suffix=stage+('_lora' if lora else '')
        result=ROOT/(model.replace('/','__')+'_'+suffix+'.json')
        if not result.exists():
            command=[sys.executable,'-m','experiments.candidate_probe','--model',model,'--stage',stage]
            if lora: command+=['--lora']
            with (ROOT/(model.replace('/','__')+'_'+suffix+'.log')).open('w',encoding='utf-8') as log:
                completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if completed.returncode and not result.exists():
                save_json(result,dict(status='failed',error='Worker exited '+str(completed.returncode)+'; inspect its log'))
        return json.loads(result.read_text(encoding='utf-8'))
    for repo in repos:
        model=repo['model'];save_json(state,dict(status='waiting_for_assets',model=model,audit_opened=False))
        while True:
            assets=json.loads((ROOT/'assets.json').read_text()) if (ROOT/'assets.json').exists() else []
            asset=next((a for a in assets if a['model']==model),None)
            if asset: break
            time.sleep(5)
        if asset.get('error'):
            rows.append(dict(model=model,gpu=dict(status='download_failed',error=asset['error'])));report();continue
        row=dict(model=model,revision=repo['revision']);rows.append(row)
        if 'gliner' not in model.lower():
            save_json(state,dict(status='tokenizer_check',model=model,audit_opened=False))
            row['tokenizer']=probe(model,'tokenizer');report()
            if row['tokenizer']['status']!='passed': continue
        if model=='microsoft/mdeberta-v3-base':
            prior=json.loads(Path('experiments/artifacts/screening/runs/mdeberta_adamw_linear/result.json').read_text(encoding='utf-8'))
            row['gpu']=dict(status='passed',mode='reused completed 24k/3-epoch training',
                calibration_f1=prior['metrics']['calibration']['f1'],note='Existing measured model; no redundant retraining')
            report();continue
        if args.wait_pid:
            save_json(state,dict(status='waiting_for_existing_training',pid=args.wait_pid,model=model,audit_opened=False))
            while psutil.pid_exists(args.wait_pid): time.sleep(5)
            args.wait_pid=0
        save_json(state,dict(status='waiting_for_gpu_lease',model=model,audit_opened=False))
        with gpu_lease('candidate '+model):
            save_json(state,dict(status='gpu_check',model=model,audit_opened=False))
            row['gpu']=probe(model,'gpu')
            if row['gpu']['status']=='resource_limit' and 'gliner' not in model.lower():
                row['full_finetune_attempt']=row['gpu'];row['gpu']=probe(model,'gpu',lora=True)
        report()
    save_json(state,dict(status='complete',models=len(rows),audit_opened=False,uploaded=False,
        note='Encoders: compatibility/training health only, not a trained NER ranking. Ready NER models: 128-post mini-development evaluation.'))
    report()


if __name__=='__main__': main()
