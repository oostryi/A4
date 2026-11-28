"""Full 24k NER runs for verified new encoders, sharing the original split."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil
from experiments.data import digest,save_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait-pid',type=int,default=0);args=parser.parse_args()
    root=Path('experiments/artifacts');state=root/'new_encoders_status.json'
    if args.wait_pid:
        save_json(state,dict(status='waiting for candidate checks',pid=args.wait_pid))
        while psutil.pid_exists(args.wait_pid): time.sleep(10)
    output=root/'new_encoders';prepared=output/'prepared';prepared.mkdir(parents=True,exist_ok=True)
    baseline=root/'screening/prepared'
    for name in ['train.jsonl','development.jsonl','calibration.jsonl','audit.jsonl','identity.json','train_ids.json','validation_partition.json']:
        target=prepared/name
        if target.exists() and digest(target)!=digest(baseline/name): raise ValueError('New-encoder split changed')
        if not target.exists(): shutil.copyfile(baseline/name,target)
    assets={r['model']:r for r in json.loads((root/'candidate_checks/assets.json').read_text())}
    for model,name,batch,accumulation in [('jhu-clsp/mmBERT-base','mmbert_base_24k',4,4),
                                        ('FacebookAI/xlm-roberta-large','xlmr_large_24k',1,16)]:
        folder=output/'runs'/name
        if (folder/'result.json').exists(): continue
        proof=root/'candidate_checks'/(model.replace('/','__')+'_gpu.json')
        if not proof.exists() or json.loads(proof.read_text())['status']!='passed':
            raise ValueError('Encoder has not passed its GPU readiness check: '+model)
        command=[sys.executable,'-m','experiments.run','train','--raw-data','D:/A3/A3/data',
            '--output',str(output),'--model',assets[model]['path'],'--name',name,
            '--batch-size',str(batch),'--accumulation',str(accumulation)]
        checkpoints=sorted((folder/'checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
        if checkpoints: command+=['--resume',str(checkpoints[-1])]
        save_json(state,dict(status='running or waiting for GPU lease',model=model,name=name,
                            epochs=3,source_sentences=24000,effective_batch=16,audit_opened=False))
        try: subprocess.run(command,check=True)
        except subprocess.CalledProcessError as error:
            save_json(state,dict(status='failed',model=model,exit_code=error.returncode));raise
        subprocess.run([sys.executable,'-m','experiments.run','report','--output',str(output)],check=True)
    save_json(state,dict(status='complete',audit_opened=False,uploaded=False))


if __name__=='__main__': main()
