"""Serial full NER experiments; frozen split, no audit or Kaggle uploads."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from experiments.data import digest, save_json
from experiments.gpu_lease import gpu_lease

ROOT=Path('experiments/artifacts')
OUTPUT=ROOT/'encoder_round3'
STATE=ROOT/'encoder_round3_status.json'
JOBS=[
    ('FacebookAI/xlm-roberta-large','xlmr_large_adamw_cosine_24k',1,16,'cosine'),
    ('jhu-clsp/mmBERT-small','mmbert_small_adamw_linear_24k',4,4,'linear'),
    ('Goader/modern-liberta-large','modern_liberta_adamw_linear_24k',1,16,'linear'),
    ('Goader/liberta-large-v2','liberta_v2_adamw_linear_24k',1,16,'linear'),
]

def main():
    prepared=OUTPUT/'prepared';prepared.mkdir(parents=True,exist_ok=True)
    baseline=ROOT/'screening/prepared'
    for name in ['train.jsonl','development.jsonl','calibration.jsonl','audit.jsonl','identity.json','train_ids.json','validation_partition.json']:
        target=prepared/name
        if target.exists():
            assert digest(target)==digest(baseline/name), 'Split mismatch: '+name
        else: shutil.copyfile(baseline/name,target)
    assets={r['model']:r for r in json.loads((ROOT/'candidate_checks/assets.json').read_text())}
    records=[]
    for index,(model,name,batch,accum,scheduler) in enumerate(JOBS):
        folder=OUTPUT/'runs'/name
        if (folder/'result.json').exists():
            records.append(dict(name=name,status='already_complete'));continue
        state=dict(status='running_or_waiting_for_gpu',model=model,name=name,job=index+1,
            total_jobs=len(JOBS),queue=[j[1] for j in JOBS[index+1:]],epochs=3,
            source_texts=24000,optimizer='adamw_torch',scheduler=scheduler,uploaded=False,audit_opened=False)
        save_json(STATE,state)
        if model.startswith('Goader/'):
            # Readiness checks are separate from model-quality evaluation.
            probe_python=r'D:/ai_lab_2/DL-assignment-2-cnn/tmp/a4_candidates_env/Scripts/python.exe'
            with gpu_lease('readiness '+model):
                check=subprocess.run([probe_python,'-m','experiments.candidate_probe','--model',model,'--stage','gpu'])
            proof=ROOT/'candidate_checks'/(model.replace('/','__')+'_gpu.json')
            if check.returncode or not proof.exists() or json.loads(proof.read_text()).get('status')!='passed':
                records.append(dict(name=name,status='skipped_failed_readiness'))
                save_json(OUTPUT/'queue_results.json',records);continue
        cmd=[sys.executable,'-m','experiments.run','train','--output',str(OUTPUT),
            '--raw-data','D:/A3/A3/data','--model',assets[model]['path'],'--name',name,
            '--batch-size',str(batch),'--accumulation',str(accum),'--epochs','3',
            '--optimizer','adamw_torch','--scheduler',scheduler,'--lr','2e-5','--weight-decay','0.01']
        checkpoints=list((folder/'checkpoints').glob('checkpoint-*'))
        if checkpoints:
            raise RuntimeError('Interrupted job requires explicit resume: '+name)
        print('START',name,datetime.now(timezone.utc).isoformat(),flush=True)
        run=subprocess.run(cmd)
        records.append(dict(name=name,status='complete' if run.returncode==0 else 'failed',exit_code=run.returncode))
        save_json(OUTPUT/'queue_results.json',records)
        if run.returncode and index==0:
            save_json(STATE,dict(status='failed',name=name,exit_code=run.returncode));return
        if run.returncode==0:
            subprocess.run([sys.executable,'-m','experiments.run','report','--output',str(OUTPUT)],check=True)
    save_json(STATE,dict(status='complete',results=records,uploaded=False,audit_opened=False))

if __name__=='__main__': main()
