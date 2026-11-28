"""Complete all eight candidates serially, reusing completed full runs."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil
from experiments.data import digest,save_json

ROOT=Path('experiments/artifacts')
STATE=ROOT/'all_models_status.json'
JOBS=[
 ('FacebookAI/xlm-roberta-large','xlmr_large_adamw_cosine_24k','encoder_round3',1,16,'cosine'),
 ('jhu-clsp/mmBERT-base','mmbert_base_24k','new_encoders',4,4,'linear'),
 ('microsoft/mdeberta-v3-base','mdeberta_adamw_linear','screening',8,2,'linear'),
 ('jhu-clsp/mmBERT-small','mmbert_small_adamw_linear_24k','encoder_round3',4,4,'linear'),
 ('Goader/modern-liberta-large','modern_liberta_adamw_linear_24k','encoder_round3',1,16,'linear'),
 ('Goader/liberta-large-v2','liberta_v2_adamw_linear_24k','encoder_round3',1,16,'linear'),
 ('urchade/gliner_multi-v2.1','gliner_multi_lora_24k','gliner_training',1,16,'linear'),
 ('knowledgator/gliner-x-large','gliner_xlarge_lora_24k','gliner_training',1,16,'linear'),
]

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--wait-pid',type=int,default=0);args=parser.parse_args()
 records=[]
 if args.wait_pid:
  save_json(STATE,dict(status='waiting_for_current_training',pid=args.wait_pid,total_models=8,uploaded=False,audit_opened=False))
  while psutil.pid_exists(args.wait_pid): time.sleep(5)
 assets={r['model']:r for r in json.loads((ROOT/'candidate_checks/assets.json').read_text(encoding='utf-8'))}
 for index,(model,name,phase,batch,accum,scheduler) in enumerate(JOBS):
  folder=ROOT/phase/'runs'/name;result=folder/'result.json'
  if result.exists():
   records.append(dict(model=model,name=name,status='complete',reused=True,result=str(result)))
   save_json(ROOT/'all_models_results.json',records);continue
  save_json(STATE,dict(status='training_or_waiting_for_gpu',model=model,name=name,job=index+1,total_models=8,
   remaining=[j[0] for j in JOBS[index+1:]],completed=records,uploaded=False,audit_opened=False))
  if 'gliner' in model.lower():
   python=r'D:/ai_lab_2/DL-assignment-2-cnn/tmp/a4_candidates_env/Scripts/python.exe'
   command=[python,'-u','-m','experiments.gliner_training','--model',model,'--name',name]
  else:
   python=r'D:/ai_lab_2/DL-assignment-2-cnn/tmp/a4_env/Scripts/python.exe'
   command=[python,'-u','-m','experiments.run','train','--raw-data','D:/A3/A3/data','--output',str(ROOT/phase),
    '--name',name,'--model',assets[model]['path'],'--epochs','3','--batch-size',str(batch),
    '--accumulation',str(accum),'--optimizer','adamw_torch','--scheduler',scheduler,'--lr','2e-5','--weight-decay','0.01']
   checkpoints=sorted((folder/'checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
   if checkpoints: command+=['--resume',str(checkpoints[-1])]
  print('START',name,datetime.now(timezone.utc).isoformat(),flush=True)
  finished=subprocess.run(command)
  success=finished.returncode==0 and result.exists()
  records.append(dict(model=model,name=name,status='complete' if success else 'failed',exit_code=finished.returncode,result=str(result)))
  save_json(ROOT/'all_models_results.json',records)
 save_json(STATE,dict(status='complete' if all(r['status']=='complete' for r in records) else 'needs_repair',
  completed=records,uploaded=False,audit_opened=False))

if __name__=='__main__':
 import os
 if os.name=='nt':
  import ctypes
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 try: main()
 finally:
  if os.name=='nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
