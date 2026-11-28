"""Sequential GPU experiments, then train selected recipe on ALL training rows.

Never uploads anything. Restartable at completed-run boundaries.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw-data',required=True)
    parser.add_argument('--cache',default=None)
    parser.add_argument('--output',default='experiments/artifacts')
    parser.add_argument('--screen-rows',type=int,default=24000)
    parser.add_argument('--screen-epochs',type=int,default=3)
    parser.add_argument('--final-rows',type=int,default=0,help='0 = ALL frozen manifest rows')
    parser.add_argument('--skip-final',action='store_true')
    parser.add_argument('--wait-pid',type=int,default=0)
    args=parser.parse_args()
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    screen=root/'screening'
    env=dict(os.environ,PYTHONIOENCODING='utf-8',WANDB_MODE=os.getenv('WANDB_MODE','offline'))
    if args.wait_pid:
        import psutil
        while psutil.pid_exists(args.wait_pid):
            (root/'suite_status.json').write_text(json.dumps(dict(status='waiting for existing first run',pid=args.wait_pid)),encoding='utf-8')
            time.sleep(30)
    def run(action,output,extra=()):
        command=[sys.executable,'-m','experiments.run',action,'--raw-data',args.raw_data,'--output',str(output)]
        if args.cache: command+=['--cache',args.cache]
        command+=list(map(str,extra))
        print('RUN',command,flush=True)
        (root/'suite_status.json').write_text(json.dumps(dict(status='running',command=command)),encoding='utf-8')
        try: subprocess.run(command,check=True,env=env)
        except subprocess.CalledProcessError as error:
            (root/'suite_status.json').write_text(json.dumps(dict(status='failed',command=command,exit_code=error.returncode)),encoding='utf-8')
            raise
    if not (screen/'prepared/identity.json').exists():
        run('prepare',screen,['--rows',args.screen_rows])
    variants=[
        ('xlmr_adamw_linear','FacebookAI/xlm-roberta-base','adamw_torch','linear',2e-5,.01),
        ('ukr_adamw_linear','youscan/ukr-roberta-base','adamw_torch','linear',2e-5,.01),
        ('mdeberta_adamw_linear','microsoft/mdeberta-v3-base','adamw_torch','linear',2e-5,.01),
        ('xlmr_adamw_cosine','FacebookAI/xlm-roberta-base','adamw_torch','cosine',2e-5,.01),
        ('xlmr_adafactor_linear','FacebookAI/xlm-roberta-base','adafactor','linear',2e-5,.01),
        ('xlmr_lr1e5_wd005','FacebookAI/xlm-roberta-base','adamw_torch','linear',1e-5,.05),
    ]
    for name,model,optimizer,scheduler,lr,decay in variants:
        result=screen/'runs'/name/'result.json'
        if not result.exists():
            extra=['--name',name,'--model',model,'--optimizer',optimizer,'--scheduler',scheduler,
                   '--lr',lr,'--weight-decay',decay,'--epochs',args.screen_epochs]
            checkpoints=screen/'runs'/name/'checkpoints'
            prior=sorted(checkpoints.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
            if prior: extra+=['--resume',prior[-1]]
            run('train',screen,extra)
        run('report',screen)
    # Recipe selection uses development only; audit is unopened.
    results=[json.loads(p.read_text(encoding='utf-8')) for p in (screen/'runs').glob('*/result.json')]
    selected=max(results,key=lambda r:r['metrics']['development']['f1'])
    lock=root/'selection.json'
    selection=dict(name=selected['name'],model=selected['model'],config=selected['config'],
                   policy='Best screening development F1 after calibration-only decoder selection; audit unopened',
                   final_rows=args.final_rows)
    if lock.exists() and json.loads(lock.read_text(encoding='utf-8'))!=selection:
        raise ValueError('Locked model selection changed')
    lock.write_text(json.dumps(selection,indent=2),encoding='utf-8')
    if args.skip_final:
        (root/'suite_status.json').write_text(json.dumps(dict(status='screening_complete',selected=selected['name'],audit_opened=False)),encoding='utf-8')
        return
    if selected['model']=='microsoft/mdeberta-v3-base':
        av=root/'selected_encoder_av'
        if not (av/'result.json').exists():
            command=[sys.executable,'-m','experiments.av_selected','--model',selected['model'],'--output',str(av)]
            if args.cache: command+=['--cache',args.cache]
            subprocess.run(command,check=True,env=env)
    final=root/'full_training'
    if not (final/'prepared/identity.json').exists(): run('prepare',final,['--rows',args.final_rows])
    name='final_'+selected['name']
    c=selected['config']
    if not (final/'runs'/name/'result.json').exists():
        extra=['--name',name,'--model',selected['model'],'--optimizer',c['optimizer'],
               '--scheduler',c['scheduler'],'--lr',c['lr'],'--weight-decay',c['weight_decay']]
        prior=sorted((final/'runs'/name/'checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
        if prior: extra+=['--resume',prior[-1]]
        run('train',final,extra)
    if not (final/'runs'/name/'audit.json').exists(): run('audit',final,['--name',name])
    run('submission',final,['--name',name]);run('report',final)
    (root/'suite_status.json').write_text(json.dumps(dict(status='complete',selected=name,uploaded=False)),encoding='utf-8')


if __name__=='__main__': main()
