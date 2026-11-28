"""Full-corpus A4 training in Colab, with verified Google Drive checkpoints."""
import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

JOBS=[
 dict(name='modern_liberta_full',model='Goader/modern-liberta-large',revision='06f229dccb0a7d9e3d47256fb3818425abca44da',scheduler='linear'),
 dict(name='xlmr_large_cosine_full',model='FacebookAI/xlm-roberta-large',revision='c23d21b0620b635a76227c604d44e43a9f0ee389',scheduler='cosine'),
 dict(name='liberta_v2_full',model='Goader/liberta-large-v2',revision='a1ab60b37100b4f9e39148eb02e15dd4ab71d851',scheduler='linear'),
]
ROOT=Path('/content/a4_full')
PERSIST=None
STOP=False

def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def write_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+'.tmp')
 temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');temp.replace(path)

def remove_owned(path,root):
 path,root=Path(path),Path(root)
 if not path.resolve().is_relative_to(root.resolve()) or path.resolve()==root.resolve():
  raise ValueError('Refusing cleanup outside the owned job directory')
 if path.exists():shutil.rmtree(path)

def commit_tree(source,destination,include=None):
 """Commit a new immutable directory; a manifest is written after all files."""
 source,destination=Path(source),Path(destination)
 if not source.is_dir():raise FileNotFoundError('Checkpoint source is missing: '+str(source))
 if (destination/'mirror_manifest.json').exists():return
 temp=destination.with_name(destination.name+'.incomplete')
 if temp.exists():remove_owned(temp,destination.parent)
 temp.mkdir(parents=True)
 manifest={}
 for file in sorted(source.rglob('*')):
  if not file.is_file():continue
  relative=file.relative_to(source)
  if include is not None and not include(relative):continue
  target=temp/relative;target.parent.mkdir(parents=True,exist_ok=True)
  digest=hashlib.sha256()
  with file.open('rb') as src,target.open('wb') as dst:
   while True:
    chunk=src.read(8*1024*1024)
    if not chunk:break
    digest.update(chunk);dst.write(chunk)
   dst.flush()
  if target.stat().st_size!=file.stat().st_size:raise OSError('Incomplete checkpoint copy')
  manifest[str(relative)]=dict(bytes=file.stat().st_size,sha256=digest.hexdigest())
 if not manifest:raise ValueError('Refusing to commit an empty checkpoint')
 write_json(temp/'mirror_manifest.json',manifest)
 temp.rename(destination)

def restore_tree(source,destination):
 source,destination=Path(source),Path(destination)
 manifest=json.loads((source/'mirror_manifest.json').read_text(encoding='utf-8'))
 destination.mkdir(parents=True,exist_ok=True)
 for relative,expected in manifest.items():
  target=destination/relative
  if not target.resolve().is_relative_to(destination.resolve()):raise ValueError('Unsafe checkpoint path')
  if target.exists() and target.stat().st_size==expected['bytes'] and sha(target)==expected['sha256']:continue
  target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/relative,target)
  if sha(target)!=expected['sha256']:raise ValueError('Checkpoint checksum mismatch: '+relative)

def weight_file(relative):
 return relative.name not in {'optimizer.pt','scheduler.pt','training_args.bin','rng_state.pth','scaler.pt'} and not relative.name.startswith('rng_state_')

def verify_inputs(root):
 prepared=root/'prepared'
 identity=json.loads((prepared/'identity.json').read_text(encoding='utf-8'))
 assert identity['train_rows']==1798712 and identity['source_counts']=={'ua':999999,'ru':798713}
 assert sha(prepared/'train.jsonl')==identity['training_sha256']
 sizes={}
 for part in ('development','calibration','audit'):
  with (prepared/(part+'.jsonl')).open(encoding='utf-8') as stream:sizes[part]=sum(1 for _ in stream)
 assert sizes=={'development':1536,'calibration':513,'audit':514}
 return identity

def checked_resume_batch(state, saved_arguments, target_effective_batch=16):
 """Keep checkpoint sampling geometry; reject the legacy mixed-batch resume."""
 batch=int(state.get('train_batch_size') or saved_arguments['batch_size'])
 accumulation=int(saved_arguments['accumulation'])
 if batch!=int(saved_arguments['batch_size']) or batch*accumulation!=target_effective_batch:
  raise ValueError('Unsafe checkpoint: actual saved batch/accumulation differs from the fixed effective batch. '
                   'Preserve this checkpoint for diagnosis; do not silently resume or edit its trainer_state.json.')
 return batch,accumulation


def configure_full_run(persistent,local_output,identity,checkpoint_steps):
 import torch
 from transformers import EarlyStoppingCallback,TrainerCallback
 from experiments import run

 class FullTrainer(run.CheckedTrainer):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs)
   # All three epochs must cover the full pool; no early stopping on a tiny slice.
   self.remove_callback(EarlyStoppingCallback)

 original_arguments=run.training_arguments
 def arguments(args,folder):
  value=original_arguments(args,folder)
  value.eval_strategy='steps';value.save_strategy='steps'
  value.eval_steps=checkpoint_steps;value.save_steps=checkpoint_steps
  value.save_total_limit=2;value.logging_steps=100;value.group_by_length=True
  value.dataloader_num_workers=2;value.dataloader_persistent_workers=True;value.dataloader_prefetch_factor=2
  value.bf16=torch.cuda.is_bf16_supported();value.fp16=not value.bf16
  value.tf32=torch.cuda.get_device_capability()[0]>=8
  return value

 class FullDiagnostics(run.Diagnostics):
  def __init__(self,folder):
   super().__init__(folder);self.remote=persistent/'jobs'/self.folder.name;self.started=time.monotonic();self.initial_step=0
   self.remote.mkdir(parents=True,exist_ok=True);self.last_save=time.monotonic()
   for filename,attribute in [('history.json','logs'),('gradient_flow.json','gradients')]:
    if (self.folder/filename).exists():setattr(self,attribute,json.loads((self.folder/filename).read_text(encoding='utf-8')))
  def on_train_begin(self,args,state,control,**kwargs):
   self.initial_step=state.global_step
   actual_batch=int(state.train_batch_size or args.train_batch_size)
   if actual_batch*args.gradient_accumulation_steps!=16:
    raise RuntimeError('Actual Trainer effective batch changed; refusing optimizer updates')
   print('TRAIN_BUDGET',json.dumps(dict(step=state.global_step,max_steps=state.max_steps,
       actual_batch=actual_batch,accumulation=args.gradient_accumulation_steps,effective_batch=16)),flush=True)
  def on_step_end(self,args,state,control,**kwargs):
   requested=STOP or (persistent/'STOP_AFTER_CHECKPOINT').exists()
   if requested:
    control.should_save=True;control.should_training_stop=True;control.should_evaluate=False
   elif time.monotonic()-self.last_save>1800:
    control.should_save=True;control.should_evaluate=True
   return control
  def on_epoch_end(self,args,state,control,**kwargs):
   control.should_evaluate=True;control.should_save=True;return control
  def on_log(self,args,state,control,logs=None,**kwargs):
   super().on_log(args,state,control,logs,**kwargs)
   write_json(self.remote/'live_status.json',dict(step=state.global_step,max_steps=state.max_steps,
       epoch=state.epoch,logs=logs or {},runtime_elapsed_seconds=time.monotonic()-self.started,
       steps_since_resume=state.global_step-self.initial_step,
       time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  def on_save(self,args,state,control,**kwargs):
   checkpoint=Path(args.output_dir)/('checkpoint-'+str(state.global_step))
   remote_checkpoint=self.remote/'checkpoints'/checkpoint.name
   remote_checkpoint.parent.mkdir(parents=True,exist_ok=True)
   print('SYNC_CHECKPOINT',state.global_step,flush=True)
   commit_tree(checkpoint,remote_checkpoint)
   best_path=Path(state.best_model_checkpoint) if state.best_model_checkpoint else checkpoint
   best_remote=self.remote/'best'/best_path.name;best_remote.parent.mkdir(parents=True,exist_ok=True)
   commit_tree(best_path,best_remote,weight_file)
   write_json(self.remote/'resume.json',dict(latest=checkpoint.name,best=best_path.name,
       step=state.global_step,epoch=state.epoch,train_sha256=identity['training_sha256']))
   print('CHECKPOINT_COMMITTED',state.global_step,flush=True)
   # Keep the prior committed checkpoint until its replacement is complete.
   for previous in (self.remote/'checkpoints').glob('checkpoint-*'):
    if previous!=remote_checkpoint:remove_owned(previous,self.remote)
   for previous in (self.remote/'best').glob('checkpoint-*'):
    if previous!=best_remote:remove_owned(previous,self.remote)
   for filename in ('history.json','gradient_flow.json','config.json','provenance.json','alignment.json','train_alignment.json','seen_locations.json'):
    if (self.folder/filename).exists():shutil.copyfile(self.folder/filename,self.remote/filename)
   self.last_save=time.monotonic()
   if STOP or (persistent/'STOP_AFTER_CHECKPOINT').exists():
    write_json(self.remote/'paused.json',dict(step=state.global_step,checkpoint=checkpoint.name))
    raise TrainingPaused()

 run.CheckedTrainer=FullTrainer;run.training_arguments=arguments;run.Diagnostics=FullDiagnostics
 return run

class TrainingPaused(BaseException):pass

def worker(args,job):
 import torch
 from huggingface_hub import snapshot_download
 persistent=Path(args.persistent);output=ROOT/'artifacts/full';output.mkdir(parents=True,exist_ok=True)
 prepared=output/'prepared'
 if not prepared.exists():prepared.symlink_to(ROOT/'prepared',target_is_directory=True)
 identity=verify_inputs(ROOT)
 remote=persistent/'jobs'/job['name'];remote.mkdir(parents=True,exist_ok=True)
 local=output/'runs'/job['name']
 if (remote/'complete.json').exists():print('ALREADY_COMPLETE',job['name'],flush=True);return
 gpu=torch.cuda.get_device_properties(0);gib=gpu.total_memory/2**30
 batch=16 if gib>=35 else 8 if gib>=22 else 4
 accumulation=16//batch
 pinned=snapshot_download(job['model'],revision=job['revision'],cache_dir='/content/a4_hf',
  allow_patterns=['config.json','*.safetensors','pytorch_model.bin','tokenizer*','special_tokens_map.json','spm.model','sentencepiece.bpe.model','added_tokens.json'])
 namespace=argparse.Namespace(action='train',project=str(ROOT),raw_data=str(ROOT/'raw_data'),output=str(output),cache='/content/a4_hf',
  model=pinned,name=job['name'],rows=0,seed=42,epochs=3.,batch_size=batch,accumulation=accumulation,lr=2e-5,
  weight_decay=.01,optimizer='adamw_torch',scheduler=job['scheduler'],max_length=256,stride=64,resume='',cpu=False)
 local.mkdir(parents=True,exist_ok=True)
 if (remote/'resume.json').exists():
  resumed=json.loads((remote/'resume.json').read_text(encoding='utf-8'))
  assert resumed['train_sha256']==identity['training_sha256']
  for kind,key in [('checkpoints','latest'),('best','best')]:
   restore_tree(remote/kind/resumed[key],local/'checkpoints'/resumed[key])
  for filename in ('history.json','gradient_flow.json'):
   if (remote/filename).exists():shutil.copyfile(remote/filename,local/filename)
  namespace.resume=str(local/'checkpoints'/resumed['latest'])
  saved_state=json.loads((Path(namespace.resume)/'trainer_state.json').read_text(encoding='utf-8'))
  # This is our own, hash-verified training_args.bin, never an external pickle.
  saved_args=torch.load(Path(namespace.resume)/'training_args.bin',map_location='cpu',weights_only=False)
  batch,accumulation=checked_resume_batch(saved_state,dict(
      batch_size=saved_args.per_device_train_batch_size,accumulation=saved_args.gradient_accumulation_steps))
  namespace.batch_size=batch;namespace.accumulation=accumulation
  print('RESUME',job['name'],resumed['step'],'batch',batch,'accumulation',accumulation,flush=True)
 # A different Colab GPU may require a different microbatch. The effective batch
 # and total optimizer-step budget remain unchanged; record that transition.
 previous=local/'config.json'
 desired={k:v for k,v in vars(namespace).items() if k!='resume'}
 if previous.exists() and json.loads(previous.read_text(encoding='utf-8'))!=desired:
  write_json(remote/'runtime_transition.json',dict(previous=json.loads(previous.read_text(encoding='utf-8')),current=desired))
  write_json(previous,desired)
 run=configure_full_run(persistent,output,identity,args.checkpoint_steps)
 write_json(remote/'launch.json',dict(**job,gpu=gpu.name,gpu_memory_gib=gib,effective_batch=16,
     per_device_batch=batch,accumulation=accumulation,train_rows=1798712,epochs=3,
     torch_version=torch.__version__,python_version=sys.version,train_sha256=identity['training_sha256']))
 try:
  from experiments.gpu_lease import gpu_lease
  with gpu_lease('full corpus '+job['name']):run.train(namespace)
 except TrainingPaused:
  print('PAUSED_SAFELY',job['name'],flush=True);raise SystemExit(20)
 # Export the selected model and diagnostics without optimizer duplication.
 for file in local.iterdir():
  if file.is_file():shutil.copyfile(file,remote/file.name)
 commit_tree(local/'model',remote/'model')
 if (local/'wandb').exists():commit_tree(local/'wandb',remote/'wandb')
 write_json(remote/'complete.json',dict(status='complete',model=job['model'],result=json.loads((local/'result.json').read_text(encoding='utf-8'))))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--persistent',required=True)
 parser.add_argument('--worker',choices=[job['name'] for job in JOBS]);parser.add_argument('--checkpoint-steps',type=int,default=10000)
 args=parser.parse_args();os.environ['WANDB_MODE']='offline';os.environ['TOKENIZERS_PARALLELISM']='false'
 os.environ['WANDB_PROJECT']='ai301-a4-full-corpus'
 os.chdir(ROOT);persistent=Path(args.persistent);persistent.mkdir(parents=True,exist_ok=True)
 if args.worker:
  def stop_handler(*_):
   global STOP;STOP=True
  signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
  worker(args,next(job for job in JOBS if job['name']==args.worker));return
 verify_inputs(ROOT)
 import torch
 if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime before starting full training')
 free=shutil.disk_usage(persistent).free/2**30
 if free<40:raise RuntimeError(f'Only {free:.1f} GiB free on Drive; allow at least 40 GiB for three resumable full-model runs')
 active=None
 def parent_stop_handler(*_):
  global STOP;STOP=True
  if active is not None and active.poll() is None:active.send_signal(signal.SIGINT)
 signal.signal(signal.SIGINT,parent_stop_handler);signal.signal(signal.SIGTERM,parent_stop_handler)
 for index,job in enumerate(JOBS):
  if (persistent/'jobs'/job['name']/'complete.json').exists():continue
  if STOP or (persistent/'STOP_AFTER_CHECKPOINT').exists():
   print('STOP_AFTER_CHECKPOINT is present; remove it only when intentionally resuming');return
  write_json(persistent/'queue_status.json',dict(status='running',model=job['model'],job=index+1,total_jobs=3,remaining=[j['model'] for j in JOBS[index+1:]]))
  command=[sys.executable,'-u','-m','experiments.colab_full','--persistent',str(persistent),'--worker',job['name'],'--checkpoint-steps',str(args.checkpoint_steps)]
  active=subprocess.Popen(command);exit_code=active.wait()
  if exit_code:
   write_json(persistent/'queue_status.json',dict(status='paused' if exit_code==20 else 'needs_attention',model=job['model'],exit_code=exit_code))
   raise SystemExit(exit_code)
 summaries={job['name']:json.loads((persistent/'jobs'/job['name']/'result.json').read_text(encoding='utf-8')) for job in JOBS}
 write_json(persistent/'queue_status.json',dict(status='complete',models=list(summaries)))
 write_json(persistent/'all_results.json',summaries)
 print('ALL_THREE_MODELS_COMPLETE',flush=True)

if __name__=='__main__':main()
