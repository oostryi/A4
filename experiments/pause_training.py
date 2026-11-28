"""Request an exact optimizer-boundary checkpoint in an existing A4 Trainer."""
import gc
import json
from pathlib import Path
from datetime import datetime,timezone
from transformers import TrainerCallback

class PauseAfterCheckpoint(TrainerCallback):
    def __init__(self,folder): self.folder=Path(folder)
    def on_step_end(self,args,state,control,**kwargs):
        control.should_save=True
        control.should_training_stop=True
        return control
    def on_save(self,args,state,control,**kwargs):
        checkpoint=Path(args.output_dir)/('checkpoint-'+str(state.global_step))
        required=['lora_full_state.pt','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json']
        if any(not (checkpoint/name).exists() for name in required):
            raise RuntimeError('Incomplete pause checkpoint: '+str(checkpoint))
        saved=json.loads((checkpoint/'trainer_state.json').read_text(encoding='utf-8'))
        if saved['global_step']!=state.global_step: raise RuntimeError('Checkpoint step mismatch')
        receipt=dict(status='paused_by_user',step=state.global_step,epoch=state.epoch,
            checkpoint=str(checkpoint.resolve()),per_device_batch_size=args.per_device_train_batch_size,
            accumulation=args.gradient_accumulation_steps,stopped_at_utc=datetime.now(timezone.utc).isoformat(),
            resume_command='D:/ai_lab_2/DL-assignment-2-cnn/tmp/a4_candidates_env/Scripts/python.exe -m experiments.gliner_training --model urchade/gliner_multi-v2.1 --name gliner_multi_lora_24k --batch-size '+str(args.per_device_train_batch_size)+' --accumulation '+str(args.gradient_accumulation_steps))
        (self.folder/'pause_status.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        print('PAUSED_AFTER_SAVED_CHECKPOINT',json.dumps(receipt),flush=True)
        # Do not execute the normal end-of-training calibration/final-result path.
        raise SystemExit(0)

def request_pause():
    trainers=[o for o in gc.get_objects() if type(o).__name__=='LossTrainer' and
              hasattr(o,'args') and 'gliner_multi_lora_24k' in o.args.output_dir]
    if len(trainers)!=1: raise RuntimeError('Expected exactly one matching active Trainer, got '+str(len(trainers)))
    trainer=trainers[0]
    folder=Path(trainer.args.output_dir).parent
    if not any(type(c).__name__=='PauseAfterCheckpoint' for c in trainer.callback_handler.callbacks):
        trainer.add_callback(PauseAfterCheckpoint(folder))
    (folder/'pause_requested.json').write_text(json.dumps(dict(step_at_request=trainer.state.global_step,
        requested_at_utc=datetime.now(timezone.utc).isoformat())),encoding='utf-8')
    print('CHECKPOINT_AND_PAUSE_REQUESTED',trainer.state.global_step,flush=True)
