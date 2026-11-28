"""Round-3 AV for a newly selected encoder, using the original 5-fold protocol."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('WANDB_MODE','offline')
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer,AutoModelForSequenceClassification,Trainer,TrainingArguments,set_seed
from experiments.data import save_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    parser.add_argument('--input',default='data/av/round3.csv');parser.add_argument('--output',required=True)
    parser.add_argument('--cache',default=None);args=parser.parse_args()
    folder=Path(args.output);folder.mkdir(parents=True,exist_ok=True)
    with Path(args.input).open(encoding='utf-8',newline=None) as stream: frame=pd.read_csv(stream)
    if frame.text.duplicated().any(): raise ValueError('Use group CV when duplicate AV texts exist')
    scores=np.zeros(len(frame));fold_ids=np.zeros(len(frame),dtype=int)
    tokenizer=AutoTokenizer.from_pretrained(args.model,cache_dir=args.cache)
    def dataset(indices):
        encoded=tokenizer(list(frame.iloc[indices].text),max_length=256,truncation=True,padding='max_length')
        return Dataset.from_dict(dict(encoded,labels=list(frame.iloc[indices].label)))
    for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(frame,frame.label)):
        set_seed(42)
        model=AutoModelForSequenceClassification.from_pretrained(args.model,cache_dir=args.cache,num_labels=2)
        # Encoder LR 1e-5, classifier LR 1e-3, matching the historical AV notebooks.
        encoder=list(model.base_model.parameters());encoder_ids={id(p) for p in encoder}
        head=[p for p in model.parameters() if id(p) not in encoder_ids]
        optimizer=torch.optim.AdamW([dict(params=encoder,lr=1e-5),dict(params=head,lr=1e-3)])
        from transformers import get_linear_schedule_with_warmup
        steps=3*int(np.ceil(len(tr)/16))
        scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*steps),steps)
        trainer=Trainer(model=model,args=TrainingArguments(output_dir=str(folder/f'fold{fold}'),
            per_device_train_batch_size=16,per_device_eval_batch_size=16,num_train_epochs=3,
            save_strategy='no',report_to='none',disable_tqdm=True,gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant':False},
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported()),train_dataset=dataset(tr),
            optimizers=(optimizer,scheduler))
        trainer.train();logits=trainer.predict(dataset(va)).predictions
        scores[va]=torch.softmax(torch.tensor(logits),dim=1)[:,1].numpy();fold_ids[va]=fold
        del trainer,model;torch.cuda.empty_cache()
    frame[['text_id','label']].assign(fold=fold_ids,score=scores).to_csv(folder/'oof.csv',index=False)
    save_json(folder/'result.json',dict(model=args.model,roc_auc=float(roc_auc_score(frame.label,scores)),
        pr_auc=float(average_precision_score(frame.label,scores)),rows=len(frame),folds=5,
        note='Same backbone as NER, separate sequence-classification head; no NER test labels'))


if __name__=='__main__': main()
