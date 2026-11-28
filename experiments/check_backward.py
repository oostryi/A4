"""Actual pretrained mDeBERTa forward/backward health check before a long run."""
import argparse
import json
import sys
from pathlib import Path
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')

import torch
from transformers import AutoModelForTokenClassification,AutoTokenizer,DataCollatorForTokenClassification,set_seed
from experiments.data import encode_documents,save_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    parser.add_argument('--cache',default=None);parser.add_argument('--prepared',required=True)
    parser.add_argument('--output',required=True);args=parser.parse_args()
    torch.set_num_threads(4);set_seed(42)
    tokenizer=AutoTokenizer.from_pretrained(args.model,cache_dir=args.cache)
    model=AutoModelForTokenClassification.from_pretrained(args.model,cache_dir=args.cache,num_labels=3).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    docs=[]
    with Path(args.prepared).open(encoding='utf-8') as stream:
        for line in stream:
            doc=json.loads(line)
            if doc['spans']: docs.append(doc)
            if len(docs)==8: break
    rows,_,stats=encode_documents(docs,tokenizer)
    rows=[r for r in rows if any(t!=-100 for t in r['labels'])]
    collator=DataCollatorForTokenClassification(tokenizer,pad_to_multiple_of=8)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
    losses=[];norms=[];model.train()
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        for i in range(2):
            batch={k:v.cuda() for k,v in collator(rows[i*2:i*2+2]).items()}
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(**batch).loss/2
            if not torch.isfinite(loss): raise RuntimeError('Non-finite health-check loss')
            loss.backward();losses.append(float(loss.detach())*2)
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        if not torch.isfinite(torch.tensor(norm)): raise RuntimeError('Non-finite gradients')
        norms.append(norm);optimizer.step()
    record=dict(model=args.model,optimizer_steps=3,backward_passes=6,losses=losses,
                gradient_norms=norms,use_reentrant=False,passed=True,alignment=stats)
    save_json(args.output,record);print(json.dumps(record),flush=True)


if __name__=='__main__': main()
