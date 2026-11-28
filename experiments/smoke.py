"""CPU end-to-end integration check with a tiny random BERT, not a scored model."""
import argparse
import json
from pathlib import Path

from transformers import BertConfig,BertForTokenClassification,BertTokenizerFast
from experiments.data import save_json
from experiments.run import write_jsonl,read_jsonl,main


def build(destination,prepared):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    model=destination/'tiny_bert';model.mkdir(exist_ok=True)
    vocabulary=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','Київ','у','Я','живу','.']
    (model/'vocab.txt').write_text('\n'.join(vocabulary),encoding='utf-8')
    tokenizer=BertTokenizerFast(vocab_file=str(model/'vocab.txt'),do_lower_case=False)
    tokenizer.save_pretrained(model)
    BertForTokenClassification(BertConfig(vocab_size=len(vocabulary),hidden_size=24,num_hidden_layers=1,
        num_attention_heads=2,intermediate_size=32,num_labels=3)).save_pretrained(model)
    target=destination/'prepared';target.mkdir(exist_ok=True)
    for part in ['train','development','calibration','audit']:
        pool=read_jsonl(Path(prepared)/(part+'.jsonl'))
        docs=[d for d in pool if d['spans']][:8]+[d for d in pool if not d['spans']][:8]
        write_jsonl(target/(part+'.jsonl'),docs)
    save_json(target/'identity.json',dict(smoke=True,not_a_quality_experiment=True))
    save_json(target/'train_ids.json',dict(smoke=True))
    return model


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--prepared',required=True)
    args=parser.parse_args();print(build(args.output,args.prepared))
