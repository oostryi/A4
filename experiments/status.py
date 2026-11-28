"""Lightweight progress view; does not import torch or touch training."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='experiments/artifacts')
    args=parser.parse_args();root=Path(args.output)
    state=root/'suite_status.json'
    if state.exists(): print(state.read_text(encoding='utf-8'))
    followup=root/'followup_status.json'
    if followup.exists(): print(followup.read_text(encoding='utf-8'))
    for folder in sorted(root.glob('*/runs/*')):
        if folder.parent.parent.name.startswith('smoke'): continue
        result=folder/'result.json';history=folder/'history.json'
        if result.exists():
            record=json.loads(result.read_text(encoding='utf-8'))
            print(folder.name,'COMPLETE',record['metrics'])
        elif history.exists():
            records=json.loads(history.read_text(encoding='utf-8'))
            if records:
                last=records[-1]
                evaluations=[r for r in records if 'eval_f1' in r]
                print(folder.name,'RUNNING/INCOMPLETE','step',last['step'],'epoch',round(last['epoch'],3),
                      'last development F1',evaluations[-1]['eval_f1'] if evaluations else 'not evaluated')
    print('No leaderboard scores are inferred from local scores.')


if __name__=='__main__': main()
