"""Explicit, receipt-backed single-model Kaggle submission; no retried uploads."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
from datetime import datetime,timezone

if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from experiments.data import digest,save_json

COMPETITION='kse-ua-location-extraction-2026'


def submit(output,name,raw_data,allow_upload=False):
    if not allow_upload: raise ValueError('Upload must be explicitly enabled')
    root=Path(output);path=root/'submissions'/(name+'.csv')
    frame=pd.read_csv(path,keep_default_na=False)
    test=pd.read_csv(Path(raw_data)/'test.csv',keep_default_na=False)
    if list(frame.columns)!=['text_id','locations'] or len(frame)!=477 or not frame.text_id.is_unique:
        raise ValueError('Invalid submission schema')
    if list(frame.text_id)!=list(test.text_id): raise ValueError('Submission ID order changed')
    for value in frame.locations:
        values=json.loads(value)
        if not isinstance(values,list) or any(not isinstance(s,str) or not s.strip() for s in values):
            raise ValueError('Invalid entity strings')
    sha=digest(path);receipt=path.with_name(name+'_kaggle.json')
    record=json.loads(receipt.read_text(encoding='utf-8')) if receipt.exists() else {}
    if record and record['sha256']!=sha: raise ValueError('Previously submitted file changed')
    api=KaggleApi();api.authenticate()
    marker=f'A4 exp2 {name} sha={sha[:12]}'
    if not record.get('ref'):
        # Recover acceptance after a client crash before writing its receipt.
        previous=api.competition_submissions(COMPETITION) or []
        matching=[s for s in previous if marker in str(getattr(s,'description',''))]
        if matching:
            reference=matching[0].ref
        else:
            response=api.competition_submit(str(path.resolve()),marker,COMPETITION,quiet=True)
            reference=getattr(response,'ref',None)
            if reference is None: raise RuntimeError('Accepted response lacks a reference; inspect submissions before retrying')
        record=dict(competition=COMPETITION,ref=reference,sha256=sha,file=str(path.resolve()),
                    submitted_at=datetime.now(timezone.utc).isoformat(),marker=marker)
        save_json(receipt,record)
    for attempt in range(20):
        rows=api.competition_submissions(COMPETITION) or []
        current=next((s for s in rows if s.ref==record['ref']),None)
        if current:
            record['status']=str(current.status)
            score=getattr(current,'public_score',None)
            record['public_score']=float(score) if score not in [None,''] else None
            record['error']=getattr(current,'error_description',None)
            save_json(receipt,record)
            if record['public_score'] is not None or 'ERROR' in record['status'].upper(): break
        time.sleep(15)
    model_result=root/'runs'/name/'result.json'
    result=json.loads(model_result.read_text(encoding='utf-8'))
    result.update(public_lb=record.get('public_score'),kaggle_submission_ref=record['ref'])
    save_json(model_result,result)
    metadata=path.with_name(name+'_metadata.json')
    details=json.loads(metadata.read_text(encoding='utf-8'))
    details.update(uploaded=True,kaggle_submission_ref=record['ref'],public_score=record.get('public_score'))
    save_json(metadata,details)
    ledger=Path('experiments/leaderboard.csv')
    old=list(csv.DictReader(ledger.open(encoding='utf-8',newline=''))) if ledger.exists() else []
    row=dict(model=name,train_rows=result['train_rows'],development_f1=result['metrics']['development']['f1'],
        calibration_f1=result['metrics']['calibration']['f1'],public_lb=record.get('public_score'),submission_ref=record['ref'])
    old=[r for r in old if str(r['submission_ref'])!=str(record['ref'])]+[row]
    with ledger.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerows(old)
    print(json.dumps(record),flush=True)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--name',required=True)
    parser.add_argument('--raw-data',required=True);parser.add_argument('--allow-upload',action='store_true')
    args=parser.parse_args();submit(args.output,args.name,args.raw_data,args.allow_upload)
