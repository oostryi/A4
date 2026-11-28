"""Exploratory metric search with fixed slices and exact max-stat correction."""
import csv,hashlib,json,itertools
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from experiments.evaluation import normalize,counts,from_counts
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('experiments');OUT=ROOT/'analysis';OUT.mkdir(exist_ok=True)
ledger=list(csv.DictReader((ROOT/'leaderboard.csv').open(encoding='utf-8-sig')))
assert len(ledger)>=6
models=[]
for row in ledger:
 paths=list((ROOT/'artifacts').rglob(row['model']+'_kaggle.json'));assert len(paths)==1
 receipt=json.loads(paths[0].read_text(encoding='utf-8'))
 assert receipt['status'].endswith('COMPLETE') and str(receipt['ref'])==row['submission_ref']
 assert float(receipt['public_score'])==float(row['public_lb'])
 assert hashlib.sha256(Path(receipt['file']).read_bytes()).hexdigest()==receipt['sha256']
 folder=paths[0].parents[1]/'runs'/row['model']
 result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
 seen=set(json.loads((folder/'seen_locations.json').read_text(encoding='utf-8')))
 models.append(dict(name=row['model'],folder=folder,result=result,public=float(row['public_lb']),seen=seen,values={}))
assert len({m['public'] for m in models})>1
intersection=set.intersection(*(m['seen'] for m in models));union=set.union(*(m['seen'] for m in models))
test=pd.read_csv('D:/A3/A3/data/test.csv',keep_default_na=False)
long_cut=float(test.text.str.len().median())
slice_counts={}
for part in ['development','calibration']:
 source=ROOT/'artifacts/screening/prepared'/(part+'.jsonl')
 docs=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
 groups={'all':list(range(len(docs))),
         'ua':[i for i,d in enumerate(docs) if d['language']=='ua'],
         'ru':[i for i,d in enumerate(docs) if d['language']=='ru'],
         'long_test_median':[i for i,d in enumerate(docs) if len(d['text'])>=long_cut],
         'multiline':[i for i,d in enumerate(docs) if '\n' in d['text']],
         'multiple_gold':[i for i,d in enumerate(docs) if len(set(normalize(d['text'][a:b]) for a,b in d['spans']))>=2]}
 slice_counts[part]={k:dict(texts=len(ids),gold_entities=sum(len(set(normalize(docs[i]['text'][a:b]) for a,b in docs[i]['spans'])) for i in ids)) for k,ids in groups.items()}
 for model in models:
  local_source=model['folder'].parents[1]/'prepared'/(part+'.jsonl')
  assert hashlib.sha256(local_source.read_bytes()).digest()==hashlib.sha256(source.read_bytes()).digest()
  original=model['result']['metrics'][part]
  for key in ['f1','precision','recall','exact_span_f1','macro_f1','exact_set_accuracy']:
   model['values'][part+'.'+key]=original[key]
  model['values'][part+'.empty_text_accuracy']=1-original['empty_text_fp_rate']
  for category in ['seen','unseen']:
   for key in ['precision','recall','f1']:
    model['values'][part+'.model_specific_'+category+'.'+key]=original['novelty'][category][key]
  errors={e['id']:e for e in json.loads((model['folder']/(part+'_errors.json')).read_text(encoding='utf-8'))}
  local=[];fixed={'shared_seen':[],'outside_training_union':[]}
  for doc in docs:
   gold=[doc['text'][a:b] for a,b in doc['spans']]
   # Outside the error list only normalized surface-set equality is known.
   # This supports official counts and string slices, not raw span/confidence metrics.
   predicted=errors[doc['id']]['predicted'] if doc['id'] in errors else gold
   local.append(counts(gold,predicted))
   for category in fixed:
    predicate=(lambda s:normalize(s) in intersection) if category=='shared_seen' else (lambda s:normalize(s) not in union)
    fixed[category].append(counts(list(filter(predicate,gold)),list(filter(predicate,predicted))))
  local=np.array(local);assert local.sum(0).tolist()==[original[k] for k in ['tp','fp','fn']]
  for label,ids in groups.items():
   if label=='all' or not ids:continue
   values=from_counts(*local[ids].sum(0))
   for key in ['precision','recall','f1']:model['values'][part+'.slice_'+label+'.'+key]=values[key]
  for label,rows in fixed.items():
   values=from_counts(*np.array(rows).sum(0))
   for key in ['precision','recall','f1']:model['values'][part+'.fixed_'+label+'.'+key]=values[key]
  for beta in [.5,2.]:
   p,r=original['precision'],original['recall']
   model['values'][part+'.fbeta_'+str(beta)]=(1+beta**2)*p*r/(beta**2*p+r) if p+r else 0.

names=sorted(set.intersection(*(set(m['values']) for m in models)))
names=[name for name in names if np.ptp([m['values'][name] for m in models])>0]
X=np.array([[m['values'][name] for m in models] for name in names]);Y=np.array([m['public'] for m in models])
def corr(x,y,rank=False):
 if np.ptp(x)==0 or np.ptp(y)==0:return None
 return float(np.corrcoef(rankdata(x) if rank else x,rankdata(y) if rank else y)[0,1])
ranked=np.stack([rankdata(x) for x in X]);ranked-=ranked.mean(1,keepdims=True);ranked/=np.linalg.norm(ranked,axis=1,keepdims=True)
yr=rankdata(Y);yr-=yr.mean();ynorm=np.linalg.norm(yr);yr/=ynorm
observed=ranked@yr
# All expected directions are higher-is-better; two-sided max-stat also accounts
# conservatively for having inspected opposite signs during this exploration.
hits=np.zeros(len(names),dtype=np.int64);total=0
if len(models)<=9:
 generator=itertools.permutations(yr.tolist())
 while True:
  batch=list(itertools.islice(generator,4096))
  if not batch:break
  scores=np.abs(ranked@np.asarray(batch).T);maximum=scores.max(0)
  hits+=(maximum[None,:]>=np.abs(observed[:,None])-1e-12).sum(1)
  total+=len(batch)
rows=[]
for index,name in enumerate(names):
 x=X[index];loo=[corr(np.delete(x,i),np.delete(Y,i),True) for i in range(len(Y))];loo=[v for v in loo if v is not None]
 row=dict(metric=name,pearson=corr(x,Y),spearman=corr(x,Y,True),
  loo_spearman_min=min(loo),loo_spearman_max=max(loo),
  first6_spearman=corr(x[:6],Y[:6],True),new3_spearman=corr(x[6:],Y[6:],True),
  max_stat_adjusted_two_sided_p=float(hits[index]/total) if total else None,
  **{m['name']:float(v) for m,v in zip(models,x)})
 rows.append(row)
rows.sort(key=lambda r:r['spearman'],reverse=True)
with (OUT/'metric_selection_9_models.csv').open('w',newline='',encoding='utf-8') as stream:
 writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
report=dict(n=len(models),candidate_metrics=len(names),model_order=[m['name'] for m in models],
 long_text_cutoff_from_unlabeled_test=long_cut,shared_seen_names=len(intersection),union_seen_names=len(union),
 slice_counts=slice_counts,exact_permutations=total,metrics=rows,
 limitations=['Exploratory search over related selected model runs, not independent random observations.',
 'Max-stat permutation assumes exchangeability; it does not remove experimental selection or dependence.',
 'Newest three submissions are a prospective check only for metrics proposed before those submissions.',
 'Fixed lexical slices now use identical sets across models; reconstructed non-error rows support normalized-set counts only.',
 'Calibration tuned the decoder and development selected checkpoints; audit remains unopened.',
 'No confidence/ECE/Brier metrics can be reconstructed reliably without complete probability outputs.'])
(OUT/'metric_selection_9_models.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
selected=[rows[0],next(r for r in rows if r['metric']=='calibration.model_specific_seen.precision'),next(r for r in rows if r['metric']=='development.f1')]
fig,axes=plt.subplots(1,3,figsize=(15,4.8))
labels=['linear','cosine','UA','UA93','mmBERT','paired','LiBERTa-v2','ModernLiBERTa','XLM-R-large']
for ax,row in zip(axes,selected):
 x=np.array([row[m['name']] for m in models]);ax.scatter(x,Y,s=45)
 for i,(a,b) in enumerate(zip(x,Y)):ax.annotate(str(i+1),(a,b),xytext=(4,4),textcoords='offset points',fontsize=9)
 ax.set_title(row['metric'].replace('calibration.','cal.').replace('development.','dev.')+'\n'+f"Pearson {row['pearson']:.3f}; Spearman {row['spearman']:.3f}",fontsize=10)
 ax.set_xlabel('Local metric');ax.set_ylabel('Kaggle Public F1');ax.grid(alpha=.25)
fig.suptitle(f'Exploratory comparison: {len(models)} models, {len(names)} candidate metrics')
fig.text(.5,.015,' | '.join(f'{i+1}: {label}' for i,label in enumerate(labels)),ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(OUT/'metric_selection_9_models.png',dpi=170)
print(json.dumps({k:report[k] for k in ['n','candidate_metrics','long_text_cutoff_from_unlabeled_test','shared_seen_names','exact_permutations']},indent=2))
for row in rows[:14]:print(row['metric'],*[round(row[k],4) if row[k] is not None else None for k in ['pearson','spearman','loo_spearman_min','loo_spearman_max','first6_spearman','new3_spearman','max_stat_adjusted_two_sided_p']])
