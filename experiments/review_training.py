"""Read-only model diagnostics from existing logs/errors; never evaluates audit."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.data import canonical,save_json
from experiments.evaluation import counts,from_counts

NAMES=['xlmr_adamw_linear','ukr_adamw_linear','mdeberta_adamw_linear','xlmr_adamw_cosine']
LABELS=['XLM-R linear','Ukr-RoBERTa','mDeBERTa','XLM-R cosine']


def main():
    root=Path('experiments/artifacts/screening');out=Path('experiments/analysis');out.mkdir(exist_ok=True)
    docs=[json.loads(line) for line in (root/'prepared/development.jsonl').read_text(encoding='utf-8').splitlines()]
    results={};per_doc={};groups={}
    for i,d in enumerate(docs): groups.setdefault(canonical(d['text']),[]).append(i)
    for name in NAMES:
        folder=root/'runs'/name
        result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
        history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
        errors={e['id']:e for e in json.loads((folder/'development_errors.json').read_text(encoding='utf-8'))}
        rows=[];language={}
        for doc in docs:
            gold=[doc['text'][a:b] for a,b in doc['spans']]
            # A non-error row has exactly equal normalized surface sets. Using
            # gold there reconstructs official counts only, not raw predictions.
            pred=errors[doc['id']]['predicted'] if doc['id'] in errors else gold
            local=np.asarray(counts(gold,pred),dtype=int);rows.append(local)
            language.setdefault(doc['language'],np.zeros(3,dtype=int));language[doc['language']]+=local
        per_doc[name]=np.asarray(rows)
        total=per_doc[name].sum(0);official=result['metrics']['development']
        assert list(total)==[official['tp'],official['fp'],official['fn']]
        gradients=json.loads((folder/'gradient_flow.json').read_text(encoding='utf-8'))
        norms=[v for r in gradients for v in r['layers'].values()]
        median=[float(np.median([r['loss'] for r in history if 'loss' in r and e-1<r['epoch']<=e])) for e in [1,2,3]]
        results[name]=dict(label=LABELS[NAMES.index(name)],epochs=[r for r in history if 'eval_f1' in r],
            median_logged_train_loss=median,metrics=result['metrics'],decoder=result['decoder'],
            public_lb=result.get('public_lb'),minutes=result['seconds']/60,
            language={k:{key:float(value) if key not in ['tp','fp','fn'] else int(value)
                         for key,value in from_counts(*v).items()} for k,v in language.items()},
            gradient_snapshots=len(gradients),all_sampled_gradients_finite=bool(np.isfinite(norms).all()),
            sampled_zero_gradient_groups=int(sum(v==0 for v in norms)),
            maximum_logged_preclip_gradient_norm=max(r.get('grad_norm',0) for r in history),
            alignment=json.loads((folder/'alignment.json').read_text()),
            boundary_diagnostics=json.loads((folder/'development_error_summary.json').read_text()))
    rng=np.random.default_rng(42);intervals={}
    group_rows={name:np.asarray([array[indices].sum(0) for indices in groups.values()]) for name,array in per_doc.items()}
    def f1(array):
        tp,fp,fn=array.T;den=2*tp+fp+fn
        return np.divide(2*tp,den,out=np.ones_like(tp,dtype=float),where=den>0)
    for candidate in NAMES[1:]:
        differences=[]
        for _ in range(20):
            indices=rng.integers(0,len(groups),(100,len(groups)))
            a=group_rows[NAMES[0]][indices].sum(1);b=group_rows[candidate][indices].sum(1)
            differences.extend((f1(b)-f1(a)).tolist())
        intervals[candidate]=dict(candidate_minus_linear=results[candidate]['metrics']['development']['f1']-results[NAMES[0]]['metrics']['development']['f1'],
            conditional_group_bootstrap_95ci=list(map(float,np.quantile(differences,[.025,.975]))))
    save_json(out/'training_review.json',dict(models=results,paired_intervals=intervals,
        methodology='Existing development counts reconstructed from full error files; no inference, retraining or audit evaluation.',
        caveats=['Loss uses different tokenizers; absolute losses are not model rankings.',
                 'Train monitor: 256 training sentences; development: 1536 synthetic posts. Gap is not pure overfitting.',
                 'Bootstrap conditions on these trained models and selected decoders; not seed/domain/LB uncertainty.',
                 'Layer snapshots are post-clipping; logged grad_norm is pre-clipping.',
                 'Public comparison changes both scheduler and selected decoder. Two points do not establish correlation.']))
    summary=[]
    for name,r in results.items():
        m=r['metrics']['development']
        summary.append(dict(model=name,development_f1=m['f1'],calibration_f1=r['metrics']['calibration']['f1'],public_lb=r['public_lb'],
            ua_f1=r['language']['ua']['f1'],ru_f1=r['language']['ru']['f1'],unseen_recall=m['novelty']['unseen']['recall'],
            seen_recall=m['novelty']['seen']['recall'],precision=m['precision'],recall=m['recall'],minutes=r['minutes']))
    pd.DataFrame(summary).to_csv(out/'training_review.csv',index=False)
    colors=['#2878b5','#d45d00','#26916a'];fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    for name,color in zip(NAMES[:3],colors):
        r=results[name];e=r['epochs'];label=r['label'];x=[z['epoch'] for z in e]
        axes[0,0].plot(x,[z['eval_f1'] for z in e],'-o',label=label,color=color)
        axes[0,1].plot(x,[z['eval_loss'] for z in e],'-o',label=label,color=color)
        axes[0,2].plot([1,2,3],r['median_logged_train_loss'],'-o',label=label,color=color)
    for ax,title in zip(axes[0],['Development F1 (fixed BIO / 0.5)','Validation token loss','Median logged training loss']):
        ax.set_title(title);ax.set_xticks([1,2,3]);ax.set_xlabel('Epoch');ax.legend(fontsize=9);ax.grid(alpha=.2)
    x=np.arange(3);labels=[results[n]['label'] for n in NAMES[:3]]
    for j,(key,label) in enumerate([('precision','Precision'),('recall','Recall')]):
        axes[1,0].bar(x+(j-.5)*.32,[results[n]['metrics']['development'][key] for n in NAMES[:3]],.32,label=label)
    axes[1,0].set_title('Development after decoder selection');axes[1,0].set_xticks(x,labels);axes[1,0].legend();axes[1,0].set_ylim(0,1)
    for j,(key,label) in enumerate([('seen','Seen names'),('unseen','Unseen names')]):
        axes[1,1].bar(x+(j-.5)*.32,[results[n]['metrics']['development']['novelty'][key]['recall'] for n in NAMES[:3]],.32,label=label)
    axes[1,1].set_title('Gold surface recall');axes[1,1].set_xticks(x,labels);axes[1,1].legend();axes[1,1].set_ylim(0,1)
    x=np.arange(2)
    for j,(key,label) in enumerate([('local','Calibration'),('public','Public LB')]):
        values=[results[n]['metrics']['calibration']['f1'] if key=='local' else results[n]['public_lb'] for n in [NAMES[0],NAMES[3]]]
        axes[1,2].bar(x+(j-.5)*.32,values,.32,label=label)
    axes[1,2].set_title('Local ranking reverses on Public LB');axes[1,2].set_xticks(x,['XLM-R linear','XLM-R cosine']);axes[1,2].legend();axes[1,2].set_ylim(0,1)
    fig.suptitle('A4 training review: 24k source sentences, 3 epochs, seed 42',fontsize=15)
    fig.savefig(out/'training_review.png',dpi=170);plt.close(fig)
    print(json.dumps(intervals,indent=2))


if __name__=='__main__': main()
