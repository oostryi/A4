"""Post-hoc diagnostics; never selects model or thresholds on audit."""
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.data import save_json
from experiments.evaluation import counts,from_counts


def conservative(text):
    return ' '.join(unicodedata.normalize('NFC',text).casefold().split())


def error_report(folder,partition):
    folder=Path(folder)
    rows=json.loads((folder/(partition+'_errors.json')).read_text(encoding='utf-8'))
    summary=dict(error_texts=len(rows),boundary_overlap_fp=0,boundary_overlap_fn=0,
                 nonoverlap_fp=0,nonoverlap_fn=0)
    for row in rows:
        gold=set(map(tuple,row['gold_spans']));pred=set(map(tuple,row['predicted_spans']))
        for name,extra,other in [('fp',pred-gold,gold),('fn',gold-pred,pred)]:
            for a,b in extra:
                overlap=any(a<d and b>c for c,d in other)
                key=('boundary_overlap_' if overlap else 'nonoverlap_')+name
                summary[key]+=1
        row['review_status']='unreviewed; automatic diagnostics, not adjudicated gold'
    rng=np.random.default_rng(42)
    indices=rng.choice(len(rows),min(200,len(rows)),replace=False) if rows else []
    pd.DataFrame([rows[i] for i in indices]).to_csv(folder/(partition+'_review_200.csv'),index=False)
    save_json(folder/(partition+'_error_summary.json'),dict(**summary,
        note='Boundary counts use raw occurrences; competition FP/FN use normalized per-text sets. Do not mix denominators.'))
    return summary
