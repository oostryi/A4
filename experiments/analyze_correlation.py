import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from itertools import permutations

root = Path(r'D:\A_4\A4\experiments')
out = root / 'analysis'
out.mkdir(exist_ok=True)
rows = list(csv.DictReader((root / 'leaderboard.csv').open(encoding='utf-8-sig')))
verified = []
seen = set()
for row in rows:
    matches = list((root / 'artifacts').rglob(row['model'] + '_kaggle.json'))
    assert len(matches) == 1, (row['model'], matches)
    receipt = json.loads(matches[0].read_text())
    assert receipt['status'].endswith('COMPLETE')
    assert str(receipt['ref']) == row['submission_ref']
    assert float(receipt['public_score']) == float(row['public_lb'])
    assert hashlib.sha256(Path(receipt['file']).read_bytes()).hexdigest() == receipt['sha256']
    trained = json.loads((matches[0].parents[1] / 'runs' / row['model'] / 'result.json').read_text())
    for part in ('development', 'calibration'):
        assert float(row[part + '_f1']) == trained['metrics'][part]['f1']
    if receipt['sha256'] in seen:
        continue
    seen.add(receipt['sha256'])
    verified.append({**row, 'submission_sha256': receipt['sha256']})
assert len(verified) >= 2
result = {'n_unique_submissions': len(verified), 'pairs': verified, 'statistics': {},
          'limitations': ['Very small, related and selected experiment sample; population correlation remains uncertain.',
                         'Both local sets were used for selection or decoder tuning.',
                         'Scheduler and selected decoder differ between these submissions.',
                         'Public labels are unavailable; no leaderboard uncertainty estimate is possible.',
                         'No new Kaggle submissions were made; audit remains closed.']}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, metric in zip(axes, ['development_f1', 'calibration_f1']):
    x = np.array([float(r[metric]) for r in verified])
    y = np.array([float(r['public_lb']) for r in verified])
    pearson = float(np.corrcoef(x, y)[0, 1])
    spearman = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    # Enumerate both-sided rank permutations, avoiding asymptotic small-n p-values.
    exact_p = None
    if 3 <= len(verified) <= 8:
        permuted = [float(np.corrcoef(rankdata(x), p)[0, 1]) for p in permutations(rankdata(y))]
        exact_p = sum(abs(v) >= abs(spearman) - 1e-12 for v in permuted) / len(permuted)
    result['statistics'][metric] = {'pearson_r': pearson, 'spearman_rho': spearman,
        'spearman_exact_two_sided_permutation_p': exact_p,
        'p_value_note': 'Exploratory exchangeability reference only; selected related models are not independent random observations.',
        'confidence_interval': None, 'reliable_inference': False}
    ax.scatter(x, y, s=70)
    for i, r in enumerate(verified):
        ax.annotate({'xlmr_adamw_linear':'linear','xlmr_adamw_cosine':'cosine','mmbert_base_24k':'mmBERT','xlmr_paired_baseline':'paired','xlmr_ua_only':'UA only','xlmr_ua93_ru07':'UA93/RU7'}.get(r['model'], r['model']), (x[i], y[i]),
                    xytext=(0, -18 if i == 0 else 10), textcoords='offset points', ha='center')
    ax.margins(x=.3, y=.4)
    ax.set_xlabel(metric.replace('_', ' ').capitalize())
    ax.set_ylabel('Kaggle Public F1')
    ax.set_title(f'Pearson r = {pearson:.3f}; Spearman rho = {spearman:.3f}')
    ax.grid(alpha=.25)
fig.suptitle(f'Local vs Public F1: {len(verified)} submissions; exploratory comparison')
fig.text(.5, .015, 'Zoomed axes. Selection/tuning sets; these are descriptive coefficients, not evidence of a stable relationship.', ha='center', fontsize=9)
fig.tight_layout(rect=(0, .05, 1, .94))
fig.savefig(out / 'leaderboard_correlation.png', dpi=170)
with (out / 'leaderboard_correlation.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(verified[0]))
    writer.writeheader()
    writer.writerows(verified)
(out / 'leaderboard_correlation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result['statistics'], indent=2))
print('Verified submissions:', len(verified))

