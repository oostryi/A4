from collections import Counter
import unittest
import pandas as pd
from experiments.data_variants import planned_ids,pair_documents


class VariantTests(unittest.TestCase):
    def test_nested_mixture_uses_only_allowed_rows(self):
        manifest=pd.DataFrame(dict(source=['ua']*10+['ru']*10,row_id=list(range(10))*2))
        ids,counts=planned_ids(manifest,['ua:3','ua:4','ru:2','ru:7'],10,.2)
        self.assertEqual(counts,{'ua':8,'ru':2})
        self.assertEqual(len(ids),len(set(ids)))
        self.assertTrue({'ua:3','ua:4','ru:2','ru:7'}<=set(ids))
        self.assertTrue(all(int(key.split(':')[1])<10 for key in ids))

    def test_ua_only_has_no_russian_rows(self):
        frame=pd.DataFrame(dict(source=['ua']*10+['ru']*10,row_id=list(range(10))*2))
        ids,_=planned_ids(frame,['ua:3','ru:2'],6,0.)
        self.assertTrue(all(key.startswith('ua:') for key in ids))

    def test_pairing_preserves_every_source_and_gold(self):
        docs=[dict(id=f'ua:{i}',text='Я у Києві.',spans=[[4,9]],language='ua') for i in range(4)]
        paired=pair_documents(docs)
        self.assertEqual(len(paired),2)
        self.assertEqual({s for d in paired for s in d['source_ids']},{d['id'] for d in docs})
        before=Counter(d['text'][a:b] for d in docs for a,b in d['spans'])
        after=Counter(d['text'][a:b] for d in paired for a,b in d['spans'])
        self.assertEqual(before,after)
        self.assertTrue(all('\n\n' in d['text'] for d in paired))


if __name__=='__main__': unittest.main()
