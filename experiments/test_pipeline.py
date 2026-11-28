import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.data import read_validation, partition_validation,encode_document
from experiments.evaluation import counts, from_counts, decode, merge_probabilities


class PipelineTests(unittest.TestCase):
    def test_overflow_coverage_and_single_supervision(self):
        class CharacterTokenizer:
            def __call__(self,text,**kwargs):
                width=kwargs['max_length']-2;step=width-kwargs['stride']
                ids=[];offsets=[];masks=[]
                for start in range(0,len(text),step):
                    end=min(start+width,len(text))
                    ids.append([101]+list(range(start+1,end+1))+[102])
                    offsets.append([(0,0)]+[(i,i+1) for i in range(start,end)]+[(0,0)])
                    masks.append([1]*len(ids[-1]))
                    if end==len(text): break
                return dict(input_ids=ids,attention_mask=masks,offset_mapping=offsets)
        doc=dict(id='long',text='abcdefghijklmno',spans=[(3,12)])
        rows,meta,stats=encode_document(doc,CharacterTokenizer(),max_length=8,stride=2)
        supervised={}
        for row,m in zip(rows,meta):
            for label,pair in zip(row['labels'],m['offsets']):
                if label!=-100:
                    self.assertNotIn(tuple(pair),supervised);supervised[tuple(pair)]=label
        self.assertEqual(len(supervised),len(doc['text']))
        self.assertEqual(supervised[(3,4)],1)
        self.assertEqual(supervised[(11,12)],2)
        self.assertEqual(supervised[(12,13)],0)
        self.assertEqual(stats['incompatible'],0)

    def test_crlf_offsets(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'val.csv'
            pd.DataFrame([dict(text_id=1,text='A\r\nКиїв',spans='[(2, 6)]',locations="['Київ']",language='ua')]).to_csv(path,index=False)
            doc=read_validation(path)[0]
            self.assertEqual(doc['text'][2:6],'Київ')

    def test_corrupt_offsets_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'val.csv'
            pd.DataFrame([dict(text_id=1,text='Київ',spans='[(1, 4)]',locations="['Київ']",language='ua')]).to_csv(path,index=False)
            with self.assertRaises(ValueError): read_validation(path)

    def test_published_metric_edges(self):
        self.assertEqual(counts(['вул. Миру 12'],['вул. Миру 99']),(1,0,0))
        self.assertEqual(counts(['Paris'],['Cairo']),(1,0,0))
        self.assertEqual(counts(['Київ'],['Київ!']),(0,1,1))
        self.assertEqual(from_counts(0,0,0)['f1'],1.)

    def test_window_averaging(self):
        values=[np.array([[0,2,0]]),np.array([[0,4,0]])]
        meta=[dict(doc_id='x',offsets=[(0,4)])]*2
        result=merge_probabilities(values,meta)['x']
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0][2].sum(),1.)

    def test_line_safe_and_threshold(self):
        rows=[(0,4,np.array([.05,.9,.05])),(6,11,np.array([.05,.05,.9]))]
        self.assertEqual(decode('Київ\n\nЛьвів',rows,.8,'bio')[0],[(0,11)])
        self.assertEqual(decode('Київ\n\nЛьвів',rows,.8,'line_safe')[0],[(0,4),(6,11)])
        self.assertEqual(decode('Київ\n\nЛьвів',rows,.99,'line_safe')[0],[])

    def test_duplicate_groups_stay_together(self):
        docs=[dict(id=str(i),text='same' if i<2 else str(i),language='ua',spans=[]) for i in range(30)]
        with tempfile.TemporaryDirectory() as folder:
            parts=partition_validation(docs,Path(folder)/'split.json')
        owners=[name for name,rows in parts.items() if any(d['id']=='0' for d in rows)]
        self.assertEqual(len(owners),1)
        self.assertTrue(any(d['id']=='1' for d in parts[owners[0]]))


if __name__=='__main__': unittest.main()
