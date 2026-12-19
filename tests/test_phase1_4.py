import unittest
import torch

from scripts.phase1_4 import ATTRS, geometry, summarize


class PhaseTests(unittest.TestCase):
    def test_k12(self):
        x = torch.randn(5, 12, 18, 512)
        old = dict(direction_units=x, layer_norms=torch.ones(5, 12, 18),
                   attribute_index=list(ATTRS), num_k=12, age_k=12)
        split = dict(split='train')
        new = dict(old, direction_units=2*x.flip(1), fit_split=split)
        for result in geometry(old, new, split).values():
            self.assertAlmostEqual(result['mean_cosine'], 1., places=5)
            self.assertAlmostEqual(result['representative_norm_ratio'], 2., places=5)
        for bad in (dict(new, age_k=1), dict(new, fit_split={}), dict(new, direction_units=x*0)):
            with self.assertRaises(ValueError):
                geometry(old, bad, split)

    def test_paired(self):
        old = {(15, .5, i, 'add'): dict(success=0, r18='', identity=.8, drift=.1) for i in range(3)}
        new = {k: dict(v, success=1) for k, v in old.items()}
        rows = list(summarize(old, new))
        self.assertEqual(rows[0]['low95'], 1)
        self.assertEqual(rows[1]['n'], 0)
        self.assertEqual(rows[2]['delta'], 0)
        new.pop(next(iter(new)))
        with self.assertRaises(ValueError):
            list(summarize(old, new))
