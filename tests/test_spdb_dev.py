import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from scripts import spdb_dev as dev


class TestDev(unittest.TestCase):
    def test_consensus_strict_boundaries(self):
        p = torch.tensor([.30, .70, .35, .65, .70, .10, .30])
        q = torch.tensor([.25, .80, .10, .90, .20, .45, .35])
        keep, d = dev._requests((p[:, None], q[:, None]), 0)
        self.assertEqual(keep.nonzero().flatten().tolist(), [0, 1])
        self.assertEqual(d[:2].tolist(), [1., -1.])

    def test_metric_direction_preserve_and_drift(self):
        p = torch.tensor([[.2, .9, .5], [.9, .7, .1]])
        x = torch.tensor([[.9, .6, .1], [.5, .3, .1]])
        y = torch.tensor([[.5, .6, .1], [.1, .3, .1]])
        eye = torch.eye(2)
        result = dev._metrics((p, p, eye), (x, y, eye.flip(0)), 0, torch.tensor([1., -1.]), [0, 1, 2])
        torch.testing.assert_close(result, torch.tensor([[1., 0., 0., 1., .35, .7],
                                                        [0., 1., 0., .5, .20, .4]]))

    def test_paired_and_fallback(self):
        # Three clear eyeglasses requests and one clear Male request.
        p = torch.full((4, 40), .5)
        p[:, 15] = torch.tensor([.1, .9, .1, .1])
        p[0, 20] = .9
        dataset = TensorDataset(torch.zeros(4), p, torch.zeros(4))

        class Pilot:
            device, batch, attrs, scale, ds = 'cpu', 2, [15, 20], 1., dataset
            calls = 0

            def condition(self, photo, w):
                return None, w

            def render(self, w):
                return w

            def flow(self, w, h, a, k, sign):
                self.calls += 1
                flow = torch.zeros_like(w)
                flow[:, self.attrs[k]] = sign * .8
                return flow

            def correct(self, flow, a, k, sign, selector):
                choice = torch.full_like(sign, -1, dtype=torch.long)
                corrected = flow.clone()
                if k == 0:
                    choice[0] = 1
                    corrected[0].zero_()
                return corrected, choice, torch.ones_like(sign)

        def read(w):
            return w, w, torch.ones(len(w), 1)

        ctx = Pilot()
        with tempfile.TemporaryDirectory() as d, patch.object(dev, '_judges', return_value=read):
            dev.run_dev(ctx, None, Path(d), 3)
            with (Path(d)/'dev_cases.csv').open() as f:
                cases = list(csv.DictReader(f))
            with (Path(d)/'dev_summary.csv').open() as f:
                glasses, male, all_ = csv.DictReader(f)
        self.assertEqual(ctx.calls, 3)
        self.assertEqual([r['face'] for r in cases], ['0', '1', '0', '2'])
        self.assertEqual(cases[1]['direction'], 'remove')
        self.assertEqual(glasses['lost'], '2')
        self.assertEqual(male['routed_harm_rate'], '')
        self.assertEqual(all_['attribute'], 'ALL')
        self.assertEqual(float(all_['coverage']), .5)
        self.assertEqual(float(all_['harm_rate']), .5)
        self.assertEqual(float(all_['routed_harm_rate']), 1.)
        self.assertAlmostEqual(float(all_['delta_r50_success']), -1/3)
        self.assertEqual(dev._summary([], 'Bangs', 1.)['harm_rate'], None)
        with self.assertRaises(ValueError):
            dev.run_dev(ctx, None, None, 5)
