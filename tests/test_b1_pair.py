"""CPU checks of scripts/b1_pair.py: the bank it builds, the strength search and the summary."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from common.spdb import Reading, load_local
from scripts import b1_pair

ATTRS = [15, 20, 39, 31, 5]
SPLIT = {'split': 'train'}


def old_bank(**settings):
    h = dict(direction_method='lda', extreme_pct=20., extreme_min_conf=0., min_samples=50, output='old.pth',
             age_k=1, substyle_k=1, strata_margin=0., shrinkage=None, group_center='mean', group_trim_frac=.1,
             decorrelate_cross_attr=False, decorrelate_age_color=False, residual_age=False)
    h.update(settings)
    return dict(build_history=[h], attribute_index=ATTRS, stratification={a: ['x'] * 4 for a in ATTRS})


def synthetic(n=3000, informative=2):
    """Latents with one direction per attribute plus a nuisance that also ranks the scores.
    Glasses are rare in young women. Only the first layers carry signal, to keep the test quick."""
    g = torch.Generator().manual_seed(0)
    d = {a: torch.zeros(18, 512) for a in ATTRS + ['nuisance']}
    for v in d.values():
        v[:informative] = F.normalize(torch.randn(informative, 512, generator=g), dim=-1)
    male, young = (torch.rand(n, generator=g) < p for p in (.5, .7))
    label = {20: male, 39: young, 31: torch.rand(n, generator=g) < .5, 5: torch.rand(n, generator=g) < .5,
             15: torch.rand(n, generator=g) < torch.where(young & ~male, .06, .4)}
    nuisance = torch.randn(n, generator=g)
    x = .3 * torch.randn(n, 18, 512, generator=g) + .8 * nuisance[:, None, None] * d['nuisance']
    z = torch.full((n, 40), .5)
    for a, y in label.items():
        x += 1.5 * (y.float() - y.float().mean())[:, None, None] * d[a]
        z[:, a] = torch.sigmoid(torch.where(y, 4., -4.) + nuisance)
    return x, z, d


class TestBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.z, cls.d = synthetic()

    def make(self, min_conf, **settings):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(b1_pair, 'training_inputs', lambda p: (self.x, None, self.z, None, {}, SPLIT)), \
                patch.object(b1_pair, 'manifest', lambda *s: SPLIT):
            path = Path(tmp) / 'direction_bank_b1.pth'
            report = b1_pair.build(path, old_bank(**settings), ((), ()), min_conf)
            self.assertTrue((Path(tmp) / 'direction_bank_b1_meta.json').is_file())
            return b1_pair.axes(load_local(path)), report

    def test_confidence_floor_removes_the_nuisance(self):
        cos = lambda a, b: float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
        rank, _ = self.make(0.)
        real, report = self.make(.5)
        row = next(r for r in report if r['attr'] == 'Eyeglasses' and r['stratum'] == 'lo_hi')
        self.assertLess(row['rank_high_real'], .5)       # rank alone: mostly faces without glasses
        self.assertFalse(row['fallback'])
        # by rank the direction follows the nuisance more than glasses; with the floor, glasses
        self.assertGreater(cos(rank[0, 2], self.d['nuisance']), cos(rank[0, 2], self.d[15]))
        self.assertGreater(cos(real[0, 2], self.d[15]), cos(real[0, 2], self.d['nuisance']))
        self.assertGreater(cos(real[0, 2], self.d[15]), cos(rank[0, 2], self.d[15]))
        self.assertTrue(torch.allclose(real.flatten(2).norm(dim=2), torch.ones(5, 4)))

    def test_too_few_examples_fall_back_and_settings_are_checked(self):
        _, report = self.make(.5, min_samples=120)
        self.assertTrue(next(r for r in report if r['attr'] == 'Eyeglasses' and r['stratum'] == 'lo_hi')['fallback'])
        for bad in (dict(decorrelate_cross_attr=True), dict(substyle_k=3), dict(extreme_pct=10.)):
            with self.assertRaises(ValueError):
                b1_pair.check_old(old_bank(**bad))


class TestCompare(unittest.TestCase):
    def test_first_crossing(self):
        def progress(r):
            return torch.stack([torch.stack([r[0] * 2, r[0]]), torch.stack([(2 * r[1]).sin() * 2, r[1]]),
                                torch.stack([r[2] * .1, r[2] * .1])])
        r, found = b1_pair.first_crossing(progress, torch.tensor([[1., 1.], [1.5, .6], [1., 1.]]), torch.full((3,), 3.))
        self.assertEqual(found.tolist(), [True, True, False])
        self.assertTrue(torch.allclose(r[:2], torch.tensor([1., .6]), atol=1e-3))

    def test_better_bank_wins(self):
        """Fake editor: the image IS the latent. Attribute k reads layer k; identity reads layer 10.
        B0 and the old bank also move layer 10, the new bank does not: it must win."""
        class Fake:
            device, attrs, cap, scale, batch = 'cpu', ATTRS, None, 1., 4
            E = Namespace(cap_delta_norm=lambda d, c: d)

            def __init__(self):
                self.ds = [(torch.zeros(3, 4, 4), -torch.ones(18, 512) / 512 ** .5, 0) for _ in range(4)]
                def teacher(gain):
                    def f(img):
                        out = torch.zeros(len(img), 40)
                        for k, g in enumerate(ATTRS):
                            out[:, g] = gain * img[:, k].sum(1)
                        return (out,)
                    return f
                self.teachers = [teacher(.1), teacher(.1)]

            def condition(self, img, w):
                return None, torch.full((len(w), 5), .2)

            def flow(self, w, h, a, k, sign):
                d = torch.zeros_like(w)
                d[:, k], d[:, 10, :256] = 2 / 512 ** .5, .1
                return d * sign[:, None, None]

            def render(self, w):
                return w

            def read(self, img):
                return Reading(torch.stack([t(img)[0][:, ATTRS] for t in self.teachers], 1), img[:, 10])

        clean, dirty = torch.zeros(5, 4, 18, 512), torch.zeros(5, 4, 18, 512)
        for k in range(5):
            clean[k, :, k] = 1.
            dirty[k, :, k], dirty[k, :, 10, :256] = 1., 3.
        norm = lambda d: F.normalize(d.flatten(2), dim=2).reshape_as(d)
        rows = b1_pair.compare(Fake(), lambda im: im[:, 10], dict(old=norm(dirty), new=norm(clean)),
                               [0, 1, 2, 3], 1, 1, .5)
        s = b1_pair.summary(rows, 'Male', 1., .005)
        self.assertEqual((s['valid'], s['new_matched'], s['old_matched'], s['common']), (4, 4, 4, 4))
        self.assertEqual((s['new_win_vs_b0'], s['old_win_vs_b0']), (1., 0.))
        self.assertGreater(s['new_vs_old_arc_lo'], 0)
        self.assertEqual({r['slot'] for r in rows}, {3})

    def test_summary_counts_unmatched_as_no_win(self):
        base = dict(attr='Male', scale=1., b0_ok=True, b0_arc=.8, b0_drift=.1, old_match=False, old_arc=0.,
                    old_id=0., old_drift=0., new_arc=.9, new_id=.9, new_drift=.05)
        s = b1_pair.summary([dict(base, new_match=True), dict(base, new_match=False)], 'ALL', 1., .005)
        self.assertEqual((s['new_win_vs_b0'], s['common'], s['new_vs_old_arc']), (.5, 0, None))


if __name__ == '__main__':
    unittest.main()
