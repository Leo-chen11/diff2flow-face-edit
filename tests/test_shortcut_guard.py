"""CPU checks of scripts/shortcut_guard.py: what is protected, the projection and the report."""
import unittest

import numpy as np
import torch

from common.attr_tables import PRESERVE40_ALLOW
from scripts import shortcut_guard as sg

ALL40 = set(range(40))


class TestGuard(unittest.TestCase):
    def test_protected_sets(self):
        for g in sg.EDITED:
            self.assertEqual(sg.protected('base', g, ALL40), [])
            core, full = sg.protected('core', g, ALL40), sg.protected('all', g, ALL40)
            self.assertEqual(set(core), (set(sg.EDITED) | set(sg.COSMETIC)) - {g})
            self.assertNotIn(g, full)
            self.assertTrue({sg.MAKEUP, sg.LIPSTICK, sg.EARRINGS} <= set(full))     # Male included
        self.assertNotIn(sg.NO_BEARD, sg.protected('all', 20, ALL40))               # a beard may go
        self.assertIn(sg.LIPSTICK, PRESERVE40_ALLOW[20])                            # shared table untouched
        self.assertNotIn(36, sg.protected('core', 20, ALL40 - {36}))                # unreliable: skipped

    def test_projection(self):
        g = torch.Generator().manual_seed(0)
        normals = torch.randn(40, 18 * 512, generator=g)
        normals[36] += 2 * normals[18] + normals[20]         # correlated, also with the edited one
        delta = torch.randn(3, 18, 512, generator=g)
        for v in ('core', 'all'):
            protect = sg.protected(v, 20, ALL40)
            new = sg.guard(delta, sg.guard_basis(normals, 20, protect)).flatten(1)
            old = delta.flatten(1)
            torch.testing.assert_close(new @ normals[20], old @ normals[20], atol=2e-2, rtol=0)
            e = normals[20] / normals[20].norm()
            free = normals[protect] - (normals[protect] @ e)[:, None] * e
            self.assertLess((new @ free.t()).abs().max().item(), 2e-2)
            self.assertLess(new.norm(), old.norm())
        self.assertIs(sg.guard(delta, sg.guard_basis(normals, 20, [])), delta)

    def test_one_sided(self):
        g = torch.Generator().manual_seed(1)
        normals = torch.randn(40, 18 * 512, generator=g)
        normals = normals / normals.norm(dim=1, keepdim=True)
        t = normals[20].clone()
        normals[36] = -.6 * t + .8 * normals[36]                     # lipstick tied to "less male"
        normals[18] = .7 * normals[36] + .7 * normals[18]            # and makeup tied to lipstick
        n, u = sg.one_sided(normals, 20, ALL40)
        self.assertEqual(len(n), 4)
        delta = torch.randn(64, 18, 512, generator=g) * .02 - 1.5 * t.view(18, 512)
        delta[:32] -= 3 * normals[list(sg.COSMETIC)].sum(0).view(18, 512)     # half: all already fall
        full = sg.no_increase(delta, n, u)
        x, y = delta.flatten(1).double(), full.flatten(1).double()
        self.assertLess((y @ n.t()).max().item(), 1e-5)
        torch.testing.assert_close(y @ t.double(), x @ t.double(), atol=1e-5, rtol=0)
        fine = (x @ n.t() <= 0).all(1)
        self.assertTrue(0 < fine.sum() < 64)
        self.assertTrue(torch.equal(full[fine], delta[fine]))
        # nearest feasible point: no feasible neighbour is closer
        size = (y - x).norm(dim=1)
        for _ in range(200):
            z = y - (torch.rand(64, len(u), generator=g, dtype=torch.double) * .3) @ u \
                + (torch.rand(64, len(u), generator=g, dtype=torch.double) * .3) @ u
            ok = (z @ n.t() <= 1e-9).all(1)
            self.assertTrue(((z - x).norm(dim=1)[ok] >= size[ok] - 1e-6).all())
        half = sg.no_increase(delta, n, u, .5)
        torch.testing.assert_close(half, (delta + full) / 2)
        same = normals.clone()
        same[36] = -t                                                # inseparable: dropped, not exploded
        self.assertEqual(len(sg.one_sided(same, 20, ALL40)[0]), 3)

    def test_strength_and_report(self):
        rows = [dict(strength=s, target_success=a) for s, a in ((.2, .3), (.6, .7), (1., .9))]
        self.assertAlmostEqual(sg.strength_at(rows, .8), .8)
        self.assertIsNone(sg.strength_at(rows, .95))
        self.assertIsNone(sg.strength_at(rows, .2))
        name = {20: 'Male', 39: 'Young'}.get
        curves, side, beard = {}, {}, {}
        for v, lip in (('base', .5), ('core', .1), ('all', .05)):
            curves[v] = sg.add_all([dict(attribute=n, strength=s, target_success=a, celeb_success=a, id_arc=1 - s / 5, correction=0.,
                                         n=10, n_celeb=10) for n in ('Male', 'Young')
                                    for s, a in ((.2, .3), (.6, .7), (1., .9))], 2)
            for g in (20, 39):
                for d in ('add', 'remove'):
                    for s in (.2, .6, 1.):
                        m = np.zeros((4, 40))
                        m[:, sg.LIPSTICK] = lip * s
                        side[v, g, d, s] = m
                        beard[v, g, d, s] = s if (g, d) == (20, 'remove') else float('nan')
        self.assertEqual(sum(r['attribute'] == 'All' for r in curves['base']), 3)
        text = sg.report(curves, side, beard, [20, 39], name, ALL40)
        male = [x for x in text.split('## Young')[0].split('\n') if x.startswith('| 80%')]
        self.assertEqual(len(male), 6)
        base = next(x for x in male if '| base |' in x and 'remove' in x)
        self.assertIn('| 0.80 | 0.00 | 0.840 | 80.0 | remove |', base)
        self.assertIn('| +40.0 |', base)
        self.assertTrue(base.rstrip().endswith('80 |'))
        table = text.split('## Male')[1].split('## Young')[0]
        columns = {x.count('|') for x in table.split('\n') if x.startswith('|')}
        self.assertEqual(columns, {14})


if __name__ == '__main__':
    unittest.main()
