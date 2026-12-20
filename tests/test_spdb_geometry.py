import math
import unittest

import torch
import torch.nn.functional as F

from common.bank_data import manifest
from common.spdb_geometry import Bank, GROUPS, perturb


class TestBank(unittest.TestCase):
    def setUp(self):
        self.attrs = [15, 20, 39, 31, 5]
        self.split = manifest(['train.jpg'], ['dev.jpg'])
        strata = {i: ['male_young', 'male_old', 'female_young', 'female_old']
                  for i in (15, 31, 5)}
        strata[20] = ['young_glasses', 'young_noglasses', 'old_glasses', 'old_noglasses']
        strata[39] = ['weighted_avg_k1'] * 4
        units = torch.zeros(5, 4, 18, 512)
        for i in range(4):
            units[:, i, :, i] = 1
        units[2, 1:] = units[2, 0].clone()
        self.data = dict(attribute_index=self.attrs, fit_split=self.split, num_k=4, age_k=1,
                         stratification=strata, direction_units=units, layer_norms=torch.ones(5, 4, 18))

    def test_signed_source_routing(self):
        bank = Bank(self.data, self.attrs, self.split)
        a = torch.tensor([[.1, .5, .8, 0, 0], [.9, .9, .1, 0, 0],
                          [.9, .1, .5, 0, 0], [.1, .1, .1, 0, 0]])
        sign = torch.tensor([1., -1., 1., -1.])
        for k in range(5):
            b, slots = bank.route(a, k, sign)
            want = {1: [1, 2, 0, 3], 2: [0, 0, 0, 0]}.get(k, [0, 1, 2, 3])
            self.assertEqual(slots.tolist(), want)
            self.assertEqual(slots.dtype, torch.long)
            expected = self.data['direction_units'][k, want] * sign[:, None, None]
            torch.testing.assert_close(b, expected)
        with self.assertRaises(ValueError):
            bank.route(a, 0, sign * 0)

    def test_refuse_unverified_or_incompatible_layout(self):
        wrong = self.data['direction_units'].clone()
        wrong[2, 3, 0] *= -1
        for changes in [dict(fit_split={}), dict(attribute_index=self.attrs[::-1]),
                        dict(num_k=12), dict(age_k=4), dict(stratification={}),
                        dict(direction_units=wrong), dict(layer_norms=torch.ones(5, 4)),
                        dict(direction_units=wrong * float('nan'))]:
            with self.assertRaises(ValueError):
                Bank(dict(self.data, **changes), self.attrs, self.split)


class TestRotation(unittest.TestCase):
    def test_symmetry_and_norm(self):
        self.assertEqual([j for lo, hi in GROUPS for j in range(lo, hi)], list(range(18)))
        gen = torch.Generator().manual_seed(19)
        f, b = torch.randn(2, 3, 18, 512, generator=gen).unbind()
        plus, minus, c, active = perturb(f, b)
        self.assertTrue(active.all())
        self.assertEqual(active.shape, (3, 18))
        self.assertTrue((F.cosine_similarity(plus, b, dim=-1) > c).all())
        self.assertTrue((F.cosine_similarity(minus, b, dim=-1) < c).all())
        for x in (plus, minus):
            torch.testing.assert_close(x.norm(dim=-1), f.norm(dim=-1))
        torch.testing.assert_close((plus - f).norm(dim=-1), (minus - f).norm(dim=-1))
        torch.testing.assert_close((plus + minus) / 2, f * math.cos(math.radians(10)))

    def test_half_angle_cap(self):
        f = torch.zeros(1, 18, 512, dtype=torch.float64)
        f[..., 0] = 3
        b = torch.zeros_like(f)
        b[..., 0], b[..., 1] = math.cos(math.radians(8)), math.sin(math.radians(8))
        for sign, plus_angle, minus_angle in [(1, 4, 12), (-1, 168, 176)]:
            p, m, c, active = perturb(f, sign * b, 10)
            self.assertTrue(active.all())
            for x, deg in [(p, plus_angle), (m, minus_angle)]:
                torch.testing.assert_close(F.cosine_similarity(x, sign * b, dim=-1),
                                           torch.full_like(c, math.cos(math.radians(deg))))

    def test_exact_fallback_mixed_precision(self):
        f = torch.randn(2, 18, 512).half()
        b = f.clone()
        b[:, 1].neg_()
        f[:, 2] = 0
        b[:, 3] = 0
        b[:, 4] = b[:, 4].roll(7, dims=-1)
        p, m, c, active = perturb(f, b)
        self.assertEqual(p.dtype, f.dtype)
        self.assertTrue(torch.isfinite(c).all())
        self.assertTrue(active[:, 4].all())
        self.assertEqual(active.sum().item(), 2)
        for x in (p, m):
            self.assertTrue(torch.equal(x[~active], f[~active]))
        self.assertFalse(perturb(f, b, 0)[3].any())
        with self.assertRaises(ValueError):
            perturb(f, b, -1)
