"""scripts/isdc_diagnosis.py: drift formulas, planted effects, whole run with stub models."""
import argparse
import csv
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from scripts import isdc_diagnosis as isdc
from tests.test_shortcut_budget_audit import replaced_modules

N = 400
sig = lambda x: 1 / (1 + np.exp(-x))


def readings(repair=False, hidden=False, seed=0, error=.15):
    """Five edited attributes; Male also moves Wearing_Lipstick. repair: the edits undo part of the inversion.
    hidden: the photo's reading decides the strength a face needs."""
    rng = np.random.default_rng(seed)
    attrs, S = list(isdc.EDITS), len(isdc.SCALES)
    z = rng.normal(0, 1.5, (N, 40))                                       # logits of the reconstruction
    z[:, attrs] = np.where(rng.random((N, 5)) > .5, 1, -1) * rng.uniform(1, 3, (N, 5))
    gap = rng.normal(0, .8, (N, 40))                                      # reconstruction - photo
    noise = lambda: rng.normal(0, error, (3, N, 40))
    recon, photo = sig(z + noise()), sig(z - gap + noise())
    direction = np.where(recon[1][:, attrs].T > .5, -1, 1)
    edit, arc, colour = np.zeros((5, S, 3, N, 40)), np.zeros((5, S, N)), np.full((5, S, N, 4), 20.)
    for a, g in enumerate(attrs):
        speed = 4. + (direction[a] * gap[:, g] * 1.5 if hidden else 0)
        for s, scale in enumerate(isdc.SCALES):
            y = z.copy()
            y[:, g] += direction[a] * scale * speed
            if g == 20:
                y[:, isdc.LIPSTICK] -= direction[a] * scale * 3
            if repair:
                y -= .5 * gap * (np.arange(40) != g)
            edit[a, s], arc[a, s] = sig(y + noise()), 1 - .2 * scale
            colour[a, s, :, 0] += rng.normal(0, 3, N)
    both = recon[1:][:, :, attrs]
    train = rng.random((3000, 40))
    train[:, 36] = .9 - .8 * train[:, 20]
    return dict(attrs=attrs, scales=list(isdc.SCALES), photo=photo, recon=recon, edit=edit, arc=arc, direction=direction,
                consensus=((both > isdc.HI).all(0) | (both < isdc.LO).all(0)).T, colour_recon=20 + rng.normal(0, 3, (N, 4)),
                colour_edit=colour, train=train, meta=dict(checkpoint_dir='x', step=1))


class TestDiagnosis(unittest.TestCase):
    def test_drift(self):
        inv = np.array([.3, .3, .3, .3, -.3, 0.])
        ed = np.array([-.2, -.5, -.7, .1, .2, -.4])
        np.testing.assert_allclose(isdc.drift(inv, ed), [0, 0, .1, .1, 0, .4], atol=1e-12)
        np.testing.assert_allclose(isdc.segment_drift(inv, ed), [0, .2, .4, .1, 0, .4], atol=1e-12)

    def test_statistics(self):
        rng = np.random.default_rng(0)
        e = lambda: rng.normal(size=5000)
        z, gap = 2 * e(), e()
        photo, a, b = z - gap + .5 * e(), z + .8 * e(), z + .8 * e()       # three noisy readings
        self.assertLess(abs(isdc.beyond_recon(photo, z + .5 * e(), a, b)), .02)
        self.assertLess(isdc.beyond_recon(photo, z - gap, a, b), -.05)     # y follows the photo: opposite sign
        self.assertTrue(np.isnan(isdc.beyond_recon(photo, z, a, e())))
        self.assertAlmostEqual(isdc.spearman(z, z ** 3), 1)
        i, j, w = isdc.match(np.array([.5, .8, 1.]), .9)
        self.assertEqual((i, j), (1, 2))
        self.assertAlmostEqual(w, .5)
        self.assertIsNone(isdc.match(np.array([.95, 1.]), .9))
        self.assertIsNone(isdc.match(np.array([.5, .8]), .9))
        s, arc = isdc.needed_strength(.2, np.array([.2, .8]), 1, np.array([.9, .8]), np.array([.5, 1.]))
        self.assertAlmostEqual(s, .75)
        self.assertAlmostEqual(arc, .85)
        self.assertEqual(isdc.needed_strength(.2, np.array([.2, .3]), 1, np.array([.9, .8]), np.array([.5, 1.]))[0], np.inf)
        slope = isdc.dependency(readings()['train'], [15, 20])
        self.assertAlmostEqual(slope[1, 36], -.8, places=6)
        self.assertAlmostEqual(slope[1, 20], 1, places=6)

    def test_planted_effects(self):
        run = lambda **k: isdc.analyse(readings(**k), n_boot=200, n_shuffle=100)
        null, repair, hidden, noisy = run(), run(repair=True), run(hidden=True), run(error=.5)
        male = {(x['direction'], x['monitored']): x for x in null['drift'] if x['edit'] == 'Male'}
        self.assertGreater(male['remove', 'Wearing_Lipstick']['judges'], .2)
        self.assertLess(abs(male['remove', 'Big_Nose']['judges']), .05)
        beats = lambda t: sum(x['forgiven_D_seg'] > x['shuffled_high'] for x in t['forgiven'] if x['d_edit_from'] == 'judges')
        self.assertLessEqual(beats(null) + beats(noisy), 2)
        self.assertEqual(beats(repair), 10)
        found = lambda t: sum(x['low'] * x['high'] > 0 for x in t['needed']
                              if x['faces'] == 'all' and x['outcome'] == 'needed strength')
        self.assertLessEqual(found(null) + found(noisy), 1)
        self.assertGreaterEqual(found(hidden), 9)

    def test_whole_run(self):
        """main() with stub models: pixel [0, -1, j] of a face holds the logits of attribute j / 9."""
        n, size = 70, 40
        g = torch.Generator().manual_seed(0)
        W = torch.zeros(n, 18, 512)
        W[:, 0, :40] = (torch.randint(0, 2, (n, 40), generator=g) * 2 - 1) * (1 + torch.rand(n, 40, generator=g))
        seg = torch.zeros(size, size)
        seg[2:30, 4:36], seg[14:18, 16:24], seg[22:27, 8:32] = 1, 10, 12

        def draw(ws, **kw):
            x = torch.zeros(len(ws[0]), 3, size, size)
            x[:, 0] += (seg == 12) * .3
            x[:, 0, -1] = ws[0][:, 0, :40] / 9
            return (x,)

        def edit(prior, cond, G, idn, img, w, a, h, li, sc, direction_bank=None, attr_global_idx=None, direction=None):
            out = w.clone()
            out[:, 0, attr_global_idx] += direction * sc * 4
            return draw([out])[0]

        probs = lambda x, gain: torch.sigmoid(x[:, 0, -1] * 9 * gain)

        def parser():
            p = argparse.ArgumentParser()
            for k in ('checkpoint_dir', 'index_file', 'image_root', 'latent_file', 'preds_file', 'independent_attr_weights',
                      'independent_attr_backbone', 'face_parser_weights'):
                p.add_argument('--' + k, default='')
            for k, v in dict(step=None, batch=25, num_samples=500, sample_offset=0, img_size=8).items():
                p.add_argument('--' + k, type=int, default=v)
            p.set_defaults(eval_resize='nearest', preserve_boundaries=None, id_project_gamma=0., attribute_index=[15, 20, 39, 31, 5])
            return p

        class Faces(torch.utils.data.Dataset):
            image_list = [f'{i}.png' for i in range(n)]
            def __init__(self, **kw): pass
            def __len__(self): return n
            def __getitem__(self, i): return torch.zeros(3, 8, 8), W[i], 0

        E = types.ModuleType('evaluation.evaluate_sdflow')
        E.build_parser, E.apply_run_config, E._latest_step = parser, lambda a: a, lambda d: 100000
        E._ckpt_path = lambda root, key, step: f'{root}/{key}-{step}'
        E.load_models = lambda a: (torch.nn.Identity(), types.SimpleNamespace(
            make_condition=lambda img, w, i: (None, None, None)), draw, None, lambda x: (torch.logit(probs(x, 1.)),), None, None)
        E.build_optional_judges = lambda a, i, c: (None, None, None, lambda x: (torch.logit(probs(x, 1.1)),), None,
                                                   types.SimpleNamespace(scores=lambda x: probs(x, .9)))
        E.resize_for_judge, E.edit_single_attribute = (lambda x, s: x), edit
        package = types.ModuleType('evaluation')
        package.evaluate_sdflow = E
        fake = {'evaluation': package, 'evaluation.evaluate_sdflow': E}
        for name, attrs in {
                'models.arcface': dict(ArcFaceJudge=lambda w: types.SimpleNamespace(
                    extract=lambda x: F.normalize(x.flatten(1) + .3, dim=1))),
                'models.dataset': dict(SDFlowDataset=Faces),
                'common.face_parser': dict(FaceParser=lambda weights_path: torch.nn.Identity()),
                'scripts.editing_curves': dict(parse_seg=lambda p, x: seg.expand(len(x), 1, -1, -1),
                                               load_photo=lambda ds, i, dev: draw([W[i:i + 1] * .8])[0])}.items():
            fake[name] = types.ModuleType(name)
            vars(fake[name]).update(attrs)
        cuda = [patch.object(c, 'cuda', lambda self, *a, **k: self) for c in (torch.Tensor, torch.nn.Module)]
        with tempfile.TemporaryDirectory() as tmp, replaced_modules(fake), cuda[0], cuda[1]:
            with open(f'{tmp}/i.csv', 'w') as f:
                f.write('path,split\n' + ''.join(f'{i}.png,{i % 2}\n' for i in range(3000)))
            with patch.object(sys, 'argv', ['x', '--checkpoint_dir', f'{tmp}/untrained']), \
                    patch.object(sys, 'stderr'), self.assertRaises(SystemExit):
                isdc.main()
            self.assertFalse((Path(tmp) / 'untrained').exists())        # must not block the training that will make it
            (Path(tmp) / 'prior-100000').touch()
            torch.save(dict(paths=[f'{i}.png' for i in range(3000)], values=torch.rand(3000, 40)), f'{tmp}/s.pth')
            with patch.object(sys, 'argv', ['x', '--checkpoint_dir', tmp, '--index_file', f'{tmp}/i.csv', '--workers', '0',
                                            '--train_scores', f'{tmp}/s.pth', '--boot', '50']):
                isdc.main()
            out = Path(tmp) / 'isdc_diagnosis'
            text = (out / 'report.md').read_text(encoding='utf8')
            for block in text.split('\n\n'):
                rows = [x for x in block.split('\n') if x.startswith('|')]
                self.assertLessEqual(len({x.count('|') for x in rows}), 1)
            with open(out / 'points.csv') as f:
                points = list(csv.DictReader(f))
            self.assertEqual(sum(int(x['n']) for x in points), 5 * n)
            self.assertTrue(any(x['strength'] for x in points))
            with open(out / 'drift.csv') as f:                      # the stub edits touch nothing else
                self.assertTrue(all(abs(float(x['judges'])) < 1e-4 for x in csv.DictReader(f)))
            with patch.object(sys, 'argv', ['x', '--from_readings', str(out / 'readings.pt'), '--boot', '50']):
                isdc.main()
            self.assertEqual(text, (out / 'report.md').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
