"""scripts/shortcut_budget_audit.py: matched-accuracy pairing, intervals, beard-safe skin colour, whole run."""
import argparse
import contextlib
import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from scripts import shortcut_budget_audit as audit


def cases(n=120, seed=0):
    """Faces that flip at strength t; ArcFace falls with strength; swap8 costs .02, cut8 never flips."""
    rng = np.random.default_rng(seed)
    flip, base, rows = rng.uniform(.1, 1.1, n), rng.normal(.9, .05, n), []
    for v in audit.VARIANTS:
        for s in audit.SCALES:
            for i in range(n):
                nan = float('nan')
                beard = i % 3 == 0
                rows.append(dict(face=i, direction='remove', strength=s, variant=v,
                                 r50=float(s >= flip[i] and v != 'cut8'), r18=float(s >= flip[i] + .1),
                                 arc=base[i] - .1 * s - .02 * (v == 'swap8'), earring_change=0., edit_norm=s,
                                 beard_gone=1. if beard else nan, lip_a=20. + (30 if v == 'base' else 0), delta_a=0.,
                                 lip_de=12. if v == 'base' else 4., skin_de=8., upper_de=6. if v == 'base' else 2.,
                                 nobeard_de=nan if beard else 5., skin_L=0., abs_L=0., skin_b=0., abs_b=0.,
                                 bg_de=nan if i == 0 and v == 'bank' else 1., bg_fraction=.3))
    return rows


@contextlib.contextmanager
def replaced_modules(fake):
    """Like patch.dict(sys.modules, fake), but keeps modules torch loads meanwhile: some cannot load twice."""
    before = {k: sys.modules.get(k) for k in fake}
    sys.modules.update(fake)
    try:
        yield
    finally:
        for k, m in before.items():
            if m is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = m


class TestAudit(unittest.TestCase):
    def test_matching_and_intervals(self):
        rows = cases()
        curves = audit.summarize(rows, 40.)
        one = {x['strength']: x for x in curves if x['variant'] == 'base'}
        self.assertEqual(one[1.]['n_nobeard_de'], 80)
        self.assertEqual(one[1.]['n_bg_de'], 119)             # missing for one variant: left out of all six
        self.assertEqual(one[1.]['vivid'], 1.)
        result = audit.contrasts(rows, n_boot=300)
        get = {(x['contrast'], x['metric']): x for x in result if x['r50'] == .9}
        arc = get['swap8 - base', 'arc']
        self.assertAlmostEqual(arc['difference'], -.02, places=6)   # same faces, same strength: pairing is exact
        self.assertTrue(arc['low'] <= -.02 + 1e-9 and arc['high'] >= -.02 - 1e-9 and arc['high'] - arc['low'] < 1e-6)
        self.assertAlmostEqual(get['swap8 - base', 'upper_de']['difference'], -4.)
        self.assertAlmostEqual(get['swap8 - base', 'vivid']['difference'], -1.)
        self.assertEqual(get['cut8 - base', 'arc']['unreachable'], 1.)
        self.assertTrue(np.isnan(get['cut8 - base', 'arc']['difference']))
        # the point estimate is the one report() prints
        a, b, w = audit.crossing([x for x in curves if x['variant'] == 'swap8'], .9)
        r50 = np.array([one[s]['r50'] for s in audit.SCALES])
        value = np.array([[x['arc']] for s in audit.SCALES for x in curves
                          if x['variant'] == 'swap8' and x['strength'] == s])
        self.assertAlmostEqual(audit.matched(r50, value, .9)[0], (1 - w) * a['arc'] + w * b['arc'])
        self.assertIsNone(audit.matched(np.array([.95, 1.]), np.zeros((2, 1)), .9))
        text = audit.report(curves, 40.) + audit.contrast_table(result)
        for block in text.split('\n\n'):
            table = [x for x in block.split('\n') if x.startswith('|')]
            self.assertLessEqual(len({x.count('|') for x in table}), 1)
        self.assertIn('| cut8 - base | NA |', text)

    def test_replay_error(self):
        x = torch.ones(3, 18, 512)
        y = x.clone()
        y[1] *= 1.01
        self.assertAlmostEqual(audit.replay_error(x, y), .01, places=5)
        self.assertEqual(audit.replay_error(x, x), 0)

    def test_beard_is_left_out(self):
        seg = torch.zeros(2, 20, 20)
        seg[:, 2:18, 2:18] = 1
        seg[0, 8:11, 9:11] = 10                               # second face: no visible nose
        upper = audit.above_nose_tip(seg)
        self.assertTrue(upper[0, :10].all() and not upper[0, 10:].any() and not upper[1].any())
        before = torch.full((2, 3, 20, 20), 60.)
        after = before.clone()
        after[:, 0, 11:] = 80.                                # a shaved jaw gets lighter
        skin = [audit.region(x, seg == 1)[0] for x in (before, after)]
        up = [audit.region(x, (seg == 1) & upper)[0] for x in (before, after)]
        self.assertGreater((skin[1] - skin[0])[0].norm(), 5)
        self.assertEqual((up[1] - up[0])[0].norm(), 0)
        self.assertTrue(up[0][1].isnan().all())

    def test_whole_run(self):
        """main() with stub models: w[0,0] = male, w[0,1] = beard, w[12,0] = lip red, w[12,1] = skin tone."""
        n, size = 500, 24
        g = torch.Generator().manual_seed(0)
        W = torch.zeros(n, 18, 512)
        W[:, 0, 0] = torch.where(torch.rand(n, generator=g) > .5, 1., -1.) * (1 + torch.rand(n, generator=g))
        W[:, 0, 1] = torch.where((W[:, 0, 0] > 0) & (torch.arange(n) % 3 == 0), 1., -1.)
        seg = torch.zeros(size, size)
        seg[2:20, 4:20], seg[8:10, 10:14], seg[13:16, 6:18] = 1, 10, 12

        def draw(ws, **kw):
            w = ws[0]
            x = torch.zeros(len(w), 3, size, size)
            x += (seg == 1) * (.2 + .1 * w[:, 12, 1])[:, None, None, None]
            jaw = (seg == 1) & (torch.arange(size)[:, None] > 10)
            x -= jaw * (w[:, 0, 1] > 0)[:, None, None, None] * .4
            x[:, 0] += (seg == 12) * (.1 + .3 * w[:, 12, 0])[:, None, None]
            x[:, 0, -1, -1], x[:, 1, -1, -1] = w[:, 0, 0] / 9, w[:, 0, 1] / 9
            return (x,)

        def probs(x, gain):
            out = torch.full((len(x), 40), .5)
            out[:, 20], out[:, 24] = torch.sigmoid(x[:, 0, -1, -1] * 9 * gain), torch.sigmoid(-x[:, 1, -1, -1] * 9 * gain)
            return out

        class Bank:
            bank_mode, bank_mix = 'anneal', 0.
            def set_mode(self, m): self.bank_mode = m
            def set_mix(self, m): self.bank_mix = m
            def __call__(self, flow, change, attr_idx, latent, route_scores):
                assert self.bank_mode == 'replace' and flow.eq(0).all()
                out = torch.zeros_like(flow)
                out[:, 0, 0] = change[:, 0] * 2
                return out

        def flow_edit(prior, bank, w, a, h, li, sc, attr, d):
            out = torch.zeros_like(w)
            out[:, 0, 0], out[:, 0, 1] = d * sc * 2.5, -sc * (d < 0) * 2.
            out[:, 12, 0], out[:, 12, 1] = -d * sc, -d * sc
            out[:, 5] = torch.randn(512) * .1                 # the ODE solver's random probe
            return out, None, None

        def parser():
            p = argparse.ArgumentParser()
            for k in ('checkpoint_dir', 'index_file', 'image_root', 'latent_file', 'preds_file', 'direction_bank_path',
                      'independent_attr_weights', 'independent_attr_backbone', 'face_parser_weights'):
                p.add_argument('--' + k, default='')
            for k, v in dict(step=None, batch=50, num_samples=500, sample_offset=0, img_size=8).items():
                p.add_argument('--' + k, type=int, default=v)
            p.set_defaults(eval_resize='nearest', preserve_boundaries=None, id_project_gamma=0., attribute_index=[20])
            return p

        class Faces(torch.utils.data.Dataset):
            image_list = [f'{i}.png' for i in range(n)]
            def __init__(self, **kw): pass
            def __len__(self): return n
            def __getitem__(self, i): return torch.zeros(3, 8, 8), W[i], 0

        E = types.ModuleType('evaluation.evaluate_sdflow')
        E.build_parser, E.apply_run_config = parser, lambda a: a
        E.load_models = lambda a: (None, types.SimpleNamespace(
            make_condition=lambda img, w, i: (None, None, torch.zeros(len(w), 1))), draw, None, None, None, Bank())
        E._ckpt_path = lambda root, key, step: str(Path(root) / f'{key}-{step}')
        E.build_optional_judges = lambda a, i, c: (None, None, None, lambda x: (torch.logit(probs(x, 1.)),), None,
                                                   types.SimpleNamespace(scores=lambda x: probs(x, .9)))
        E.resize_for_judge, E.bank_edit = (lambda x, s: x), flow_edit
        E.edited_attr_value = lambda src, sc, attr, direction=None: src + direction * sc
        E._FINAL_DELTA_MAX_NORM, E.cap_delta_norm = None, lambda d, c: d
        package = types.ModuleType('evaluation')
        package.evaluate_sdflow = E
        fake = {'evaluation': package, 'evaluation.evaluate_sdflow': E}
        for name, attrs in {
                'models.arcface': dict(ArcFaceJudge=lambda w: types.SimpleNamespace(
                    extract=lambda x: F.normalize(x.flatten(1) + .3, dim=1))),
                'models.dataset': dict(SDFlowDataset=Faces),
                'common.face_parser': dict(FaceParser=lambda weights_path: torch.nn.Identity()),
                'scripts.editing_curves': dict(parse_seg=lambda p, x: seg.expand(len(x), 1, -1, -1))}.items():
            fake[name] = types.ModuleType(name)
            vars(fake[name]).update(attrs)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for f in ('config.json', 'prior-130000', 'conditioner-130000', 'direction_bank-130000', 'i.txt', 'b.pth'):
                (run / f).write_text('{}')
            argv = ['x', '--checkpoint_dir', tmp, '--index_file', f'{tmp}/i.txt', '--direction_bank_path', f'{tmp}/b.pth']
            state = torch.get_rng_state()
            try:
                with replaced_modules(fake), patch.object(sys, 'argv', argv), \
                        patch.object(torch.Tensor, 'cuda', lambda self, *a, **k: self), \
                        patch.object(torch.nn.Module, 'cuda', lambda self, *a, **k: self):
                    audit.main()
            finally:
                torch.use_deterministic_algorithms(False)
                torch.set_rng_state(state)
            out = run / 'appearance_budget_dev'
            self.assertEqual({f.name for f in out.iterdir()}, {'cases.csv', 'curves.csv', 'contrasts.csv', 'budget_check.csv',
                                                               'report.md', 'Male.png', 'run.json'})
            info = json.loads((out / 'run.json').read_text())
            self.assertEqual(info['bank_mode'], 'anneal')
            self.assertEqual(info['first_pair_replay_error'], dict(flow=0., bank=0.))
            with open(out / 'contrasts.csv') as f:
                got = {(x['direction'], x['contrast'], x['metric']): x for x in csv.DictReader(f) if x['r50'] == '0.9'}
            value = lambda *k: float(got[k]['difference'])
            # layer 12 holds the lip and skin colour: cut and swap remove it, whichever way the edit goes
            self.assertLess(value('remove', 'swap8 - base', 'vivid'), -.5)
            self.assertLess(value('remove', 'swap8 - base', 'upper_de'), -1)
            self.assertLess(float(got['remove', 'swap8 - base', 'upper_de']['high']), 0)
            self.assertAlmostEqual(value('remove', 'swap8 - cut8', 'upper_de'), 0, places=4)
            with open(out / 'curves.csv') as f:
                cut = [x for x in csv.DictReader(f) if (x['direction'], x['variant'], x['strength']) == ('remove', 'cut8', '1.0')][0]
            # the shaved jaw moves the whole-skin colour but not the upper skin or the beardless men
            self.assertGreater(float(cut['skin_de']), 1)
            self.assertLess(max(float(cut['upper_de']), float(cut['nobeard_de'])), 1e-3)


if __name__ == '__main__':
    unittest.main()
