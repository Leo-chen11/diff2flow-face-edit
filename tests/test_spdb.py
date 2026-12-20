"""CPU checks including a complete pilot using synthetic images and teacher responses."""
from collections import Counter
import csv
import json
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from common.bank_data import manifest, save_bank
from common.spdb import Reading, compare, load_local, metrics, oracle, splice
from scripts import fit_spdb, spdb


class TestComparisons(unittest.TestCase):
    def test_compare(self):
        eye = torch.eye(2)
        src = Reading(torch.tensor([[[-1., .2], [-2., .1]], [[1., .3], [2., .2]]]), eye)
        target = Reading(-src.logits, eye)
        base = metrics(src, target, 0, torch.tensor([1., -1.]))
        self.assertEqual(base['progress'].tolist(), [[2., 4.], [2., 4.]])
        base['identity'][:] = .8
        plus = dict(base, identity=torch.tensor([.9, .9]))
        neg = dict(base, identity=torch.tensor([.85, .91]))
        ok = torch.ones(2, dtype=torch.bool)
        def judge(p, m):
            return compare(base, p, m, ok, torch.tensor([.5, .2]), .005, 0.)['reason']
        self.assertEqual(judge(plus, neg), ['accept', 'id_vs_mirror'])
        self.assertEqual(judge(plus, dict(neg, progress=neg['progress'] + .3)), ['progress_gap']*2)
        self.assertEqual(judge(dict(plus, drift=base['drift']+.01), neg)[0], 'drift')
        self.assertEqual(judge(dict(plus, target_ok=~ok), neg), ['plus_failed']*2)
        self.assertEqual(judge(dict(plus, identity=torch.zeros(2)), neg), ['id_vs_b0']*2)

    def test_group_isolation_and_oracle_denominator(self):
        f = torch.randn(3, 18, 512)
        labels = torch.tensor([[True, True, False], [False]*3, [False, False, True]])
        gains = torch.tensor([[.01, .02, .12], [.04, .03, .05], [.02, .03, .01]])
        choice, gain = oracle(labels, gains)
        self.assertEqual(choice.tolist(), [1, -1, 2])
        self.assertAlmostEqual(gain.mean().item(), .01)
        new = splice(f, -f, choice)
        expected = f.clone()
        expected[0, 4:8] *= -1
        expected[2, 8:] *= -1
        self.assertTrue(torch.equal(new, expected))

    def test_checkpoint_bank_and_split_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, first = root/'B0 (test)', root/'first'
            (run/'save_models').mkdir(parents=True)
            first.mkdir()
            bank = root/'bank.pth'
            index = root/'ffhq.txt'
            index.write_text('path,split\na,0\nb,1\n')
            cfg = dict(model_name='SDFlow', velocity_field='dof', direction_bank_path=None,
                       bank_prior_weight=0, attribute_index=list(spdb.NAMES), index_file=str(index))
            (first/'config.json').write_text(json.dumps(cfg))
            (run/'config.json').write_text(json.dumps(dict(cfg, resume_dir=str(first))))
            args = spdb.parse_args(['--checkpoint_dir', str(run/'save_models'), '--bank', str(bank)])
            with self.assertRaisesRegex(FileNotFoundError, '100000'):
                spdb.inputs(args)
            for m in ('prior', 'conditioner'):
                (run/'save_models'/f'{m}-0100000').touch()
            save_bank(dict(attribute_index=list(spdb.NAMES), direction_units=torch.zeros(5, 4)),
                      bank, manifest(['a'], ['b']), Namespace())
            with patch.object(spdb, 'Bank') as model:
                _, split, _, sig = spdb.inputs(args)
                self.assertTrue(model.called)
                self.assertEqual(split, (['a'], ['b']))
                self.assertEqual(sig['step'], 100000)
            with bank.open('ab') as f:
                f.write(b'x')
            with self.assertRaisesRegex(ValueError, 'hash'):
                spdb.inputs(args)
            (first/'config.json').write_text(json.dumps(dict(cfg, direction_bank_path='old.pth')))
            with self.assertRaisesRegex(ValueError, 'no-bank'):
                spdb.inputs(args)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            Reading(torch.tensor([float('nan')]), torch.eye(2))
        with self.assertRaises(ValueError):
            splice(torch.eye(2), torch.eye(2), torch.tensor([-2, 0]))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'config.json').write_text('{"direction_bank_path":"old.pth"}')
            with self.assertRaisesRegex(ValueError, 'no-bank'):
                spdb.b0_config(p)
            (p/'tol.json').write_text('{"15":[0.1]}')
            args = spdb.parse_args(['--tolerances', str(p/'tol.json')])
            with self.assertRaises(ValueError):
                spdb.tolerances(args, [15], 2)


class FakeDataset:
    image_list = list(range(60))
    preds = [torch.full((40,), float(i % 2)) for i in image_list]

    def _lookup_precomputed(self, store, i):
        return store[i]

    def __getitem__(self, i):
        return torch.zeros(3, 8, 8), torch.full((18, 512), .2 if i % 2 else -.2), self.preds[i]


class FakeEditor:
    attrs = list(spdb.NAMES)
    batch, scale, angle, device = 2, 1., 10., 'cpu'
    ds = FakeDataset()

    def __init__(self, *args):
        self.bank = self

    def route(self, a, k, sign):
        direction = a.new_zeros(len(a), 18, 512)
        direction[:, :, 1] = sign[:, None]
        return direction, sign.long()*0

    def condition(self, photo, w):
        return None, torch.full((len(w), 5), .5)

    def flow(self, w, h, a, k, sign):
        f = torch.zeros_like(w)
        f[:, :, 0] = sign[:, None]
        return f

    def render(self, w):
        return w[:, :3, :64].reshape(-1, 3, 8, 8)

    def read(self, img):
        z = img[:, 0, 0, 0]
        logits = z[:, None, None].expand(-1, 2, 5)
        return Reading(logits, torch.stack((z, torch.ones_like(z)), dim=1))


class TestAudit(unittest.TestCase):
    def test_pilot_and_disabled_selector(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            signature = {'step': 100000}
            index = root/'ffhq.txt'
            index.write_text('path,split\ntrain.png,0\ndev.png,1\n')
            cfg = {'index_file': str(index), 'extra_teacher_weights':'second', 'extra_teacher_backbone':'test',
                   'attribute_index':FakeEditor.attrs}
            inputs = cfg, (['train.png'], ['dev.png']), None, signature
            out = root/'my results'
            with patch.object(spdb, 'inputs', return_value=inputs), patch.object(
                    spdb, 'Editor', FakeEditor), patch.object(torch.cuda, 'is_available', return_value=True):
                spdb.main(['--per_direction', '3', '--out_dir', str(out)])
            with (out/'cases.csv').open() as f:
                cases = list(csv.DictReader(f))
            self.assertEqual(len(cases), 90)
            self.assertEqual(set(Counter(r['face'] for r in cases).values()), {3})
            self.assertEqual(len(list(out.glob('*.png'))), 10)
            self.assertIn('minus_q1', cases[0])
            with ZipFile(out/'spdb_report.zip') as z:
                self.assertEqual(sorted(z.namelist()),
                                 ['cases.csv', 'reasons.json', 'requests.csv', 'run.json', 'summary.csv'])
                self.assertNotIn(str(out), z.read('run.json').decode())
            data = load_local(out/'samples.pt')
            self.assertEqual(tuple(data['features'].shape), (30, 3, 52))
            self.assertFalse(data['labels'].any())
            summary = fit_spdb.fit(out)
            self.assertIsNone(summary['threshold'])
            model = fit_spdb.load_selector(out/'selector.pt', signature, 'cpu')
            f = torch.randn(3, 18, 512)
            ctx = FakeEditor()
            corr, choice, _ = spdb.Editor.correct(ctx, f, torch.rand(3, 5), 0, torch.ones(3), model)
            self.assertTrue(torch.equal(f, corr))
            self.assertEqual(choice.tolist(), [-1]*3)
