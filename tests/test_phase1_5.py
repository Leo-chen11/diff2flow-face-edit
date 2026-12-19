import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models.direction_bank import AttributeDirectionBank
from scripts.phase1_5 import (fit_basis, preview_args, preview_ids, project, sheet,
                              variants, COLUMNS, write_summary, reserve_output)


class TestPreview(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6)

    def test_repeated_output(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'SDFlow-main (副本)'/'phase1_5_scale_1.25'
            self.assertEqual(reserve_output(path), path)
            existing = path/'cases.csv'
            existing.write_text('original')
            for n in (1, 2):
                out = reserve_output(path)
                self.assertEqual(out.name, f'phase1_5_scale_1.25_rerun{n}')
                self.assertTrue(out.is_dir())
            self.assertEqual(existing.read_text(), 'original')
            with self.assertRaises(FileExistsError):
                reserve_output(existing)

    def test_preview_order(self):
        scores = torch.randint(0, 2, (34, 40))
        ds = SimpleNamespace(preds=scores, image_list=list(range(34)),
                             _lookup_precomputed=lambda p, i: p[i])
        ids = preview_ids(ds, [15, 20, 39, 31, 5], 8)
        self.assertEqual(len(set(ids)), 8)
        self.assertEqual(ids[:2], [int(torch.argsort(scores[:, 15].float(), descending=d)[0])
                                   for d in (False, True)])
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d)/'save_images'/'120000_0_test.png'
            ref.parent.mkdir()
            ref.touch()
            argv = preview_args(['--reference_grid', str(ref)])
            self.assertEqual(argv[-4:], ['--checkpoint_dir', d, '--step', '120000'])

    def test_projection(self):
        scores = torch.rand(80, 40)
        slopes = torch.randn(2, 3, 16)
        known = torch.einsum('bi,ild->bld', scores[:, [18,36]], slopes)
        w = known + scores[:,20,None,None]*torch.randn(3,16)
        q = fit_basis(w, scores)
        self.assertLess(project(known, q, 1.).abs().max(), 1e-5)
        torch.testing.assert_close(project(w, q, 0.), w)

    @torch.no_grad()
    def test_interventions(self):
        bank = AttributeDirectionBank(num_attrs=5, num_layers=18, latent_dim=512, num_k=3,
                                      bank_mode='anneal', bank_mix=0.).eval()
        bank.direction_units.copy_(F.normalize(torch.randn_like(bank.direction_units), dim=-1))
        w = torch.randn(2, 18, 512)
        flow = torch.randn_like(w)
        a = torch.rand(2, 5)
        change = torch.zeros_like(a)
        change[:, 1] = .4
        q = torch.linalg.qr(torch.randn(18,512,2))[0]
        result = variants(bank, w, a, change, 1, flow, q, 1., lambda d: d)
        self.assertEqual((bank.bank_mode, bank.bank_mix), ('anneal', 0.))
        self.assertEqual(tuple(result), COLUMNS)
        torch.testing.assert_close(result['Run'], result['Flow'])
        torch.testing.assert_close(result['Flow'], flow)
        torch.testing.assert_close(result['Bank'], bank._last_dir_delta)
        self.assertGreater(result['Bank'].norm(), 0)
        self.assertFalse(torch.allclose(result['Mix 50%'], flow))
        self.assertLessEqual(result['Flow - proj'].norm(), flow.norm())

    def test_outputs(self):
        images = {key: torch.rand(2, 3, 64, 64) for key in COLUMNS}
        self.assertEqual(sheet(images, [4, 7], 'Male', zoom=True).size, (1596, 496))
        rows = [dict(attribute='Male', variant=k, progress=.1, id_cos=.95, drift=.04,
                     lipstick_change=v, makeup_change=.08, norm=1.)
                for k in COLUMNS for v in (-.3, .3)]
        with tempfile.TemporaryDirectory() as d:
            write_summary(rows, Path(d))
            with open(Path(d)/'summary.csv') as f:
                table = list(csv.DictReader(f))
            self.assertEqual(len(table), 6)
            self.assertAlmostEqual(float(table[0]['lipstick_change']), .3)
