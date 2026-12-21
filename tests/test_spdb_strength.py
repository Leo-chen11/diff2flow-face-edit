import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import spdb, spdb_strength
try:
    from tests.test_spdb import FakeEditor
except ImportError:  # unittest discover -s tests
    from test_spdb import FakeEditor


class TestStrength(unittest.TestCase):
    def test_two_teacher_constraint_and_unreachable(self):
        base = dict(progress=torch.ones(4, 2))

        def score(radius):
            return dict(progress=radius[:, None] * torch.tensor([
                [1.2, 1.1], [.9, .95], [.4, .5], [1., 1.2]]))

        radius, after, ok = spdb_strength.at_strength(score, base, score(torch.ones(4)))
        self.assertEqual(ok.tolist(), [True, True, False, True])
        self.assertTrue((after['progress'][ok] >= 1.).all())
        self.assertTrue(torch.allclose(radius, torch.tensor([1/1.1, 1/.9, 1., 1.]), atol=.0005))

    def test_identity_gain_from_underediting_vanishes(self):
        base = dict(progress=torch.ones(1, 2))

        def score(radius):
            strength = radius * .9
            return dict(progress=strength[:, None].expand(-1, 2), identity=1. - .2 * strength)

        raw = score(torch.ones(1))
        self.assertGreater(raw['identity'].item(), .81)
        _, after, ok = spdb_strength.at_strength(score, base, raw)
        self.assertTrue(ok.item())
        self.assertAlmostEqual(after['identity'].item(), .8, places=3)

    def test_empty_pair_summary(self):
        for row in spdb_strength.summarize([]):
            self.assertEqual(row['paired'], 0)
            self.assertIsNone(row['gain'])

    def test_reproducible_replay(self):
        class Editor(FakeEditor):
            cap = None

            def render(self, w):
                # Make the teacher sensitive to both modified layer groups.
                return w.mean(1)[:, :192].reshape(-1, 3, 8, 8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root/'ffhq.txt'
            index.write_text('path,split\ntrain.png,0\ndev.png,1\n')
            cfg = dict(index_file=str(index), extra_teacher_weights='second',
                       extra_teacher_backbone='test', attribute_index=Editor.attrs)
            inputs = cfg, (['train.png'], ['dev.png']), None, {'step':100000}
            audit = root/'pilot'
            with patch.object(spdb, 'inputs', return_value=inputs), patch.object(
                    spdb, 'Editor', Editor), patch.object(torch.cuda, 'is_available', return_value=True), \
                    patch.object(torch.cuda, 'get_device_name', return_value='synthetic'):
                spdb.main(['--per_direction','3','--out_dir',str(audit)])
                for _ in range(2):
                    spdb_strength.main(['--audit_dir', str(audit)])
                for name in ['strength_report.json','strength_cases.csv','strength_summary.csv']:
                    self.assertEqual((audit/'young_strength'/name).read_bytes(),
                                     (audit/'young_strength_rerun1'/name).read_bytes())
                report = json.loads((audit/'young_strength/strength_report.json').read_text())
                self.assertEqual(report['max_replay_id_error'], 0)
                self.assertEqual(report['max_replay_q_error'], 0)
                self.assertEqual(len(report['summary']), 4)
                for row in report['summary']:
                    self.assertEqual(row['paired'], 6)
                    self.assertGreaterEqual(row['dq0'], 0)
                    self.assertLess(row['dq0'], .001)
