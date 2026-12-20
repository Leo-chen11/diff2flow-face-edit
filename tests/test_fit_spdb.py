import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts import fit_spdb as s


class TestSelector(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'selector.pt'
        self.signature = {'step': 100000, 'attributes': [15, 20]}
        self.run = {'complete': True, 'split': 'train', 'signature': self.signature}
        faces = torch.arange(50).repeat(2)
        labels = torch.arange(3)[None, :] == faces[:, None] % 3
        x = torch.stack((labels.float() * 2 - 1, faces[:, None].expand(-1, 3).float()), -1)
        self.data = dict(faces=faces, features=x, labels=labels, gain=x[:, :, 0] * .01,
                         valid=torch.ones_like(labels))
        self.write()

    def write(self):
        (self.root / 'run.json').write_text(json.dumps(self.run))
        torch.save(self.data, self.root / 'samples.pt')

    def test_fit_and_choose(self):
        result = s.fit(self.root)
        self.assertEqual(result['selected'], 20)
        self.assertEqual(result['precision'], 1.)
        cal = s._split(self.data['faces'], 1)
        self.assertTrue(torch.equal(cal[:50], cal[50:]))
        self.assertTrue(torch.equal(s._load(self.path)['mean'], self.data['features'][~cal].reshape(-1, 2).mean(0)))
        selector = s.load_selector(self.path, self.signature, 'cpu')
        features, valid = self.data['features'], self.data['valid']
        action, _ = selector.choose(features, valid)
        self.assertTrue(torch.equal(action[cal], self.data['faces'][cal] % 3))
        valid[0] = False
        valid[1, 1] = False
        action, score = selector.choose(features, valid)
        self.assertEqual(action[:2].tolist(), [-1, -1])
        self.assertEqual(score[0].item(), 0.)
        with self.assertRaises(FileExistsError):
            s.fit(self.root)
        with self.assertRaisesRegex(ValueError, 'signature'):
            s.load_selector(self.path, {'step': 50000}, 'cpu')

    def test_insufficient_data_keeps_b0(self):
        result = s.fit(self.root, min_selected=21)
        self.assertIsNone(result['threshold'])
        selector = s.load_selector(self.path, self.signature, 'cpu')
        action, score = selector.choose(self.data['features'], self.data['valid'])
        self.assertTrue((action == -1).all())
        self.assertTrue((score == 0).all())

    def test_calibration_counts_only_top_actions_and_ties(self):
        scores = torch.tensor([.9, .8, .8, -1.])
        groups = torch.tensor([0, 1, 2, 0])
        labels = torch.ones(4, 3, dtype=torch.bool)
        labels[2, 2] = False
        gain = torch.ones(4, 3)
        def check(min_selected, min_precision):
            return s._calibrate(scores, groups, labels, gain, min_selected, min_precision)
        self.assertEqual(check(1, .8)['selected'], 1)
        self.assertEqual(check(2, .8)['selected'], 0)
        self.assertEqual(check(1, .6)['selected'], 3)
        gain[2, 2] = -2.
        self.assertIsNone(check(2, .6)['threshold'])

    def test_reject_wrong_split_or_incomplete(self):
        for split, complete in [('test', True), ('train', False)]:
            self.run.update(split=split, complete=complete)
            self.write()
            with self.assertRaisesRegex(ValueError, 'training audit'):
                s.fit(self.root)
