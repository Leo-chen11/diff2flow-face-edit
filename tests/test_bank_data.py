"""CPU regression tests. No FFHQ images or model checkpoints required."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from common.bank_data import check_training_bank, read_split, training_inputs, validation_indices
from scripts.compare_direction_banks import compare
from scripts import extend_direction_bank as extend
from scripts import precompute_directions_stratified as build


class BankDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / 'index.csv'
        self.paths = [f'{i}.png' for i in range(132)]
        self.index.write_text('path,split\n' + ''.join(
            f'{p},{int(i >= 128)}\n' for i, p in enumerate(self.paths)))
        self.args = SimpleNamespace(index_file=str(self.index), seed=1, require_cross_judge_agree=[15])
        self.inputs = ['--index_file', str(self.index), '--seed', '1']
        g = torch.Generator().manual_seed(100)
        self.latents = torch.randn(132, 18, 512, generator=g)
        self.scores = torch.rand(132, 40, generator=g)
        self.binary = (self.scores > .5).float()
        self.bank = self.root / 'bank.pth'
        self.save_inputs()

    def save_inputs(self):
        for name, values in [('latent_file', self.latents), ('preds_file', self.binary),
                             ('continuous_preds_file', self.scores)]:
            file = str(self.root / (name + '.pth'))
            if not hasattr(self.args, name):
                setattr(self.args, name, file)
                self.inputs.extend(['--' + name, file])
            # Independent caches need not share a row order.
            order = torch.arange(132) if name == 'latent_file' else torch.arange(131, -1, -1)
            payload = dict(paths=[self.paths[i] for i in order], values=values[order])
            if name == 'continuous_preds_file':
                payload.update(values_cross_clip=values[order, 15:16], cross_attribute_index=[15])
            torch.save(payload, file)

    def build(self):
        cmd = ['build', *self.inputs, '--min_samples', '2', '--direction_method', 'mean_diff',
               '--require_cross_judge_agree', '15', '--output', str(self.bank)]
        with patch.object(sys, 'argv', cmd), contextlib.redirect_stdout(io.StringIO()):
            build.main()
        return torch.load(self.bank, map_location='cpu')

    def extend(self):
        file = self.root / 'extended.pth'
        cmd = ['extend', *self.inputs, '--min_samples', '2', '--bank', str(self.bank),
               '--add', '31', '5', '--out', str(file)]
        with patch.object(sys, 'argv', cmd), contextlib.redirect_stdout(io.StringIO()):
            extend.main()
        return torch.load(file, map_location='cpu')

    def test_heldout_values_never_affect_build_or_extension(self):
        before = self.build()
        full = self.extend()
        self.assertEqual(full['attribute_index'], [15, 20, 39, 31, 5])
        self.assertEqual(full['fit_split']['train_count'], 128)
        self.assertEqual(full['fit_split']['heldout_count'], 4)
        self.assertEqual(len(full['build_history']), 2)
        self.assertTrue(torch.equal(before['direction_units'], full['direction_units'][:3]))
        for t in (self.latents, self.binary, self.scores):
            t[128:] = float('nan')
        self.save_inputs()
        self.build()
        after = self.extend()
        for key in ('direction_units', 'layer_norms'):
            self.assertTrue(torch.isfinite(after[key]).all())
            self.assertTrue(torch.equal(after[key], full[key]))

    def test_compare_permuted_slots(self):
        bank = self.build()
        reverse = {k: bank[k].flip(1) for k in ('direction_units', 'layer_norms')}
        result = compare(bank, {**bank, **reverse})
        self.assertAlmostEqual(result[15]['mean_cosine'], 1., places=5)
        self.assertAlmostEqual(result[15]['mean_relative_norm_change'], 0.)

    def test_paths_aligned_and_filtered(self):
        w, b, c, paths, cross, _ = training_inputs(self.args)
        self.assertEqual(paths, self.paths[:128])
        for x, y in [(w, self.latents), (b, self.binary), (c, self.scores), (cross[15], self.scores[:, 15])]:
            self.assertTrue(torch.equal(x, y[:128]))

    def test_unverified_inputs_rejected(self):
        for invalid in (self.latents, dict(paths=self.paths[:-1], values=self.latents[:-1][1:]),
                        dict(paths=self.paths[1:], values=self.latents[1:]),
                        dict(paths=self.paths + ['0.png'], values=self.latents)):
            torch.save(invalid, self.args.latent_file)
            with self.assertRaises(ValueError):
                training_inputs(self.args)
        for row in ['0.png,1', '../alias.png,0', 'new.png,2', './0.png,1']:
            with self.index.open('a') as stream:
                stream.write(row + '\n')
            with self.assertRaises(ValueError):
                read_split(self.index)
            self.index.write_text(self.index.read_text().rsplit(row, 1)[0])

    def test_validation_selection(self):
        val = self.root / 'val.csv'
        val.write_text('path\n131.png\n128.png\n')
        self.assertEqual(validation_indices(self.index, val, 2), [3, 0])
        self.assertEqual(validation_indices(self.index, None, 3), [0, 1, 2])
        val.write_text('path\n0.png\n')
        with self.assertRaises(ValueError):
            validation_indices(self.index, val, 2)

    def test_resume_and_extension_provenance(self):
        bank = self.build()
        self.args.direction_bank_path = self.bank
        self.args.attribute_index = [15, 20, 39]
        self.args.allow_legacy_bank = False
        saved = self.root / 'save_models'
        sha = check_training_bank(self.args, None)
        self.assertEqual(sha, json.loads((self.root / 'bank_meta.json').read_text())['bank_sha256'])
        with self.assertRaises(ValueError):
            check_training_bank(self.args, saved)
        (self.root / 'config.json').write_text(json.dumps(dict(bank_sha256=sha, attribute_index=[15, 20, 39])))
        self.assertEqual(check_training_bank(self.args, saved), sha)
        self.index.write_text(self.index.read_text().replace('128.png,1', '128.png,0'))
        with self.assertRaises(ValueError):
            self.extend()
        with self.assertRaises(ValueError):
            check_training_bank(self.args, saved)
        del bank['fit_split']
        torch.save(bank, self.bank)
        with self.assertRaises(ValueError):
            self.extend()
        with self.assertRaises(ValueError):
            check_training_bank(self.args, None)
        self.args.allow_legacy_bank = True
        self.assertIsNone(check_training_bank(self.args, None))
