import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import train_b0 as b0


class TestNoBank(unittest.TestCase):
    def setUp(self):
        template = next((b0.ROOT/'configs/trained').glob('multi_v1_min*long.json'))
        self.cfg = json.loads(template.read_text())
        self.cfg.update(batch=8, img_size=256, target_direction_from_cond=True,
                        local_region_true_dilate=True, use_diffusion_guidance=False,
                        use_clip_prompt_loss=False, conditioner_input='recon',
                        target_src_from_recon=True, bank_reliability=True,
                        bank_prior_factors='15:0.75', allow_legacy_bank=True)

    def test_fresh_then_b0_only(self):
        first, second = b0.plan(self.cfg, 'b0')
        for _, args, cmd in (first, second):
            self.assertIsNone(args['direction_bank_path'])
            self.assertNotIn('--direction_bank_path', cmd)
            self.assertIsNone(args['bank_prior_factors'])
            for k in ('bank_reliability', 'bank_prior_weight', 'dir_gate_reg_weight',
                      'allow_legacy_bank', 'resume_direction_bank', 'resume_optimizer'):
                self.assertFalse(args[k])
            for k in ('seed', 'attribute_index', 'velocity_field', 'id_cond_scale', 'img_size',
                      'batch', 'target_direction_from_cond', 'local_region_true_dilate',
                      'use_diffusion_guidance', 'use_clip_prompt_loss'):
                self.assertEqual(args[k], self.cfg[k])
        self.assertIsNone(first[1]['resume_dir'])
        self.assertIsNone(first[1]['resume_step'])
        self.assertEqual(second[1]['resume_dir'], str(first[0]))
        self.assertEqual(second[1]['resume_step'], 50000)
        self.assertEqual(b0.end_step(first[1]), 50000)
        self.assertEqual(second[1]['max_steps'], 50000)
        self.assertEqual(b0.end_step(second[1]), 100000)

    def test_bank_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b0, 'ROOT', Path(tmp)):
            dest, args, _ = b0.plan(self.cfg, 'b0', 2, 2)[0]
            saved = dest/'save_models'
            saved.mkdir(parents=True)
            (dest/'config.json').write_text(json.dumps(args))
            for module in ('prior', 'conditioner', 'attr_scales', 'reg_loss_weights'):
                (saved/f'{module}-0000002').touch()
            b0.check_output(dest, args)
            (saved/'direction_bank-0000002').touch()
            with self.assertRaises(ValueError):
                b0.check_output(dest, args)
