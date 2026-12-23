import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from models.layer_gate import attach_gate, check_gate_state, gate_delta, prepare_gate
from scripts import train_b0, train_g1


class TestGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.w = torch.randn(3, 18, 512)
        self.src = torch.rand(3, 5)
        self.tgt = self.src.clone()
        self.tgt[:, 1] = 1 - self.src[:, 1]

    def test_baseline_and_checkpoint_guards(self):
        prior = nn.Linear(3, 3).eval()
        d = torch.randn_like(self.w)
        self.assertIs(gate_delta(prior, self.w, d, self.src, self.tgt)[0], d)
        state = torch.get_rng_state()
        attach_gate(prior, 5)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(prior.layer_gate.training)
        out, gains = gate_delta(prior, self.w, d, self.src, self.tgt)
        self.assertEqual(gains.shape, (3, 18, 1))
        torch.testing.assert_close(out, d * .95)
        state = prior.state_dict()
        for expected, bank in [(False, None), (True, 'bank.pth')]:
            with self.assertRaises(ValueError):
                prepare_gate(nn.Linear(3, 3), state, 5, expected, bank)
        with self.assertRaises(ValueError):
            check_gate_state(nn.Linear(3, 3), state)
        with self.assertRaises(ValueError):
            check_gate_state(prior, {})
        del state['layer_gate.head.bias']
        with self.assertRaises(ValueError):
            prepare_gate(nn.Linear(3, 3), state, 5)

    def test_real_dof_forward_reverse_backward_reload(self):
        from models.flows.flow import cnf, configure_inference

        def build():
            return cnf(512, '16', 7, 1, velocity_field='dof', attr_context_dim=5,
                       train_T=False, solver='euler')

        prior = build()
        attach_gate(prior, 5)
        optim = torch.optim.Adam(prior.parameters(), lr=1e-3)
        identity = torch.randn(3, 2, requires_grad=True)
        pad = torch.zeros(3, 18, 1)

        def edit(model):
            z, _ = model(self.w, torch.cat([identity, self.src], 1), pad)
            w2, _ = model(z, torch.cat([identity.detach(), self.tgt], 1), pad, reverse=True)
            return gate_delta(model, self.w, w2 - self.w, self.src, self.tgt)

        for i in range(2):
            optim.zero_grad()
            delta, weights = edit(prior)
            delta.square().mean().backward()
            self.assertGreater(prior.layer_gate.head.weight.grad.norm().item(), 0)
            self.assertGreater(identity.grad.norm().item(), 0)
            if i:
                for p in prior.layer_gate.parameters():
                    self.assertGreater(p.grad.norm().item(), 0)
                self.assertGreater(weights.std(0).mean().item(), 0)
                self.assertGreater(weights.std(1).mean().item(), 0)
            optim.step()
        restored = build().eval()
        prepare_gate(restored, prior.state_dict(), 5)
        restored.load_state_dict(prior.state_dict())
        with torch.no_grad():
            for model in (prior.eval(), restored):
                configure_inference(model, solver='euler', steps=2, skip_divergence=True)
            self.assertTrue(torch.equal(edit(prior)[0], edit(restored)[0]))

    def test_launcher_and_gate_verification(self):
        ref = next((train_b0.ROOT/'configs/trained').glob('multi_v1_min*long.json'))
        cfg = json.loads(ref.read_text())
        cfg.update(attribute_index=train_g1.ATTRS, bank_prior_factors='15:0.75')
        with tempfile.TemporaryDirectory() as tmp, patch.object(train_b0, 'ROOT', Path(tmp)):
            baseline = train_b0.plan(cfg, 'b0')
            stages = train_g1.g1_plan(baseline[-1][1], 'g1')
            for (dest, args, cmd), (_, old, _) in zip(stages, baseline):
                self.assertEqual(set(k for k in args if args[k] != old[k])
                                 - {'run_name', 'resume_dir', 'wandb_mode'}, {'adaptive_layer_gate'})
                self.assertIn('--adaptive_layer_gate', cmd)
                self.assertIsNone(args['direction_bank_path'])
            self.assertIsNone(stages[0][1]['resume_dir'])
            self.assertEqual(stages[1][1]['resume_dir'], str(stages[0][0]))
            self.assertEqual(train_b0.end_step(args), 100000)
            dest, args, _ = train_g1.g1_plan(cfg, 'quick', True)[0]
            args['use_ema'] = True
            dest.mkdir(parents=True)
            (dest/'config.json').write_text(json.dumps(args))
            model = nn.Linear(2, 2)
            attach_gate(model, 5)
            for learned in (False, True):
                if learned:
                    nn.init.ones_(model.layer_gate.head.weight)
                for folder in ('save_models', 'save_models_ema'):
                    (dest/folder).mkdir(exist_ok=True)
                    for key in ('prior', 'conditioner', 'attr_scales', 'reg_loss_weights'):
                        torch.save(model.state_dict(), dest/folder/f"{key}-{args['max_steps']:07d}")
                if learned:
                    train_g1.verify(dest, args)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'did not learn'):
                        train_g1.verify(dest, args)
