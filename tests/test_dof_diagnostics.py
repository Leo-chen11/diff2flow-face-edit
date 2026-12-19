import unittest

import torch

from common.dof_diagnostics import PROBES, decode_metrics, install_probe, probe_identity
from models.flows.odefunc import LAGDOFODEnet


class DofTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.net = LAGDOFODEnet((8,), (4,), 5, layer_type='concatsquash',
                                mode='dof', num_layers=2, attr_context_dim=2).eval()
        self.x = torch.randn(3, 2, 4)
        self.c = torch.randn(3, 6)

    def test_id(self):
        h = self.c[:, 1:4]
        self.assertTrue(torch.equal(probe_identity(h, 'shuffle_id'), h[[2, 0, 1]]))
        self.assertEqual(probe_identity(h, 'zero_id').count_nonzero(), 0)
        with self.assertRaises(ValueError):
            probe_identity(h[:1], 'shuffle_id')

    def test_branches(self):
        original = self.net(self.c, self.x)
        a, b = self.net._last_v_attr, self.net._last_v_base
        for probe in PROBES:
            handles = install_probe(self.net, probe)
            expected = {'attr_off': b, 'attr_half': b + 0.5*a,
                        'base_off': a, 'base_half': a + 0.5*b}.get(probe, original)
            torch.testing.assert_close(self.net(self.c, self.x), expected)
            for handle in handles:
                handle.remove()
            torch.testing.assert_close(self.net(self.c, self.x), original)

    @torch.no_grad()
    def test_edit_requires_attribute_branch(self):
        from models.flows.flow import build_model, configure_inference
        flow = build_model(4, (8,), 5, 1, True, velocity_field='dof', num_layers=2,
                           attr_context_dim=2, train_T=False, use_adjoint=False).eval()
        configure_inference(flow, solver='rk4', steps=8, skip_divergence=True)
        source = self.c[:, 1:]
        target = source.clone()
        target[:, -1] += 1.

        def edit(c):
            return flow(flow(self.x, source), c, reverse=True)

        self.assertGreater((edit(target) - edit(source)).norm().item(), 1e-4)
        install_probe(flow, 'attr_off')
        torch.testing.assert_close(edit(target), edit(source))

    def test_reverse_path(self):
        times = []
        self.net.register_forward_pre_hook(lambda m, args: times.append(args[0][0, 0].item()))
        target = self.c[:, 1:]
        source = target.clone()
        source[:, -1] += 1.
        metrics = decode_metrics(self.net, self.x.repeat(3, 1, 1, 1), source, target, 2.)
        self.assertEqual(times, [2.] * 3 + [1.] * 3 + [0.] * 3)
        self.assertEqual(metrics['base_sensitivity_attr'].count_nonzero(), 0)
        for key in ('attr_sensitivity_attr', 'attr_sensitivity_id', 'base_sensitivity_id'):
            self.assertTrue((metrics[key] > 0).all())
        self.assertTrue((metrics['attr_fraction'] <= 1).all())
