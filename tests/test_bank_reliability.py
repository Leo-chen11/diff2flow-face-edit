import unittest

import torch

from common.bank_reliability import measure_bank, reliability_scores
from models.direction_bank import AttributeDirectionBank


class ReliabilityTest(unittest.TestCase):
    def test_add_remove_consensus_and_preservation(self):
        before = torch.tensor([[[.2, .4], [.5, .8], [.2, .4]]]).repeat(2, 1, 1)
        after = torch.tensor([[[1., .4], [.5, .0], [.8, .6]],
                              [[.6, .4], [.5, .4], [.1, .6]]], requires_grad=True)
        scores = reliability_scores(before, after, torch.tensor([1., .8, 1.]), torch.tensor([0, 1, 0]),
                                    torch.tensor([1., -1., 1.]))
        torch.testing.assert_close(scores['target'], torch.tensor([.5, .5, 0.]))
        torch.testing.assert_close(scores['preserve'], torch.tensor([1., 1., .8]))
        torch.testing.assert_close(scores['reliability'], torch.tensor([.5, .4, 0.]))
        self.assertFalse(scores['reliability'].requires_grad)

    def test_render_uses_only_bank_delta(self):
        class ID:
            def extract_features(self, x):
                return x.flatten(1)
        def teacher(x):
            return (x.mean((2, 3)),)
        def render(ws, **kwargs):
            return (ws[0],)
        w = torch.full((2, 3, 4, 4), .1)
        d = torch.zeros_like(w, requires_grad=True)
        with torch.no_grad():
            d[0, 2] = .5
        scores = measure_bank(render, ID(), [teacher], w, w, d, [2, 0],
                              torch.zeros(2, dtype=torch.long), torch.ones(2), 'area')
        self.assertGreater(scores['reliability'][0], 0)
        self.assertEqual(scores['reliability'][1], 0)
        self.assertFalse(scores['reliability'].requires_grad)

    def test_weighting_gradients_and_default(self):
        bank = AttributeDirectionBank(num_attrs=1, num_layers=1, latent_dim=2)
        flow = torch.tensor([[[1., 0.]], [[1., 0.]], [[1., 0.]]], requires_grad=True)
        bank._last_dir_delta = torch.tensor([[[0., 1.]], [[0., 1.]], [[0., 0.]]], requires_grad=True)
        self.assertEqual(bank.prior_loss(flow).item(), .5)
        weights = torch.tensor([0., .5, 1.], requires_grad=True)
        loss = bank.prior_loss(flow, reliability=weights)
        self.assertEqual(loss.item(), .125)
        loss.backward()
        self.assertIsNone(weights.grad)
        self.assertIsNone(bank._last_dir_delta.grad)
        self.assertEqual(flow.grad[0].norm(), 0)
        self.assertGreater(flow.grad[1].norm(), 0)
        self.assertEqual(flow.grad[2].norm(), 0)
        with self.assertRaises(ValueError):
            bank.prior_loss(flow, reliability=weights[:, None])
