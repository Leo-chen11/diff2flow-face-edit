"""CPU regression tests for the two passes and mask coverage of sota13."""

import unittest

import torch

from sota13 import TorchReplay, summarize_scores


class SweepTests(unittest.TestCase):
    def test_replay_chosen_strengths(self):
        # The second pass skips scales and does additional work between edits.
        replay = TorchReplay()
        device = torch.device("cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            probes = {}
            for batch in [(500, 501), (502, 503)]:
                for strength in [-0.25, 0, 0.5, 1]:
                    key = (batch, 5, strength)
                    replay.sync(False, device, key)
                    probes[key] = torch.randn(2, 18, 512)
            for key in list(probes)[1::3]:
                torch.randn(15)
                replay.sync(True, device, key)
                self.assertTrue(torch.equal(probes[key], torch.randn(2, 18, 512)))

    def test_mask_support_is_per_metric(self):
        result = summarize_scores(
            [[100, 0.5, 75, 90, 0.25, 23, 0], [0, 1, 100, 60, 0.5, 33, 100]],
            [[100, 101], [101, 0]],
            [[750], [554]],
        )
        self.assertEqual(result["metrics"], [50, 0.75, 87.5, 60, 0.375, 23, 50])
        self.assertEqual(result["valid_counts"], [2, 2, 2, 1, 2, 1, 2])
        self.assertEqual(result["mask_exclusions"], [["RP %", 750, 100], ["BG-PSNR", 554, 0]])

    def test_no_support_and_numerical_failure_are_distinct(self):
        row = [100, 1, 100, 0, 0, 0, 100]
        result = summarize_scores([row], [[0, 0]], [[581]])
        self.assertEqual(result["metrics"], [100, 1, 100, None, 0, None, 100])
        for i in range(len(row)):
            broken = row.copy()
            broken[i] = float("nan")
            with self.assertRaises(ValueError):
                summarize_scores([broken], [[0, 0]], [[581]])


if __name__ == "__main__":
    unittest.main()
