"""Run the numerical reference checks with a CPU-only PyTorch installation."""

import unittest
from importlib.util import find_spec

from DCA_Cache.general.core import DefectGate

if find_spec("torch"):
    import torch
    from DCA_Cache.general.full_cache_affine import prepare_cache


@unittest.skipUnless(find_spec("torch"), "install PyTorch to test the CPU reference")
class CacheTests(unittest.TestCase):
    def test_refresh_boundary(self):
        gate = DefectGate(0.5)
        x = torch.ones(64)
        for prediction, forced, refresh in [
            (x, False, False),
            (x, True, True),
            (x * 0.5, False, True),
            (-x, False, True),
        ]:
            decision, signal = gate.decide(x, prediction, 1, 5, forced)
            self.assertEqual(decision, refresh)
            self.assertEqual(signal["fired"], refresh and not forced)

    def test_constant_error_and_ownership(self):
        old = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        before = old.clone()
        current = old + 2
        meta, _, (beta, bias) = prepare_cache(old, current, return_fit=True)
        self.assertEqual(meta["rows"], 6)
        torch.testing.assert_close(beta, torch.zeros_like(beta))
        torch.testing.assert_close(bias, torch.full_like(bias, 2))
        torch.testing.assert_close(current, before + 3.5)
        torch.testing.assert_close(old, before)

    def test_ridge_fit(self):
        old = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
        current = old * 2
        prepare_cache(old, current, strength=0.5, ridge=1)
        torch.testing.assert_close(current, old * 2.5)

    def test_zero_variance(self):
        old = torch.zeros(8, 4)
        current = torch.ones_like(old)
        prepare_cache(old, current, strength=0)
        torch.testing.assert_close(current, torch.ones_like(old))
