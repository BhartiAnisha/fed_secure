"""Dataset-free checks of the privacy and audit building blocks."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mc_fed_unlearning as mc  # noqa: E402


class SecureSumTest(unittest.TestCase):
    def test_masks_cancel_in_the_sum(self):
        rng = np.random.default_rng(0)
        msgs = [rng.normal(size=6) for _ in range(5)]
        total = mc.secure_sum(msgs, np.random.default_rng(1))
        np.testing.assert_allclose(total, sum(msgs), atol=1e-9)


class AuditLedgerTest(unittest.TestCase):
    def test_valid_chain_then_tamper_detected(self):
        ledger = mc.AuditLedger()
        for i in range(3):
            ledger.add(f"req-{i}", str(i), "iot", "v1->v2", dict(acc_before=0.8, acc_after=0.9, model_hash="x"))
        self.assertTrue(ledger.verify())
        ledger.chain[1]["info"]["acc_after"] = -1.0
        self.assertFalse(ledger.verify())


if __name__ == "__main__":
    unittest.main()
