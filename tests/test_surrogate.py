from pathlib import Path
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "Install requirements-surrogate.txt")
class SurrogateAccuracyTests(unittest.TestCase):
    def test_checkpoint_accuracy_on_unseen_volatility_grids(self):
        from snowball.surrogate import (DELTA_MAE_LIMIT, PRICE_MAE_LIMIT_BP, TEST_VOLS,
                                        TRAIN_VOLS, VALID_VOLS, NeuralPricer, load_surrogate)
        from train_surrogate import generate_split

        self.assertTrue(set(TEST_VOLS).isdisjoint(TRAIN_VOLS + VALID_VOLS))
        root = Path(__file__).resolve().parents[1]
        model = load_surrogate(root / "results/surrogate/model.pt")
        # Recompute labels with an independent seed. No pre-generated dataset is needed.
        old_threads = torch.get_num_threads()
        torch.set_num_threads(4)
        try:
            rows, truth = generate_split(TEST_VOLS, size=384, seed=20261207)
            price, delta = NeuralPricer(model).predict(rows)
        finally:
            torch.set_num_threads(old_threads)
        self.assertLess(float(np.abs(price - truth[:, 0]).mean() * 1e4), PRICE_MAE_LIMIT_BP)
        self.assertLess(float(np.abs(delta - truth[:, 1]).mean()), DELTA_MAE_LIMIT)


if __name__ == "__main__":
    unittest.main()
