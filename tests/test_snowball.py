from dataclasses import replace
from pathlib import Path
import os
import shutil
import unittest

import numpy as np
import pandas as pd

from run_study import anchored_closes
from snowball.benchmark import benchmark
from snowball.history import backtest, replay
from snowball.pricing import Market, Terms, interpolate, observe_path, simulate, value_grid


class ContractTests(unittest.TestCase):
    terms = Terms(days=6, first_call=3, call_every=3, year=6)

    def test_early_spike_ignored_then_knock_in_and_autocall(self):
        t = self.terms
        self.assertEqual(observe_path([1, 1.04, .8, 1.03, 1, 1, 1], t),
                         (3, True, True, 1 + t.coupon / 2))

    def test_protection_and_loss(self):
        t = self.terms
        self.assertEqual(observe_path([1, .9, .81, .95, .9, .85, .84], t)[3], 1.15)
        self.assertEqual(observe_path([1, .9, .8, .95, .9, .85, .84], t)[3], .84)
        for final, payout in ((1.00, 1.0), (1.02, 1.0), (1.03, 1.15)):
            with self.subTest(final=final):
                self.assertEqual(observe_path([1, .9, .8, .95, .9, .85, final], t)[3], payout)

    def test_monte_carlo_and_cpp_ki_recovery_below_call(self):
        t = self.terms
        m = Market(rate=0, dividend=0)
        target = np.array([1.0, .90, .79, .98, 1, 1, 1.02])
        shocks = ((np.diff(np.log(target)) + .5 * m.vol**2 / t.year)
                  * np.sqrt(t.year) / m.vol)[:, None]
        draws = simulate(t, m, shocks)
        np.testing.assert_allclose(draws["pv"], [1.0])
        self.assertTrue(draws["recovery"][0])
        self.assertFalse(draws["called"][0])
        if shutil.which(os.environ.get("CXX", "c++")):
            self.assertLess(benchmark(t, m, shocks)["max_path_error"], 1e-10)

    def test_front_carry_pde_matches_mc_and_term_forward(self):
        t = self.terms
        m = Market(front_days=2, front_dividend=.27)
        self.assertAlmostEqual(m.integrated_dividend(0, 6, t.year),
                               (.27 * 2 + .02 * 4) / t.year)
        self.assertAlmostEqual(m.integrated_dividend(2.5, 6, t.year), .02 * 3.5 / t.year)
        grid = value_grid(t, m, 100, 6)
        z = np.random.default_rng(72).normal(size=(t.days, 70000))
        pv = simulate(t, m, z)["pv"]
        self.assertLess(abs(pv.mean() - interpolate(grid, 1, 0)),
                        4 * pv.std(ddof=1) / np.sqrt(len(pv)))

    def test_paired_monte_carlo_matches_independent_payoffs(self):
        t = self.terms
        m = Market()
        z = np.random.default_rng(10).normal(size=(t.days, 500))
        all_paths = np.exp(np.vstack([np.zeros(z.shape[1]), np.cumsum(
            (m.rate - m.dividend - m.vol**2 / 2) / t.year + m.vol / np.sqrt(t.year) * z, axis=0)]))
        expected = []
        for path in all_paths.T:
            day, _, _, redemption = observe_path(path, t)
            expected.append(redemption * np.exp(-m.rate * day / t.year))
        np.testing.assert_allclose(simulate(t, m, z)["pv"], expected, atol=1e-12)

    def test_fair_coupon_is_linear(self):
        z = np.random.default_rng(1).normal(size=(self.terms.days, 1000))
        draws = simulate(self.terms, Market(), z)
        coupon = (1 - draws["principal"].mean()) / draws["annuity"].mean()
        repriced = simulate(replace(self.terms, coupon=coupon), Market(), z)["pv"]
        self.assertAlmostEqual(repriced.mean(), 1)

    def test_pde_matches_mc_for_both_states(self):
        m = Market()
        grid = value_grid(self.terms, m, barrier_intervals=65)
        z = np.random.default_rng(3).normal(size=(self.terms.days, 60000))
        for knocked in (False, True):
            pv = simulate(self.terms, m, z, knocked=knocked)["pv"]
            self.assertLess(abs(pv.mean() - interpolate(grid, 1, 0, knocked)),
                            4 * pv.std(ddof=1) / np.sqrt(len(pv)))

    def test_degenerate_heston_matches_gbm(self):
        from snowball.pricing import Heston
        rng = np.random.default_rng(18)
        z, w = rng.normal(size=(2, self.terms.days, 250))
        a = simulate(self.terms, Market(), z)["pv"]
        b = simulate(self.terms, Market(), z, heston=Heston(vol_of_vol=0),
                     variance_normals=w)["pv"]
        np.testing.assert_allclose(a, b, atol=1e-12)


@unittest.skipUnless(Path("data/csi500_returns.csv").is_file(), "Run download_data.py for market-history tests")
class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.closes = anchored_closes("data/csi500_returns.csv")

    def test_anchor_and_cohorts(self):
        self.assertAlmostEqual(self.closes.loc["2024-01-22"], 4780.97)
        self.assertAlmostEqual(self.closes.loc["2024-01-22"] / self.closes.loc["2024-01-19"] - 1,
                               -.0473, places=4)
        rows = backtest(self.closes, Terms())
        self.assertEqual(len(rows), 60)
        self.assertNotIn("censored", set(rows.status))

    def test_hedge_uses_previous_position(self):
        t = Terms()
        grids = {ki: value_grid(replace(t, ki=ki), Market(), barrier_intervals=25, substeps=3)
                 for ki in (.75, .80, .85)}
        rows = replay(self.closes, t, grids)
        self.assertEqual(len(rows), 23)
        previous, next_day = rows.iloc[0], rows.iloc[1]
        self.assertAlmostEqual(previous.live_notional_cny, 1e9, places=4)
        self.assertAlmostEqual(next_day.futures_pnl, previous.long_contracts * 200 *
                               (next_day.spot - previous.spot))
        self.assertAlmostEqual(next_day.hedged_issuer_pnl,
                               next_day.futures_pnl + next_day.unhedged_issuer_pnl)
        self.assertEqual(previous.date, pd.Timestamp("2023-12-29"))


if __name__ == "__main__":
    unittest.main()
