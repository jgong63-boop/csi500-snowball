"""Historical issuance cohorts and a close-to-close issuer hedge replay."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .pricing import grid_delta, interpolate, observe_path, terminal

MULTIPLIER = 200


def load_closes(path, minimum=1):
    frame = pd.read_csv(path, parse_dates=["date"])
    series = frame.set_index("date")["close"].astype(float).sort_index()
    if (len(series) < minimum or series.index.has_duplicates or series.index.hasnans
            or not np.isfinite(series).all() or not (series > 0).all()):
        raise ValueError(f"Invalid closing-price series: {path}")
    return series


def backtest(closes, terms):
    issued = closes.loc["2019":"2023"].groupby(lambda d: d.to_period("M")).tail(1)
    rows = []
    for date, s0 in issued.items():
        path = closes.loc[date:] / s0
        complete = len(path) > terms.days
        # A call observed before the data end is a fully resolved contract.
        candidates = [i for i, spot in enumerate(path.iloc[:terms.days + 1])
                      if i and terms.calls(i) and spot >= terms.ko]
        if not complete and not candidates:
            rows.append({"issue": date, "status": "censored"})
            continue
        evaluation_path = path.to_numpy()
        if not complete:
            evaluation_path = np.pad(evaluation_path, (0, terms.days + 1 - len(path)), constant_values=np.nan)
        days, breached, called, payout = observe_path(evaluation_path, terms)
        rows.append({"issue": date, "exit": path.index[days], "days": days,
                     "status": "called" if called else "matured", "ever_ki": breached,
                     "principal_loss": payout < 1, "return": payout - 1})
    return pd.DataFrame(rows)


def pde_pricer(grids):
    def price(spots, days, states, barriers):
        values, deltas = [], []
        for spot, day, knocked, barrier in zip(spots, days, states, barriers):
            grid = grids[barrier]
            values.append(interpolate(grid, spot, day, knocked))
            deltas.append(grid_delta(grid, spot, day, knocked))
        return np.array(values), np.array(deltas)
    return price


def replay(closes, terms, grids=None, futures=None,
           barrier_weights=((0.75, 0.25), (0.80, 0.50), (0.85, 0.25)), *, pricer=None):
    """Equal notional issued per cohort, reweighted to CNY 1bn live on Dec 29.

    Historical closes set the path and determine barrier states. If the actual
    fixed IC2402 quote series is absent, a unit-beta spot proxy is used for P&L.
    """
    if (grids is None) == (pricer is None):
        raise ValueError("Supply exactly one of grids or a batched pricer")
    price = pde_pricer(grids) if grids is not None else pricer

    replay_dates = closes.loc["2023-12-29":"2024-01-31"].index
    if len(replay_dates) < 22 or replay_dates[0] != pd.Timestamp("2023-12-29"):
        raise ValueError("Replay requires the December 29 anchor and all January closes")
    issued = closes.loc["2022":"2023"].groupby(lambda d: d.to_period("M")).tail(1)
    cohorts = []
    for issue, s0 in issued.items():
        path = closes.loc[issue:replay_dates[0]] / s0
        for ki, weight in barrier_weights:
            deal = replace(terms, ki=ki)
            prior = list(path.iloc[1:].items())
            if len(prior) >= deal.days or any(deal.calls(n) and x >= deal.ko
                                               for n, (_, x) in enumerate(prior, 1)):
                continue
            breach = any(x <= ki for _, x in prior)
            cohorts.append((issue, s0, deal, weight, breach))
    weight_total = sum(row[3] for row in cohorts)
    if not weight_total:
        raise ValueError("No live cohorts at replay anchor")
    initial_count = len(cohorts)
    active = [(issue, s0, deal, weight / weight_total * 1e9, breach)
              for issue, s0, deal, weight, breach in cohorts]
    futures_source = "spot_proxy" if futures is None else "IC2402_close"
    future = closes if futures is None else futures.reindex(replay_dates)
    if future.loc[replay_dates].isna().any():
        raise ValueError("Missing IC2402 closes in replay window")
    rows = []
    position, previous_liability, previous_index = 0, np.nan, None
    lookup = {date: i for i, date in enumerate(closes.index)}

    def close_book(book, date_index, spot):
        paid, newly_ki = 0.0, 0.0
        survivors, inputs, notionals, hedge_scales = [], [], [], []
        for issue, s0, deal, n, prior_ki in book:
            day = date_index - lookup[issue]
            x = spot / s0
            current_ki = prior_ki or (day > 0 and x <= deal.ki)
            if current_ki and not prior_ki:
                newly_ki += n
            if day == deal.days or (deal.calls(day) and x >= deal.ko):
                cash = (1 + deal.coupon * day / deal.year if deal.calls(day) and x >= deal.ko
                        else float(terminal(x, current_ki, deal)))
                paid += n * cash
                continue
            inputs.append((x, day, current_ki, deal.ki))
            notionals.append(n)
            hedge_scales.append(n / (s0 * MULTIPLIER))
            survivors.append((issue, s0, deal, n, current_ki))
        if not inputs:
            return 0.0, 0.0, paid, newly_ki, survivors
        spots, days, states, barriers = zip(*inputs)
        values, deltas = price(spots, days, states, barriers)
        return np.dot(deltas, hedge_scales), np.dot(values, notionals), paid, newly_ki, survivors

    for date in replay_dates:
        idx, spot, quote = lookup[date], closes.at[date], future.at[date]
        target, liability, paid, new_ki, active = close_book(active, idx, spot)
        if previous_index is None:
            futures_pnl, unhedged_pnl, trade = np.nan, np.nan, np.nan
        else:
            futures_pnl = position * MULTIPLIER * (quote - previous_index)
            unhedged_pnl = previous_liability - liability - paid
            trade = target - position
        # Same next observation day, flat-close counterfactual isolates a 1% shock.
        flat = close_book(active, idx + 1, spot)[0]
        down = close_book(active, idx + 1, 0.99 * spot)[0]
        rows.append({"date": date, "spot": spot, "futures_close": quote, "futures_source": futures_source,
                     "long_contracts": target, "trade_buy_positive": trade,
                     "new_knockin_cny": new_ki, "live_notional_cny": sum(row[3] for row in active),
                     "futures_pnl": futures_pnl, "unhedged_issuer_pnl": unhedged_pnl,
                     "hedged_issuer_pnl": unhedged_pnl + futures_pnl,
                     "down_1pct_incremental_sell": flat - down,
                     "initial_live_buckets": initial_count})
        position, previous_liability, previous_index = target, liability, quote
    return pd.DataFrame(rows)
