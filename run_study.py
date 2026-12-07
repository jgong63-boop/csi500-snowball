"""Regenerate the tables and figures from bundled daily returns."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from snowball.benchmark import benchmark
from snowball.history import MULTIPLIER, backtest, load_closes, replay
from snowball.pricing import (Heston, Market, Terms, grid_delta, interpolate,
                              simulate, value_grid)

ROOT = Path(__file__).resolve().parent


def anchored_closes(data):
    raw = pd.read_csv(data)
    returns = raw["return"].to_numpy()
    date = pd.to_datetime(raw.date.astype(str), format="%Y%m%d")
    if (date.duplicated().any() or not date.is_monotonic_increasing
            or not np.isfinite(returns).all() or (returns <= -1).any()):
        raise ValueError("Expected ordered, unique dates with valid daily returns")
    relative = pd.Series(np.exp(np.log1p(returns).cumsum()), index=date, name="close")
    anchor = relative.at[pd.Timestamp("2024-01-22")]
    return relative / anchor * 4780.97


def stats(paths):
    pv = paths["pv"]
    return {"value": float(pv.mean()), "se": float(pv.std(ddof=1) / np.sqrt(len(pv))),
            "ko": float(paths["called"].mean()), "ever_ki": float(paths["breached"].mean()),
            "loss": float(paths["loss"].mean()),
            "fair_coupon": float((1 - paths["principal"].mean()) / paths["annuity"].mean())}


def carry_sensitivity(terms, market, normals, base, closes, fine_pde, fair_pde):
    observation = pd.Timestamp("2024-01-22")
    expiry = pd.Timestamp("2024-02-19")
    sessions = len(closes.loc[observation:expiry]) - 1
    if sessions != 14:
        raise ValueError("Expected 14 trading closes from after January 22 through February 19")
    partial = pd.read_csv(ROOT / "data/ic2402_partial.csv", parse_dates=["date"]).set_index("date")
    spot, futures = 4780.97, float(partial.at[observation, "close"])
    log_basis = np.log(futures / spot)
    front_yield = market.rate - log_basis * terms.year / sessions
    calendar_net_carry = log_basis * 365 / (expiry - observation).days
    records = [{
        "scenario": "Flat baseline", "front_days": 0, "front_effective_yield": market.dividend,
        "tail_effective_yield": market.dividend, "pde_value": fine_pde,
        "pde_par_coupon": fair_pde, "paired_difference": 0.0, "paired_se": 0.0, **stats(base),
    }]
    for label, tail_yield in (("IC2402 front window", market.dividend),
                              ("IC2402 front + 5% tail yield", 0.05),
                              ("IC2402 front + 10% tail yield", 0.10)):
        stressed = replace(market, front_dividend=front_yield, front_days=sessions, dividend=tail_yield)
        draws = simulate(terms, stressed, normals)
        paired = draws["pv"] - base["pv"]
        pde = float(interpolate(value_grid(terms, stressed, 200, 8), 1, 0))
        no_coupon = float(interpolate(value_grid(replace(terms, coupon=0), stressed, 200, 8), 1, 0))
        records.append({
            "scenario": label, "front_days": sessions, "front_effective_yield": front_yield,
            "tail_effective_yield": tail_yield, "pde_value": pde,
            "pde_par_coupon": (1 - no_coupon) * terms.coupon / (pde - no_coupon),
            "paired_difference": float(paired.mean()),
            "paired_se": float(paired.std(ddof=1) / np.sqrt(len(paired))),
            **stats(draws),
        })
    return pd.DataFrame(records), {
        "spot": spot, "futures": futures, "gap_points": futures - spot,
        "spot_pct_basis": futures / spot - 1, "calendar_net_carry": calendar_net_carry,
        "front_effective_yield": front_yield, "front_days": sessions, "expiry": str(expiry.date()),
    }


def figures(out, delta, cohorts, hedge):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#233442", "text.color": "#233442",
                         "axes.edgecolor": "#a6b5be", "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(8.4, 3.2), layout="constrained")
    for state, items in delta.groupby("state", sort=False):
        if state == "Before knock-in state":
            items = items.loc[items.spot_ratio > 0.8]
        ax.plot(items.spot_ratio, items.delta, label=state, lw=2)
    ax.axvline(0.8, color="#7a8792", lw=1, ls="--")
    ax.set(xlabel="Spot / issue level", ylabel="Delta per unit notional")
    ax.grid(axis="y")
    ax.legend(frameon=False)
    fig.savefig(out / "delta.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 3.1), layout="constrained")
    cohorts = cohorts.loc[cohorts.status != "censored"]
    colors = np.where(cohorts.principal_loss.astype(bool), "#b1493d", "#137a7f")
    ax.bar(cohorts.issue, 100 * cohorts["return"], width=21, color=colors)
    ax.axhline(0, color="#536675", lw=0.8)
    ax.set(xlabel="Issue cohort (month-end)", ylabel="Realized holding-period return (%)")
    ax.grid(axis="y")
    fig.savefig(out / "historical.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.4), sharex=True, layout="constrained")
    event = pd.Timestamp("2024-01-22")
    axes[0].plot(hedge.date, hedge.spot, lw=2, color="#233e5e")
    trade = hedge.trade_buy_positive
    axes[1].bar(hedge.date, trade, color=np.where(trade < 0, "#b1493d", "#137a7f"), width=0.75)
    axes[1].axhline(0, color="#536675", lw=0.8)
    for ax, label in zip(axes, ("CSI 500 level", "Contracts traded / CNY 1bn")):
        ax.axvline(event, color="#7a8792", lw=1, ls="--")
        ax.set_ylabel(label)
        ax.grid(axis="y")
    axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.savefig(out / "january.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=20240122)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--closes", type=Path, help="Use an alternate date,close CSI 500 CSV")
    parser.add_argument("--returns", type=Path, default=ROOT / "data/csi500_returns.csv",
                        help="Use a date,return CSI 500 CSV from download_data.py")
    parser.add_argument("--futures", type=Path, help="IC2402 CSV with date,close")
    parser.add_argument("--skip-cpp", action="store_true")
    args = parser.parse_args()
    if args.paths < 8000 or args.paths % 4:
        parser.error("--paths must be at least 8000 and divisible by four")
    if not args.closes and not args.returns.is_file():
        parser.error("Run python download_data.py to obtain local returns, or supply --closes/--returns.")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    terms, market = Terms(), Market()
    rng = np.random.default_rng(args.seed)
    normals = rng.standard_normal((terms.days, args.paths), dtype=np.float32)
    base = simulate(terms, market, normals)
    convergence = pd.DataFrame([{"paths": n, "value": base["pv"][:n].mean(),
                                 "se": base["pv"][:n].std(ddof=1) / np.sqrt(n)}
                                for n in (args.paths // 4, args.paths // 2, args.paths)])
    convergence.to_csv(out / "mc_convergence.csv", index=False)
    bump = 0.005
    plus = simulate(terms, market, normals, spot=1 + bump)["pv"]
    minus = simulate(terms, market, normals, spot=1 - bump)["pv"]
    delta_draws = (plus - minus) / (2 * bump)
    plus = simulate(terms, replace(market, vol=market.vol + bump), normals)["pv"]
    minus = simulate(terms, replace(market, vol=market.vol - bump), normals)["pv"]
    vega_draws = 0.01 * (plus - minus) / (2 * bump)

    n_heston = min(args.paths, 60_000)
    hnorm = normals[:, :n_heston]
    vnorm = rng.standard_normal(hnorm.shape, dtype=np.float32)
    model_rows = [{"model": "GBM", "mean_path_vol": market.vol, **stats(base)}]
    heston_values = {}
    for rho in (-0.70, 0.0):
        alt = simulate(terms, market, hnorm, heston=Heston(rho=rho), variance_normals=vnorm)
        heston_values[rho] = alt["pv"]
        difference = alt["pv"] - base["pv"][:n_heston]
        model_rows.append({"model": f"Heston rho={rho:.2f}", **stats(alt),
                           "paired_difference": difference.mean(), "mean_path_vol": alt["mean_path_vol"],
                           "paired_se": difference.std(ddof=1) / np.sqrt(n_heston)})
    skew_difference = heston_values[-0.70] - heston_values[0.0]
    mean_vol = model_rows[-1]["mean_path_vol"]
    matched_gbm = simulate(terms, replace(market, vol=mean_vol), hnorm)
    difference = matched_gbm["pv"] - base["pv"][:n_heston]
    model_rows.append({"model": "GBM at Heston mean vol", **stats(matched_gbm),
                       "mean_path_vol": mean_vol, "paired_difference": difference.mean(),
                       "paired_se": difference.std(ddof=1) / np.sqrt(n_heston)})
    pd.DataFrame(model_rows).to_csv(out / "model_comparison.csv", index=False)

    pde_rows = []
    for intervals in (50, 100, 200):
        grid = value_grid(terms, market, intervals, substeps=max(4, intervals // 25))
        pde_rows.append({"barrier_intervals": intervals, "value": float(interpolate(grid, 1, 0))})
    pd.DataFrame(pde_rows).to_csv(out / "pde_convergence.csv", index=False)
    no_coupon = float(interpolate(value_grid(replace(terms, coupon=0), market, 200, 8), 1, 0))
    pde_value = pde_rows[-1]["value"]
    fair_pde = (1 - no_coupon) / ((pde_value - no_coupon) / terms.coupon)

    spot = np.linspace(0.72, 0.88, 161)
    day = 252
    delta = pd.concat([
        pd.DataFrame({"spot_ratio": spot, "delta": grid_delta(grid, spot, day, knocked),
                      "state": label})
        for knocked, label in ((False, "Before knock-in state"), (True, "After knock-in state"))
    ])
    delta.to_csv(out / "delta_curve.csv", index=False)
    closes = load_closes(args.closes, 1500) if args.closes else anchored_closes(args.returns)
    carry, basis = carry_sensitivity(terms, market, normals, base, closes, pde_value, fair_pde)
    carry.to_csv(out / "carry_sensitivity.csv", index=False)
    cohorts = backtest(closes, terms)
    cohorts.to_csv(out / "historical_cohorts.csv", index=False)
    resolved = cohorts.query("status != 'censored'")
    history = {"issued": len(cohorts), "resolved": len(resolved),
               "ko": float((resolved.status == "called").mean()),
               "ever_ki": float(resolved.ever_ki.mean()),
               "loss": float(resolved.principal_loss.mean()),
               "mean_return": float(resolved["return"].mean())}
    grids = {ki: value_grid(replace(terms, ki=ki), market)
             for ki in (0.70, 0.75, 0.80, 0.85)}
    futures_path = args.futures or (ROOT / "data/ic2402.csv")
    futures = load_closes(futures_path) if args.futures or futures_path.is_file() else None
    hedge = replay(closes, terms, grids, futures)
    partial = pd.read_csv(ROOT / "data/ic2402_partial.csv", parse_dates=["date"]).set_index("date")
    matched = hedge.set_index("date")[["spot", "long_contracts", "futures_pnl"]]
    matched = matched.join(partial.rename(columns={"close": "ic2402_close"}))
    matched["basis_points"] = matched.ic2402_close - matched.spot
    matched["ic2402_pnl_on_consecutive_quotes"] = (
        matched.long_contracts.shift() * MULTIPLIER * matched.ic2402_close.diff())
    matched.to_csv(out / "ic2402_quote_check.csv")
    hedge.to_csv(out / "january_hedge.csv", index=False)
    alternative = replay(closes, terms, grids, futures,
                         ((0.70, 0.20), (0.75, 0.30), (0.80, 0.30), (0.85, 0.20)))
    alternative.to_csv(out / "january_alternative_mix.csv", index=False)
    stress = hedge[["date", "down_1pct_incremental_sell"]].copy()
    for bn in (60, 115, 170):
        stress[f"sell_at_{bn}bn"] = stress.down_1pct_incremental_sell * bn
    stress.to_csv(out / "january_stress.csv", index=False)
    event = hedge.loc[hedge.date == "2024-01-22"].iloc[0]
    before = hedge.loc[hedge.date == "2024-01-19"].iloc[0]
    alternate_event = alternative.loc[alternative.date == "2024-01-22"].iloc[0]
    quote_check = matched.loc["2024-01-23"]
    cpp = None if args.skip_cpp else benchmark(terms, market, normals[:, :20_000])
    legacy_extra_annuity = float(base["recovery"].mean() * terms.days / terms.year *
                                 np.exp(-market.rate * terms.days / terms.year))
    results = {
        "legacy_payoff_mc": {"value": float(base["pv"].mean() + terms.coupon * legacy_extra_annuity),
                             "fair_coupon": float((1 - base["principal"].mean()) /
                                                  (base["annuity"].mean() + legacy_extra_annuity)),
                             "affected_path_fraction": float(base["recovery"].mean())},
        "heston_rho_effect": {"paired_difference": float(skew_difference.mean()),
                              "paired_se": float(skew_difference.std(ddof=1) / np.sqrt(n_heston))},
        "basis": basis,
        "paths": args.paths, "seed": args.seed, "heston_paths": n_heston,
        "gbm": stats(base), "pde": pde_rows[-1], "pde_fair_coupon": fair_pde,
        "pde_pv_coupon_20": no_coupon + (pde_value - no_coupon) * 0.20 / terms.coupon,
        "delta": float(delta_draws.mean()), "delta_se": float(delta_draws.std(ddof=1) / np.sqrt(args.paths)),
        "vega_per_vol_point": float(vega_draws.mean()),
        "vega_se": float(vega_draws.std(ddof=1) / np.sqrt(args.paths)),
        "history": history, "cpp": cpp,
        "january": {"source": event.futures_source, "event_close": event.spot,
                    "event_return": event.spot / before.spot - 1,
                    "event_trade": event.trade_buy_positive, "event_new_ki": event.new_knockin_cny,
                    "event_stress": event.down_1pct_incremental_sell,
                    "pre_event_stress": before.down_1pct_incremental_sell,
                    "futures_pnl": hedge.futures_pnl.sum(), "hedged_pnl": hedge.hedged_issuer_pnl.sum(),
                    "unhedged_pnl": hedge.unhedged_issuer_pnl.sum(),
                    "initial_buckets": int(event.initial_live_buckets),
                    "alternate_mix_event_trade": alternate_event.trade_buy_positive,
                    "alternate_mix_event_stress": alternate_event.down_1pct_incremental_sell,
                    "quote_coverage": int(matched.ic2402_close.count()),
                    "jan23_real_quote_futures_pnl": quote_check.ic2402_pnl_on_consecutive_quotes,
                    "jan23_proxy_futures_pnl": quote_check.futures_pnl if futures is None else float(
                        hedge.loc[hedge.date == "2024-01-22", "long_contracts"].iloc[0] * MULTIPLIER *
                        (matched.loc["2024-01-23", "spot"] - matched.loc["2024-01-22", "spot"]))},
    }
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    figures(out, delta, cohorts, hedge)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
