"""Held-out errors, same-workload speed, and a January hedge replay."""
import argparse
import hashlib
import platform
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from run_study import anchored_closes
from snowball.history import replay
from snowball.pricing import Market, Terms, value_grid
from snowball.surrogate import (DELTA_MAE_LIMIT, PRICE_MAE_LIMIT_BP, TEST_VOLS,
                                NeuralPricer, load_surrogate)
from train_surrogate import DEFAULT, ROOT, generate_split, grid_labels


def metrics(x, predicted, truth):
    s, day, knocked, sig, _, ki = x.T
    terms = Terms()
    calls = np.array([i for i in range(1, terms.days + 1) if terms.calls(i)])
    distance = np.abs(day[:, None] - calls).min(axis=1)
    near_ki = np.abs(s - ki) <= .025
    near_ko = np.abs(s - terms.ko) <= .025
    near_day = distance <= 1
    live = ~(((knocked == 0) & (s <= ki) & (day > 0)) |
             ((s >= terms.ko) & np.isin(day, calls)))
    masks = {
        "overall": np.ones(len(x), bool),
        "live states": live,
        "away from barriers and KO days": ~(near_ki | near_ko | near_day),
        "KI +/- 2.5 points": near_ki,
        "KI +/- 2.5 points, unknocked": near_ki & (knocked == 0),
        "spot 0.80 to 0.85": (s >= .80) & (s <= .85),
        "KO +/- 2.5 points": near_ko,
        "one close before KO": np.isin(day + 1, calls),
        "KO close and next close": np.isin(day, calls) | np.isin(day - 1, calls),
        "KO vicinity and within one day": near_ko & near_day,
    }
    masks.update({f"held-out vol {vol:.0%}": np.isclose(sig, vol) for vol in TEST_VOLS})
    error = np.abs(predicted - truth)
    error[:, 0] *= 1e4
    return pd.DataFrame([
        {"region": label, "n": int(mask.sum()), "price_mae_bp": error[mask, 0].mean(),
         "price_p95_bp": np.quantile(error[mask, 0], .95), "price_max_bp": error[mask, 0].max(),
         "delta_mae": error[mask, 1].mean(), "delta_p95": np.quantile(error[mask, 1], .95),
         "delta_max": error[mask, 1].max()}
        for label, mask in masks.items() if mask.any()
    ])


def benchmark(pricer, x):
    # Rounded discrete tuples preserve their exact values as dictionary keys.
    combos, groups = np.unique(x[:, 3:], axis=0, return_inverse=True)
    rows = [np.flatnonzero(groups == i) for i in range(len(combos))]

    def prepare():
        return [value_grid(replace(Terms(), ki=float(ki)), Market(vol=float(vol), dividend=float(q)))
                for vol, q, ki in combos]

    def query(grids):
        out = np.empty((len(x), 2), dtype=np.float32)
        for grid, ids in zip(grids, rows):
            out[ids] = grid_labels(grid, x[ids])
        return out

    first = perf_counter()
    grids = prepare()
    build = perf_counter() - first
    query(grids)
    pricer.predict(x)

    def timings(action, count):
        values = []
        for _ in range(count):
            start = perf_counter()
            action()
            values.append(perf_counter() - start)
        return median(values)

    cold_pde = timings(lambda: query(prepare()), 3)
    warm_pde = timings(lambda: query(grids), 5)
    neural = timings(lambda: pricer.predict(x), 5)
    return {"requests": len(x), "market_barrier_tuples": len(combos),
            "single_grid_build_pass_seconds": build, "cold_pde_seconds": cold_pde,
            "warm_pde_seconds": warm_pde, "mlp_seconds": neural,
            "cold_pde_over_mlp": cold_pde / neural, "warm_pde_over_mlp": warm_pde / neural,
            "torch_cpu_threads": torch.get_num_threads(), "cold_repetitions": 3, "warm_repetitions": 5}


def heatmap(pricer, out):
    terms = Terms()
    spots = np.linspace(.60, 1.20, 241)
    days = np.arange(terms.days)
    ds, ss = np.meshgrid(days, spots)
    errors = []
    for vol in TEST_VOLS:
        x = np.column_stack((ss.ravel(), ds.ravel(), np.zeros(ss.size),
                             np.full(ss.size, vol), np.full(ss.size, .02), np.full(ss.size, .80)))
        predicted = np.column_stack(pricer.predict(x))
        truth = grid_labels(value_grid(terms, Market(vol=vol)), x)
        errors.append(abs(predicted - truth).reshape((*ss.shape, 2)))
    mean = np.mean(errors, axis=0)
    mean[:, :, 0] *= 1e4
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.7), sharex=True, layout="constrained")
    for i, (ax, label) in enumerate(zip(axes, ("Absolute price error (bp)", "Absolute delta error"))):
        ceiling = np.quantile(mean[:, :, i], .99)
        mesh = ax.pcolormesh(days, spots, mean[:, :, i], shading="nearest",
                             cmap="magma", vmin=0, vmax=ceiling, rasterized=True)
        ax.axhline(.8, color="#3ddbd9", ls="--", lw=1, label="KI at 0.80")
        ax.axhline(1.03, color="#87f0a6", ls=":", lw=1, label="KO at 1.03")
        ax.set_ylabel("Spot / issue level")
        fig.colorbar(mesh, ax=ax, label=label, extend="max")
    axes[0].set_title("Held-out volatilities 22% and 27% · unknocked surface, q = 2%")
    axes[0].legend(loc="upper left", ncol=2, framealpha=.90)
    axes[1].set_xlabel("Elapsed trading sessions")
    fig.savefig(out, dpi=125)
    plt.close(fig)


def replay_comparison(pricer, closes):
    terms = Terms()
    grids = {ki: value_grid(replace(terms, ki=ki), Market()) for ki in (.75, .80, .85)}
    reference = replay(closes, terms, grids)
    neural = replay(closes, terms, pricer=pricer)
    columns = ["date", "long_contracts", "trade_buy_positive", "new_knockin_cny", "live_notional_cny",
               "down_1pct_incremental_sell"]
    comparison = reference[columns].merge(neural[columns], on="date", suffixes=("_pde", "_mlp"))
    for key in ("new_knockin_cny", "live_notional_cny"):
        np.testing.assert_equal(comparison[key + "_pde"].to_numpy(),
                                comparison[key + "_mlp"].to_numpy())
    for name in ("long_contracts", "trade_buy_positive"):
        comparison[name + "_error"] = comparison[name + "_mlp"] - comparison[name + "_pde"]
    event = comparison.loc[comparison.date == "2024-01-22"].iloc[0]
    pde, mlp = (float(event[f"trade_buy_positive_{m}"]) for m in ("pde", "mlp"))
    return comparison, {"pde_jan22_trade": pde, "mlp_jan22_trade": mlp,
                        "absolute_contract_error": abs(mlp - pde),
                        "mean_daily_trade_error": float(comparison.trade_buy_positive_error.abs().mean()),
                        "same_trade_sign": bool(np.sign(pde) == np.sign(mlp))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/pde_surrogate_cache.npz")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--model", type=Path, default=DEFAULT / "model.pt")
    parser.add_argument("--returns", type=Path, default=ROOT / "data/csi500_returns.csv")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_surrogate(args.model)
    pricer = NeuralPricer(model)
    if args.cache.is_file():
        with np.load(args.cache) as cache:
            x, truth = cache["test_x"], cache["test_y"]
    else:
        x, truth = generate_split(TEST_VOLS, size=2048, seed=24124)
    expected_vols = np.asarray(TEST_VOLS, dtype=x.dtype)
    np.testing.assert_array_equal(np.unique(x[:, 3]), expected_vols)
    predicted = np.column_stack(pricer.predict(x))
    stats = metrics(x, predicted, truth)
    names = ("spot", "elapsed_days", "knocked_in", "vol", "carry", "barrier")
    error = abs(predicted - truth)
    worst = {}
    for i, name in enumerate(("price", "delta")):
        row = int(np.argmax(error[:, i]))
        worst[name] = {**dict(zip(names, map(float, x[row]))),
                       "pde": float(truth[row, i]), "mlp": float(predicted[row, i])}
    stats.to_csv(args.out / "regional_errors.csv", index=False, float_format="%.7f")
    replay_frame, january = replay_comparison(pricer, anchored_closes(args.returns))
    replay_frame.to_csv(args.out / "january_comparison.csv", index=False, float_format="%.7f")
    print(stats.to_string(index=False), flush=True)
    print(json.dumps(january, indent=2), flush=True)
    speed = benchmark(pricer, x)
    heatmap(pricer, args.out / "heldout_error_heatmap.png")
    summary = {"model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
               "environment": {"arch": platform.machine(), "os": platform.system(), "torch": torch.__version__},
               "worst_rows": worst, "thresholds": {"price_mae_bp": PRICE_MAE_LIMIT_BP, "delta_mae": DELTA_MAE_LIMIT},
               "overall": stats.iloc[0].to_dict(), "speed": speed, "january": january}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
