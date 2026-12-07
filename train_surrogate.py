"""Generate independent PDE datasets and train a Sobolev autocall surrogate."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from snowball.pricing import Market, Terms, value_grid
from snowball.surrogate import (BARRIERS, TEST_VOLS, TRAIN_VOLS, VALID_VOLS, YIELDS,
                                Surrogate, value_delta)

ROOT = Path(__file__).parent
DEFAULT = ROOT / "results/surrogate"


def grid_labels(grid, rows):
    spot, day, flag = rows[:, :3].T
    nodes, surface = grid
    day, flag = day.astype(int), flag.astype(int)

    def batch_interp(query):
        query = np.clip(query, nodes[0], nodes[-1])
        right = np.clip(np.searchsorted(nodes, query, side="right"), 1, len(nodes) - 1)
        left = right - 1
        weight = (query - nodes[left]) / (nodes[right] - nodes[left])
        low, high = surface[day, flag, left], surface[day, flag, right]
        return low + weight * (high - low)

    bump = .001  # Same centered stencil as pricing.grid_delta.
    return np.column_stack((batch_interp(spot),
                            (batch_interp(spot + bump)
                             - batch_interp(spot - bump)) / (2 * bump))).astype(np.float32)

def samples(rng, n, vol, carry, ki, terms, guided=True):
    days = rng.integers(0, terms.days, n)
    spots = rng.uniform(.6, 1.2, n)
    flags = rng.integers(0, 2, n)
    if guided:
        # Upweight narrow barriers and close-to-observation dates in training.
        a, b, c = n * 6 // 10, n * 8 // 10, n * 9 // 10
        spots[a:b] = np.clip(rng.normal(ki, .035, b - a), .6, 1.2)
        spots[b:c] = np.clip(rng.normal(terms.ko, .035, c - b), .6, 1.2)
        calls = [i for i in range(1, terms.days + 1) if terms.calls(i)]
        days[b:c] = np.minimum(terms.days - 1, rng.choice(calls, c - b)
                              + rng.choice([-2, -1, 0, 1], c - b))
        days[c:] = rng.integers(terms.days - 21, terms.days, n - c)
    return np.column_stack((spots, days, flags, np.full(n, vol), np.full(n, carry),
                            np.full(n, ki))).astype(np.float32)


def generate_split(vols, size, seed, guided=False):
    rng = np.random.default_rng(seed)
    terms = Terms()
    x, y = [], []
    for vol, carry, ki in product(vols, YIELDS, BARRIERS):
        grid = value_grid(replace(terms, ki=ki), Market(vol=vol, dividend=carry))
        rows = samples(rng, size, vol, carry, ki, terms, guided=guided)
        x.append(rows)
        y.append(grid_labels(grid, rows))
    return np.concatenate(x), np.concatenate(y)


def generate(cache, samples_per_grid, seed):
    start = perf_counter()
    arrays = {}
    assert not (set(TRAIN_VOLS) & set(VALID_VOLS) or set(TRAIN_VOLS) & set(TEST_VOLS)
                or set(VALID_VOLS) & set(TEST_VOLS))
    for name, vols, rng_seed in (("train", TRAIN_VOLS, seed), ("valid", VALID_VOLS, seed + 1),
                                  ("test", TEST_VOLS, seed + 2)):
        size = samples_per_grid if name == "train" else 2048
        x, y = generate_split(vols, size, rng_seed, guided=name == "train")
        arrays[name + "_x"], arrays[name + "_y"] = x, y
        print(f"{name}: {len(x):,} labelled rows / "
              f"{len(vols)*len(YIELDS)*len(BARRIERS)} grids ({perf_counter()-start:.1f}s elapsed)", flush=True)
    np.savez(cache, **arrays)

def validation(model, x, y):
    output = [value_delta(model, chunk) for chunk in x.split(4096)]
    p, d = (torch.cat([pair[i].detach() for pair in output]) for i in (0, 1))
    return (float(1e4 * (p - y[:, 0]).abs().mean()),
            float((d - y[:, 1]).abs().mean()))


def fit(cache, output, steps, batch, seed, initial=None, delta_weight=.025):
    torch.manual_seed(seed)
    with np.load(cache) as data:
        x, y, val_x, val_y = (torch.from_numpy(data[key]) for key in
                             ("train_x", "train_y", "valid_x", "valid_y"))
    model = Surrogate()
    with torch.no_grad():
        feats = model.features(x[::4])
        model.center.copy_(feats.mean(0))
        model.scale.copy_(feats.std(0).clamp_min(1e-6))
    if initial:
        model.load_state_dict(torch.load(initial, weights_only=True)["state"])
    rate = .0014 if initial is None else .0005
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-6)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=.00009)
    best = np.inf
    start = perf_counter()
    for step in range(1, steps + 1):
        ix = torch.randint(len(x), (batch,))
        p, d = value_delta(model, x[ix], create_graph=True)
        py, dy = y[ix].unbind(dim=1)
        loss = F.mse_loss(p, py) + delta_weight * F.mse_loss(d, dy)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            mae, dmae = validation(model, val_x, val_y)
            score = mae + 140 * dmae
            if score < best:
                best = score
                torch.save({"state": model.state_dict(), "width": model.width, "step": step,
                            "seed": seed, "delta_weight": delta_weight}, output)
            print(f"step {step}: val {mae:.2f} bp / delta {dmae:.4f} "
                  f"({perf_counter()-start:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/pde_surrogate_cache.npz")
    parser.add_argument("--out", type=Path, default=DEFAULT / "model.pt")
    parser.add_argument("--samples-per-grid", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--batch", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=24122)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--delta-weight", type=float, default=.025)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.cache.is_file():
        generate(args.cache, args.samples_per_grid, args.seed)
    fit(args.cache, args.out, args.steps, args.batch, args.seed, args.initial, args.delta_weight)


if __name__ == "__main__":
    main()
