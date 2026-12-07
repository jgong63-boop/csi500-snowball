"""Discrete autocall pricing, with all monetary values per unit notional."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class Terms:
    days: int = 504
    first_call: int = 63
    call_every: int = 21
    ki: float = 0.80
    ko: float = 1.03
    coupon: float = 0.15
    year: int = 252

    def calls(self, day):
        return day == self.days or (day >= self.first_call and day % self.call_every == 0)


@dataclass(frozen=True)
class Market:
    rate: float = 0.025
    dividend: float = 0.02
    vol: float = 0.24
    front_dividend: float | None = None
    front_days: int = 0

    def dividend_for_step(self, ending_day):
        if self.front_dividend is not None and ending_day <= self.front_days:
            return self.front_dividend
        return self.dividend

    def integrated_dividend(self, start, end, year):
        front = max(0.0, min(end, self.front_days) - start)
        front_yield = self.dividend if self.front_dividend is None else self.front_dividend
        return ((end - start - front) * self.dividend + front * front_yield) / year


@dataclass(frozen=True)
class Heston:
    kappa: float = 2.0
    vol_of_vol: float = 0.45
    rho: float = -0.70


def terminal(spot, knocked, terms):
    return np.where(knocked, np.minimum(spot, 1), 1 + terms.coupon * terms.days / terms.year)


def observe_path(path, terms):
    """Path includes the issue close at index zero."""
    if len(path) < terms.days + 1:
        raise ValueError("Path does not reach contract maturity")
    knocked = False
    for day in range(1, terms.days + 1):
        spot = path[day]
        knocked = knocked or spot <= terms.ki
        if terms.calls(day) and spot >= terms.ko:
            return day, knocked, True, 1 + terms.coupon * day / terms.year
    return terms.days, knocked, False, float(terminal(spot, knocked, terms))


def simulate(terms, market, normals, spot=1.0, day=0, knocked=False, heston=None, variance_normals=None):
    """Values at the close immediately after day d's observations.

    Heston uses full-truncation Euler for variance and log-Euler for spot.
    Normals are day-major. Supplying the same arrays gives paired estimates.
    """
    remaining = terms.days - day
    if remaining <= 0 or normals.shape[0] != remaining:
        raise ValueError("Normals must cover all remaining days")
    if heston is not None and (variance_normals is None or variance_normals.shape != normals.shape):
        raise ValueError("Heston requires a second normal array")
    n = normals.shape[1]
    dt = 1 / terms.year
    discount = np.exp(-market.rate * dt * np.arange(remaining + 1))
    log_spot = np.full(n, np.log(spot))
    breached = np.full(n, knocked, dtype=bool)
    active = np.ones(n, dtype=bool)
    called = np.zeros(n, dtype=bool)
    principal = np.zeros(n)
    coupon_pv01 = np.zeros(n)
    days = np.full(n, terms.days, dtype=int)
    variance = np.full(n, market.vol**2)
    mean_vol_sum = 0.0
    constant_scale = market.vol * np.sqrt(dt)
    log_ki, log_ko = np.log([terms.ki, terms.ko])
    for offset, z in enumerate(normals, 1):
        z = z.astype(np.float64, copy=False)
        current = day + offset
        mu = market.rate - market.dividend_for_step(current)
        if heston is None:
            log_spot += (mu - 0.5 * market.vol**2) * dt + constant_scale * z
        else:
            positive = np.maximum(variance, 0)
            vol_path = np.sqrt(positive)
            mean_vol_sum += vol_path.mean()
            diffusion = vol_path * np.sqrt(dt)
            log_spot += (mu - 0.5 * positive) * dt + diffusion * z
            zv = heston.rho * z + np.sqrt(1 - heston.rho**2) * variance_normals[offset - 1]
            variance += heston.kappa * (market.vol**2 - positive) * dt + heston.vol_of_vol * diffusion * zv
        breached |= active & (log_spot <= log_ki)
        if terms.calls(current):
            hit = active & (log_spot >= log_ko)
            principal[hit] = discount[offset]
            coupon_pv01[hit] = discount[offset] * current / terms.year
            days[hit] = current
            called |= hit
            active &= ~hit
    loss = active & breached & (log_spot < 0)
    principal[active] = discount[-1]
    principal[loss] *= np.exp(log_spot[loss])
    recovery = active & breached & ~loss
    coupon_pv01[active & ~breached] = discount[-1] * terms.days / terms.year
    return {
        "pv": principal + terms.coupon * coupon_pv01,
        "principal": principal, "annuity": coupon_pv01,
        "called": called, "breached": breached, "loss": loss, "day": days,
        "recovery": recovery, "mean_path_vol": market.vol if heston is None else mean_vol_sum / remaining,
    }


def value_grid(terms, market, barrier_intervals=100, substeps=4):
    """Two-state log-space Crank–Nicolson, with Rannacher smoothing.

    result[d, state] is ex-observation at close d, conditional on survival.
    Each earlier close's observation maps the two continuation values before
    the backward step. Both barriers sit on cell edges.
    """
    dt = 1 / terms.year / substeps
    dx = np.log(terms.ko / terms.ki) / barrier_intervals
    lower = int(np.floor(np.log(0.03 / terms.ki) / dx))
    upper = int(np.ceil(np.log(4 / terms.ki) / dx))
    cells = np.arange(lower, upper)
    x = np.log(terms.ki) + (cells + 0.5) * dx
    spot = np.exp(x)
    ki_mask, ko_mask = cells < 0, cells >= barrier_intervals
    variance = market.vol**2
    def operator(step, theta, lo, mid, hi):
        ab = np.empty((3, len(x) - 2))
        ab[0, :] = -theta * step * hi
        ab[1, :] = 1 - theta * step * mid
        ab[2, :] = -theta * step * lo
        return ab

    def coefficients(dividend):
        drift = market.rate - dividend - variance / 2
        lo = variance / (2 * dx**2) - drift / (2 * dx)
        mid = -variance / dx**2 - market.rate
        hi = variance / (2 * dx**2) + drift / (2 * dx)
        return lo, mid, hi, operator(dt, 0.5, lo, mid, hi), operator(dt / 2, 1, lo, mid, hi)

    regimes = {q: coefficients(q) for q in {market.dividend, market.dividend_for_step(1)}}

    def boundaries(time_day, next_call):
        low = spot[0] * np.exp(-market.integrated_dividend(time_day, terms.days, terms.year))
        high = (1 + terms.coupon * next_call / terms.year) * np.exp(
            -market.rate * (next_call - time_day) / terms.year)
        return low, high

    def advance(values, time_day, next_call, matrix, step, theta, lo, mid, hi):
        rhs = values[1:-1] + (1 - theta) * step * (
            lo * values[:-2] + mid * values[1:-1] + hi * values[2:])
        low, high = boundaries(time_day - step * terms.year, next_call)
        rhs[0] += theta * step * lo * low
        rhs[-1] += theta * step * hi * high
        result = np.empty_like(values)
        result[0], result[-1] = low, high
        result[1:-1] = solve_banded((1, 1), matrix, rhs, check_finite=False)
        return result

    values = np.empty((terms.days, 2, len(x)))
    next_call = terms.days
    pre = np.column_stack((terminal(spot, ki_mask, terms), terminal(spot, True, terms)))
    for day in range(terms.days, 0, -1):
        is_call = terms.calls(day)
        if is_call:
            next_call = day
            pre[ko_mask] = 1 + terms.coupon * day / terms.year
        time_day = float(day)
        lo, mid, hi, cn, implicit = regimes[market.dividend_for_step(day)]
        # A fresh observation can introduce a jump at either barrier.
        for _ in range(2):
            pre = advance(pre, time_day, next_call, implicit, dt / 2, 1, lo, mid, hi)
            time_day -= dt * terms.year / 2
        for _ in range(substeps - 1):
            pre = advance(pre, time_day, next_call, cn, dt, 0.5, lo, mid, hi)
            time_day -= dt * terms.year
        values[day - 1] = pre.T
        pre[ki_mask, 0] = pre[ki_mask, 1]
    return spot, values


def interpolate(grid, spot, day, knocked=False):
    x, values = grid
    return np.interp(spot, x, values[day, int(knocked)])


def grid_delta(grid, spot, day, knocked=False, bump=0.001):
    return (interpolate(grid, spot + bump, day, knocked)
            - interpolate(grid, spot - bump, day, knocked)) / (2 * bump)
