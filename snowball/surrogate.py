"""Observation-aware, differentiable PDE surrogate for the baseline contract."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .pricing import Terms

TRAIN_VOLS = (.15, .17, .19, .20, .21, .23, .24, .25, .26, .28, .29, .31, .33, .35)
VALID_VOLS = (.18, .30)
TEST_VOLS = (.22, .27)
YIELDS = (.00, .02, .05, .075, .10)
BARRIERS = (.75, .80, .85)
PRICE_MAE_LIMIT_BP = 30.0
DELTA_MAE_LIMIT = 0.12


class Surrogate(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        terms = Terms()
        calendar = np.array([i for i in range(1, terms.days + 1) if terms.calls(i)])
        day = np.arange(terms.days)
        self.width = width
        self.register_buffer("next_gap", torch.from_numpy(calendar[np.searchsorted(
            calendar, day, side="right")] - day).float())
        self.register_buffer("center", torch.zeros(11))
        self.register_buffer("scale", torch.ones(11))
        layers = []
        for n in (11, width, width, width):
            layers.extend((nn.Linear(n, width), nn.SiLU()))
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def features(self, state):
        spot, day, ki_state, vol, carry, barrier = state.unbind(dim=1)
        log_spot = spot.log()
        left = 504 - day
        gap = self.next_gap[day.long()]
        log_ki = barrier.log()
        log_ko = np.log(1.03)
        # Diffusion distances resolve one-day KI and the next KO's boundary layer.
        daily = vol / np.sqrt(252)
        ki_daily = (log_spot - log_ki) / daily
        ko_next = (log_spot - log_ko) / (daily * gap.sqrt())
        ki_remaining = (log_spot - log_ki) / (daily * left.sqrt())
        strike_remaining = log_spot / (daily * left.sqrt())
        return torch.stack((log_spot, left, gap.log(), ki_state, vol, carry, barrier,
                            ki_daily.asinh(), ko_next.asinh(), ki_remaining.asinh(),
                            strike_remaining.asinh()), dim=1)

    def forward(self, state):
        z = (self.features(state) - self.center) / self.scale
        return 1 + self.net(z).squeeze(-1)


def value_delta(model, state, create_graph=False):
    with torch.enable_grad():
        state = state.detach().requires_grad_(True)
        price = model(state)
        partial = torch.autograd.grad(price.sum(), state, create_graph=create_graph)[0]
    return price, partial[:, 0]


class NeuralPricer:
    def __init__(self, model, vol=.24, carry=.02):
        self.model = model.eval()
        self.vol, self.carry = vol, carry

    def __call__(self, spots, days, states, barriers):
        x = np.column_stack((spots, days, states, np.full(len(spots), self.vol),
                             np.full(len(spots), self.carry), barriers))
        return self.predict(x)

    def predict(self, rows, chunk=8192):
        # No silent clipping or extrapolation outside the documented domain.
        if len(rows) == 0:
            return np.empty(0), np.empty(0)
        lower = [0.6, 0, 0, .15, 0, .75]
        upper = [1.2, 503, 1, .35, .10, .85]
        if (not np.isfinite(rows).all() or np.any(rows < np.array(lower) - 1e-7)
                or np.any(rows > np.array(upper) + 1e-7)):
            raise ValueError("Pricing request lies outside the surrogate domain")
        if not np.all(rows[:, 1:3] == np.round(rows[:, 1:3])):
            raise ValueError("Days and knock-in states must be integers")
        if not np.allclose(rows[:, 5], np.array(BARRIERS)[
                np.argmin(abs(rows[:, 5, None] - BARRIERS), axis=1)], atol=1e-7, rtol=0):
            raise ValueError("Unsupported knock-in threshold")
        x = torch.as_tensor(rows, dtype=torch.float32, device=self.model.center.device)
        pairs = [value_delta(self.model, group) for group in x.split(chunk)]
        return tuple(torch.cat([pair[i].detach() for pair in pairs]).cpu().numpy() for i in (0, 1))


def load_surrogate(path):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = Surrogate(payload["width"])
    model.load_state_dict(payload["state"])
    return model.eval()
