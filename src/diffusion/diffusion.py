"""Gaussian diffusion: noise schedule, training loss and three samplers.

Notation follows Ho et al. (2020): x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps.
The network predicts eps. Samplers:

* ``ddpm``  - ancestral sampling (Ho et al., 2020) on any subsequence of timesteps,
  using the respaced betas of Nichol and Dhariwal (2021);
* ``ddim``  - deterministic DDIM (Song et al., 2021a), eta = 0;
* both accept a classifier-free guidance weight w (Ho and Salimans, 2022):
  eps = eps_uncond + w (eps_cond - eps_uncond). w = 1 is plain conditional sampling,
  w = 0 is unconditional sampling.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

T = 1000


def cosine_alpha_bar(T: int = T, s: float = 0.008) -> np.ndarray:
    """Cumulative signal fraction abar_t for t = 1..T (Nichol and Dhariwal, 2021)."""
    f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    ab = np.array([f(t) / f(0) for t in range(T + 1)])
    betas = np.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
    return np.cumprod(1 - betas)


class Diffusion:
    def __init__(self, T: int = T):
        self.T = T
        self.abar = torch.tensor(cosine_alpha_bar(T), dtype=torch.float32)  # index t-1 for t = 1..T

    def q_sample(self, x0, t, eps):
        a = self.abar[t - 1].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    def loss(self, model, x0, y, p_uncond: float = 0.1):
        b = x0.shape[0]
        t = torch.randint(1, self.T + 1, (b,))
        eps = torch.randn_like(x0)
        drop = torch.rand(b) < p_uncond
        y = torch.where(drop, torch.full_like(y, model.cfg.num_classes), y)
        return F.mse_loss(model(self.q_sample(x0, t, eps), t, y), eps)

    # ---- sampling -----------------------------------------------------------------
    @staticmethod
    def timesteps(steps: int, T: int = T) -> list[int]:
        """Evenly spaced timesteps T = t_S > ... > t_1 >= 1."""
        return sorted({int(round(v)) for v in np.linspace(1, T, steps)}, reverse=True)

    def guided_eps(self, model, x, t: int, y, w: float):
        tt = torch.full((x.shape[0],), t, dtype=torch.long)
        null = torch.full_like(y, model.cfg.num_classes)
        if w == 1.0:
            return model(x, tt, y)
        if w == 0.0:
            return model(x, tt, null)
        out = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, null]))
        e_c, e_u = out.chunk(2)
        return e_u + w * (e_c - e_u)

    @torch.no_grad()
    def sample(self, model, y: torch.Tensor, steps: int = 50, method: str = "ddim", w: float = 1.0,
               generator: torch.Generator | None = None, callback=None) -> torch.Tensor:
        """Draw images for labels y. callback(t, x_t, predicted x_0) is called at every step."""
        n = y.shape[0]
        x = torch.randn(n, 1, 28, 28, generator=generator)
        ts = self.timesteps(steps, self.T)
        for i, t in enumerate(ts):
            t_prev = ts[i + 1] if i + 1 < len(ts) else 0
            a_t = self.abar[t - 1]
            a_p = self.abar[t_prev - 1] if t_prev > 0 else torch.tensor(1.0)
            eps = self.guided_eps(model, x, t, y, w)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            if callback is not None:
                callback(t, x, x0)
            if method == "ddim":
                eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()  # consistent with the clipped x0
                x = a_p.sqrt() * x0 + (1 - a_p).sqrt() * eps
            elif method == "ddpm":
                beta = 1 - a_t / a_p  # respaced beta for the jump t -> t_prev
                mean = (a_p.sqrt() * beta / (1 - a_t)) * x0 + ((1 - beta).sqrt() * (1 - a_p) / (1 - a_t)) * x
                if t_prev > 0:
                    var = beta * (1 - a_p) / (1 - a_t)
                    x = mean + var.sqrt() * torch.randn(x.shape, generator=generator)
                else:
                    x = mean
            else:
                raise ValueError(method)
        return x
