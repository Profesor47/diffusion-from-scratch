import numpy as np
import torch

from diffusion.data import to_model, to_uint8
from diffusion.diffusion import Diffusion, cosine_alpha_bar
from diffusion.evaluate import fid, within_class_spread
from diffusion.model import UNet, UNetConfig, timestep_embedding
from diffusion.train import ema_update, lr_at


class OracleModel(torch.nn.Module):
    """The exact noise predictor for a data set that holds one image, c."""

    def __init__(self, diff, c):
        super().__init__()
        self.cfg = UNetConfig()
        self.diff, self.c = diff, c

    def forward(self, x, t, y):
        a = self.diff.abar[t - 1].view(-1, 1, 1, 1)
        return (x - a.sqrt() * self.c) / (1 - a).sqrt()


def test_schedule_is_monotone_and_spans_signal_to_noise():
    ab = cosine_alpha_bar()
    assert len(ab) == 1000
    assert np.all(np.diff(ab) < 0)
    assert ab[0] > 0.999 and ab[-1] < 1e-4


def test_timesteps_cover_the_chain():
    ts = Diffusion.timesteps(10)
    assert ts[0] == 1000 and ts[-1] == 1 and len(ts) == 10
    assert ts == sorted(ts, reverse=True)


def test_forward_process_variance():
    d = Diffusion()
    t = torch.full((20000,), 500)
    x = d.q_sample(torch.zeros(20000, 1, 1, 1), t, torch.randn(20000, 1, 1, 1))
    assert abs(x.var().item() - (1 - d.abar[499]).item()) < 0.02


def test_unet_shapes_and_zero_initial_output():
    m = UNet(UNetConfig(base=16))
    x = torch.randn(3, 1, 28, 28)
    out = m(x, torch.tensor([1, 500, 1000]), torch.tensor([0, 5, 10]))
    assert out.shape == x.shape
    assert torch.allclose(out, torch.zeros_like(out))  # output conv starts at zero


def test_samplers_recover_the_single_training_image():
    d = Diffusion()
    c = torch.linspace(-0.9, 0.9, 28 * 28).view(1, 1, 28, 28)
    model = OracleModel(d, c)
    y = torch.zeros(4, dtype=torch.long)
    for method, steps in (("ddim", 10), ("ddpm", 50)):
        x = d.sample(model, y, steps=steps, method=method, generator=torch.Generator().manual_seed(0))
        assert torch.allclose(x, c.expand_as(x), atol=1e-4), method


def test_guidance_combines_conditional_and_unconditional_predictions():
    class LabelModel(torch.nn.Module):
        cfg = UNetConfig()

        def forward(self, x, t, y):
            return torch.zeros_like(x) + (y == 10).float().view(-1, 1, 1, 1)  # 1 if no label, else 0

    d = Diffusion()
    x, y = torch.zeros(2, 1, 28, 28), torch.tensor([3, 7])
    assert torch.allclose(d.guided_eps(LabelModel(), x, 10, y, 1.0), torch.zeros_like(x))
    assert torch.allclose(d.guided_eps(LabelModel(), x, 10, y, 0.0), torch.ones_like(x))
    assert torch.allclose(d.guided_eps(LabelModel(), x, 10, y, 3.0), -2 * torch.ones_like(x))  # 1 + 3 (0 - 1)


def test_timestep_embedding():
    e = timestep_embedding(torch.tensor([0, 10]), 32)
    assert e.shape == (2, 32)
    assert torch.allclose(e[0, :16], torch.zeros(16)) and torch.allclose(e[0, 16:], torch.ones(16))


def test_pixel_round_trip():
    x = np.random.default_rng(0).integers(0, 256, (5, 28, 28), dtype=np.uint8)
    assert np.array_equal(to_uint8(to_model(x)), x)


def test_fid_and_spread():
    rng = np.random.default_rng(0)
    mu, s = rng.normal(size=4), np.diag(rng.uniform(1, 2, 4))
    assert abs(fid(mu, s, mu, s)) < 1e-4
    assert abs(fid(mu, s, mu + 1, s) - 4.0) < 1e-4
    f = rng.normal(size=(100, 3))
    y = np.repeat(np.arange(10), 10)
    assert abs(within_class_spread(2 * f, y) - 2 * within_class_spread(f, y)) < 1e-9


def test_lr_schedule_and_ema():
    assert lr_at(0, 1.0, 10, 100) == 0.1
    assert abs(lr_at(99, 1.0, 10, 100) - 0.1) < 0.01
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    before = a.weight.clone()
    ema_update(a, b, step=10**6, decay=0.5)
    assert torch.allclose(a.weight, 0.5 * before + 0.5 * b.weight)
