"""Train the diffusion U-Net on MNIST with an exponential moving average of the weights.

    PYTHONPATH=src python -m diffusion.train --steps 6000 --out runs/unet
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from .data import load_mnist, to_model
from .diffusion import Diffusion
from .model import UNet, UNetConfig


def lr_at(step: int, peak: float, warmup: int, total: int, floor: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, step: int, decay: float) -> None:
    d = min(decay, (1 + step) / (10 + step))
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(d).add_(pm, alpha=1 - d)


def save(path: Path, model, cfg: UNetConfig, step: int) -> None:
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict(), "step": step}, path)


def load(path: Path) -> UNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = UNetConfig(**{**ck["cfg"], "mults": tuple(ck["cfg"]["mults"])})
    m = UNet(cfg)
    m.load_state_dict(ck["state"])
    return m.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--p-uncond", type=float, default=0.1)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/unet")
    ap.add_argument("--state-every", type=int, default=250, help="how often to write the resumable last.pt")
    ap.add_argument("--resume", action="store_true", help="continue from runs/.../last.pt")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_mnist()
    x = torch.from_numpy(to_model(d["x_train"]))
    y = torch.from_numpy(d["y_train"]).long()

    cfg = UNetConfig()
    model = UNet(cfg).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    diff = Diffusion()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters {n_params:,}", flush=True)

    history, run_loss, t0, start = [], None, time.time(), 0
    if a.resume and (out / "last.pt").exists():
        st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        torch.set_rng_state(st["rng"])
        start, history = st["step"], st["history"]
        t0 -= st.get("seconds", 0.0)  # keep wall-clock time cumulative across restarts
        print(f"resumed at step {start}", flush=True)
    for step in range(start, a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.lr, a.warmup, a.steps)
        idx = torch.randint(0, len(x), (a.batch,))
        xb = x[idx].contiguous(memory_format=torch.channels_last)
        loss = diff.loss(model, xb, y[idx], a.p_uncond)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update(ema, model, step, a.ema)
        run_loss = loss.item() if run_loss is None else 0.98 * run_loss + 0.02 * loss.item()
        if (step + 1) % 50 == 0:
            history.append({"step": step + 1, "loss_ema": run_loss, "seconds": time.time() - t0})
        if (step + 1) % 200 == 0:
            print(f"step {step + 1:5d}  loss {run_loss:.4f}  {time.time() - t0:7.0f}s", flush=True)
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            save(out / f"ema_{step + 1:05d}.pt", ema, cfg, step + 1)
        if (step + 1) % a.state_every == 0 or step + 1 == a.steps:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "rng": torch.get_rng_state(), "step": step + 1, "history": history,
                        "seconds": time.time() - t0}, out / "last.tmp")
            (out / "last.tmp").replace(out / "last.pt")  # atomic, so a kill cannot leave a broken file
            json.dump({"params": n_params, "args": vars(a), "history": history},
                      open(out / "history.json", "w"), indent=1)
    save(out / "ema.pt", ema, cfg, a.steps)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
