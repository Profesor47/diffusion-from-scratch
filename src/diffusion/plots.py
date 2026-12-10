"""Figures and the denoising animation for the README.

    PYTHONPATH=src python -m diffusion.plots
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .data import to_uint8
from .diffusion import Diffusion
from .train import load

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ASSETS, RESULTS = Path("assets"), Path("results")


def _style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)


def _label(ax, x, y):
    ax.set_xlabel(x, color=INK2, fontsize=9)
    ax.set_ylabel(y, color=INK2, fontsize=9)


def tile(images: np.ndarray, rows: int, cols: int, pad: int = 2) -> np.ndarray:
    """uint8 (rows*cols, 28, 28) to one white-background mosaic with dark digits."""
    h = rows * 28 + (rows + 1) * pad
    w = cols * 28 + (cols + 1) * pad
    out = np.full((h, w), 255, np.uint8)
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        out[pad + r * (28 + pad): pad + r * (28 + pad) + 28, pad + c * (28 + pad): pad + c * (28 + pad) + 28] = 255 - images[i]
    return out


def sample_grid(tag: str, out: Path, per_class: int = 12) -> None:
    d = np.load(RESULTS / "samples" / f"{tag}.npz")
    imgs, y = d["images"], d["labels"]
    rows = np.concatenate([imgs[y == c][:per_class] for c in range(10)])
    Image.fromarray(tile(rows, 10, per_class)).resize((per_class * 30 * 3, 10 * 30 * 3), Image.NEAREST).save(out)


def guidance(res: dict, out: Path) -> None:
    g = res["guidance"]
    w = [r["w"] for r in g]
    ref = res["reference"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    ax = axes[0]
    ax.plot(w, [r["fid"] for r in g], "-o", color=SERIES[0], lw=2, ms=5)
    ax.axhline(np.mean(ref["fid"]), color=MUTED, ls="--", lw=1)
    ax.text(w[-1], np.mean(ref["fid"]), "real test digits", color=INK2, fontsize=8, ha="right", va="bottom")
    ax.set_title("Distance to real digits (lower is better)", fontsize=10, color=INK)
    _label(ax, "guidance weight w", "FID, classifier features")
    _style(ax)
    ax = axes[1]
    gc = [r for r in g if r["w"] >= 1.0]  # with w = 0 no class is requested, so neither measure applies
    ax.plot([r["w"] for r in gc], [100 * r["accuracy"] for r in gc], "-o", color=SERIES[1], lw=2, ms=5, label="digits of the requested class")
    ax.plot([r["w"] for r in gc], [100 * r["diversity"] for r in gc], "-o", color=SERIES[2], lw=2, ms=5, label="variety within a class (real = 100)")
    ax.axhline(100, color=MUTED, ls="--", lw=1)
    ax.set_title("Guidance buys label fidelity with variety", fontsize=10, color=INK)
    _label(ax, "guidance weight w", "%")
    ax.set_ylim(75, 105)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    _style(ax)
    axes[0].set_xticks(w)
    axes[1].set_xticks([r["w"] for r in gc])
    fig.text(0.5, 0.005, "w = 0: unconditional model; w = 1: conditional, no guidance. DDPM sampler, 50 steps, 1,000 digits per point.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def steps(res: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, (m, name) in enumerate((("ddim", "DDIM (deterministic)"), ("ddpm", "DDPM (stochastic)"))):
        rows = [r for r in res["steps"] if r["method"] == m]
        x, y = [r["steps"] for r in rows], [r["fid"] for r in rows]
        ax.plot(x, y, "-o", color=SERIES[i], lw=2, ms=5)
        ax.text(x[-1] * 1.08, y[-1], name, color=SERIES[i], fontsize=9, va="center")
    ref = np.mean(res["reference"]["fid"])
    ax.axhline(ref, color=MUTED, ls="--", lw=1)
    ax.text(3800, ref * 1.02, "real test digits", color=INK2, fontsize=8, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    xt, yt = [5, 10, 20, 50, 100, 250, 1000], [5, 10, 20, 50]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{v:,}" for v in xt])
    ax.set_yticks(yt)
    ax.set_yticklabels([str(v) for v in yt])
    ax.set_xlim(4, 4000)
    ax.set_ylim(4.5, 60)
    _label(ax, "denoising steps (network evaluations per digit)", "FID (log scale, lower is better)")
    ax.set_title("Sample quality against sampling cost", fontsize=10, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def progress(res: dict, history: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))
    h = history["history"]
    ax = axes[0]
    ax.plot([r["step"] for r in h], [r["loss_ema"] for r in h], color=SERIES[0], lw=1.8)
    ax.set_yscale("log")
    _label(ax, "training step (batch 128)", "noise-prediction loss (moving average)")
    ax.set_title("Training loss", fontsize=10, color=INK)
    _style(ax)
    ax = axes[1]
    p = res["progress"]
    ax.plot([r["step"] for r in p], [r["fid"] for r in p], "-o", color=SERIES[1], lw=2, ms=5)
    ref = np.mean(res["reference"]["fid"])
    ax.axhline(ref, color=MUTED, ls="--", lw=1)
    ax.text(p[-1]["step"], ref + 0.3, "real test digits", color=INK2, fontsize=8, ha="right", va="bottom")
    _label(ax, "training step", "FID of the weight average")
    ax.set_title("Sample quality during training (DDPM, 50 steps)", fontsize=10, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


@torch.no_grad()
def denoising(model, diff, out_png: Path, out_gif: Path, w: float = 2.0, steps: int = 50) -> None:
    """Record x_t and the predicted clean image at each DDIM step for one digit of each class."""
    frames, preds = [], []
    y = torch.arange(10)

    def cb(t, x, x0):
        frames.append((t, to_uint8(x.clamp(-1, 1).numpy())))
        preds.append(to_uint8(x0.numpy()))

    final = diff.sample(model, y, steps=steps, method="ddpm", w=w, generator=torch.Generator().manual_seed(7), callback=cb)
    frames.append((0, to_uint8(final.numpy())))
    # animation: noisy state on top, predicted digit below
    gif = []
    for i, (t, x) in enumerate(frames):
        top = tile(x, 1, 10)
        bottom = tile(preds[min(i, len(preds) - 1)], 1, 10)
        gif.append(Image.fromarray(np.vstack([top, bottom])).resize((top.shape[1] * 3, 2 * top.shape[0] * 3), Image.NEAREST))
    gif[0].save(out_gif, save_all=True, append_images=gif[1:] + [gif[-1]] * 15, duration=80, loop=0)
    # static strip: chosen steps for three digits
    show = [0, 10, 20, 30, 40, 45, len(frames) - 1]
    fig, axes = plt.subplots(3, len(show), figsize=(1.2 * len(show), 4.0))
    for r, c in enumerate((2, 5, 8)):
        for j, k in enumerate(show):
            ax = axes[r, j]
            ax.imshow(frames[k][1][c], cmap="gray_r", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"t = {frames[k][0]}", fontsize=8, color=INK2)
    fig.suptitle("DDPM reverse process, 50 steps, guidance w = 2", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def memorisation(res: dict, out: Path) -> None:
    """Nearest-training-image distances need the images; recomputed here from saved samples."""
    from .evaluate import Judge
    j = Judge()
    tag = "guidance_ddpm50_w2.0"
    gen = np.load(RESULTS / "samples" / f"{tag}.npz")["images"]
    nn_gen = j.nearest_train(gen)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bins = np.linspace(0, max(nn_gen.max(), j.test_nn.max()), 40)
    ax.hist(j.test_nn, bins=bins, color=SERIES[0], alpha=0.6, label="real test digits")
    ax.hist(nn_gen, bins=bins, color=SERIES[1], alpha=0.6, label="generated digits (w = 2)")
    _label(ax, "pixel distance to the nearest of the 60,000 training digits", "digits")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Generated digits sit as far from the training set as new real digits", fontsize=10, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    res = json.load(open(RESULTS / "results.json"))
    history = json.load(open("runs/unet/history.json"))
    sample_grid("guidance_ddpm50_w2.0", ASSETS / "samples.png")
    guidance(res, ASSETS / "guidance.png")
    steps(res, ASSETS / "steps.png")
    progress(res, history, ASSETS / "training.png")
    memorisation(res, ASSETS / "memorisation.png")
    denoising(load("runs/unet/ema.pt"), Diffusion(), ASSETS / "denoising.png", ASSETS / "denoising.gif")


if __name__ == "__main__":
    main()
