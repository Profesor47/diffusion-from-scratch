"""A small MNIST classifier used only to judge generated digits.

Its 128-dimensional penultimate layer replaces the Inception network of the usual
Frechet Inception Distance, because Inception features say little about 28 x 28
greyscale digits. The classifier is trained on the training set with small random
shifts, and nothing about it depends on the diffusion model.

    PYTHONPATH=src python -m diffusion.classifier --out runs/classifier.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import load_mnist, to_model


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.f(x))


def shift(x: torch.Tensor, max_px: int = 2) -> torch.Tensor:
    dx, dy = np.random.randint(-max_px, max_px + 1, 2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))


@torch.no_grad()
def features_and_probs(net: Net, x: np.ndarray, batch: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """x: float array in [-1, 1], shape (N, 1, 28, 28)."""
    net.eval()
    feats, probs = [], []
    for i in range(0, len(x), batch):
        h = net.f(torch.from_numpy(x[i:i + batch]))
        feats.append(h.numpy())
        probs.append(F.softmax(net.head(h), dim=1).numpy())
    return np.concatenate(feats), np.concatenate(probs)


def load_classifier(path: str | Path) -> Net:
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/classifier.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(a.threads)
    d = load_mnist()
    x, y = torch.from_numpy(to_model(d["x_train"])), torch.from_numpy(d["y_train"]).long()
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(x) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x) - 127, 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(net(shift(x[idx])), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        _, p = features_and_probs(net, to_model(d["x_test"]))
        acc = float((p.argmax(1) == d["y_test"]).mean())
        print(f"epoch {ep + 1}: test accuracy {acc:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), a.out)
    json.dump({"test_accuracy": acc, "epochs": a.epochs}, open(Path(a.out).with_suffix(".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
