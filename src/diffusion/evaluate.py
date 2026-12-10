"""Measure sample quality for the trained model.

Metrics, all computed with the independent classifier in classifier.py:

* FID: Frechet distance between classifier features of 1,000 generated digits
  (100 per class) and of the 60,000 training digits;
* accuracy: share of generated digits that the classifier assigns to the class the
  model was asked for;
* diversity: mean pairwise feature distance within a class, divided by the same
  quantity for 1,000 real test digits (1.0 means as varied as real digits);
* memorisation: pixel distance from each generated digit to its nearest training digit,
  compared with the same distance for real test digits.

    PYTHONPATH=src python -m diffusion.evaluate --part all
    PYTHONPATH=src python -m diffusion.evaluate --part merge
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

from .classifier import features_and_probs, load_classifier
from .data import load_mnist, to_model, to_uint8
from .diffusion import Diffusion
from .train import load

N_PER_CLASS = 100
RESULTS = Path("results")
SAMPLES = RESULTS / "samples"


def gaussian(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return f.mean(0), np.cov(f, rowvar=False)


def fid(mu1, s1, mu2, s2, eps: float = 1e-6) -> float:
    # some ReLU features are always zero, so a small ridge keeps the product well conditioned
    s1, s2 = s1 + eps * np.eye(len(s1)), s2 + eps * np.eye(len(s2))
    covmean = np.real(linalg.sqrtm(s1 @ s2))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def within_class_spread(f: np.ndarray, y: np.ndarray) -> float:
    out = []
    for c in range(10):
        g = f[y == c]
        d = np.sqrt(((g[:, None] - g[None]) ** 2).sum(-1))
        out.append(d[np.triu_indices(len(g), 1)].mean())
    return float(np.mean(out))


class Judge:
    def __init__(self, classifier="runs/classifier.pt"):
        self.net = load_classifier(classifier)
        d = load_mnist()
        self.train_u8 = d["x_train"]
        f, _ = features_and_probs(self.net, to_model(d["x_train"]))
        self.mu, self.sigma = gaussian(f)
        rng = np.random.default_rng(0)
        idx = np.concatenate([rng.choice(np.flatnonzero(d["y_test"] == c), N_PER_CLASS, replace=False) for c in range(10)])
        self.test_u8, self.test_y = d["x_test"][idx], d["y_test"][idx]
        ft, _ = features_and_probs(self.net, to_model(self.test_u8))
        self.real_spread = within_class_spread(ft, self.test_y)
        self.test_nn = self.nearest_train(self.test_u8)

    def nearest_train(self, imgs_u8: np.ndarray) -> np.ndarray:
        a = imgs_u8.reshape(len(imgs_u8), -1).astype(np.float32) / 255
        b = torch.from_numpy(self.train_u8.reshape(len(self.train_u8), -1).astype(np.float32) / 255)
        return torch.cdist(torch.from_numpy(a), b).min(1).values.numpy()

    def score(self, imgs_u8: np.ndarray, y: np.ndarray, memorisation: bool = False) -> dict:
        f, p = features_and_probs(self.net, to_model(imgs_u8))
        mu, s = gaussian(f)
        r = {"fid": fid(mu, s, self.mu, self.sigma),
             "accuracy": float((p.argmax(1) == y).mean()),
             "mean_confidence": float(p.max(1).mean()),
             "diversity": within_class_spread(f, y) / self.real_spread}
        if memorisation:
            nn = self.nearest_train(imgs_u8)
            r["median_nn_distance"] = float(np.median(nn))
            r["share_closer_than_1pct_of_test"] = float((nn < np.quantile(self.test_nn, 0.01)).mean())
        return r

    def reference(self) -> dict:
        """The same metrics for real test digits: the best a model can be expected to score."""
        d = load_mnist()
        rows = []
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            idx = np.concatenate([rng.choice(np.flatnonzero(d["y_test"] == c), N_PER_CLASS, replace=False) for c in range(10)])
            rows.append(self.score(d["x_test"][idx], d["y_test"][idx]))
        return {k: [r[k] for r in rows] for k in rows[0]} | {
            "median_nn_distance": float(np.median(self.test_nn))}


def generate(model, diff, method: str, steps: int, w: float, seed: int = 0, batch: int = 500):
    y = torch.arange(10).repeat_interleave(N_PER_CLASS)
    g = torch.Generator().manual_seed(seed)
    xs = [diff.sample(model, y[i:i + batch], steps=steps, method=method, w=w, generator=g) for i in range(0, len(y), batch)]
    return to_uint8(torch.cat(xs).numpy()), y.numpy()


def run(judge, model, diff, method, steps, w, tag, memorisation=False):
    """Generate and score one configuration; a finished configuration is read back from its cache file."""
    cache = RESULTS / "cache" / f"{tag}.json"
    if cache.exists() and (SAMPLES / f"{tag}.npz").exists():
        return json.load(open(cache))
    t0 = time.time()
    imgs, y = generate(model, diff, method, steps, w)
    secs = time.time() - t0
    SAMPLES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SAMPLES / f"{tag}.npz", images=imgs, labels=y)
    r = {"method": method, "steps": steps, "w": w, "seconds": secs,
         "network_evaluations_per_image": steps * (1 if w in (0.0, 1.0) else 2)} | judge.score(imgs, y, memorisation)
    print(tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(cache, "w"), indent=1)
    return r


PARTS = ("reference", "progress", "guidance", "steps_ddim", "steps_ddpm")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("all", "merge") + PARTS)
    ap.add_argument("--run", default="runs/unet")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.part == "merge":  # combine the per-part files written by parallel runs
        res = {p: json.load(open(RESULTS / f"{p}.json")) for p in PARTS if (RESULTS / f"{p}.json").exists()}
        res["steps"] = res.pop("steps_ddim", []) + res.pop("steps_ddpm", [])
        json.dump(res, open(RESULTS / "results.json", "w"), indent=1)
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    judge, diff = Judge(), Diffusion()
    run_dir = Path(a.run)
    model = load(run_dir / "ema.pt") if a.part in ("all", "guidance", "steps_ddim", "steps_ddpm") else None
    parts = PARTS if a.part == "all" else (a.part,)
    for part in parts:
        if part == "reference":
            out = judge.reference()
        elif part == "progress":
            out = []
            for ck in sorted(run_dir.glob("ema_*.pt")):
                out.append({"step": int(ck.stem.split("_")[1])} | run(judge, load(ck), diff, "ddpm", 50, 1.0, f"progress_ddpm50_{ck.stem}"))
        elif part == "guidance":
            out = [run(judge, model, diff, "ddpm", 50, w, f"guidance_ddpm50_w{w}", memorisation=True)
                   for w in (0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)]
        else:
            method = part.split("_")[1]
            grid = (5, 10, 20, 50, 100, 250) if method == "ddim" else (10, 20, 50, 100, 250, 1000)
            out = [run(judge, model, diff, method, s, 1.0, f"steps_{method}_{s}") for s in grid]
        json.dump(out, open(RESULTS / f"{part}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
