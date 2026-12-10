<h1 align="center">Diffusion from Scratch</h1>

<p align="center">
  <b>A class-conditional denoising diffusion model written from first principles in PyTorch, trained on a laptop CPU, and measured: sampler against sampling cost, guidance against variety, and generated digits against the training set</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="tests" src="https://github.com/Profesor47/diffusion-from-scratch/actions/workflows/tests.yml/badge.svg">
</p>

---

<p align="center"><img src="assets/denoising.gif" width="92%" alt="Ten digits emerging from noise: the noisy state on top and the model's current guess of the clean digit below"></p>

<p align="center"><sub>Top: the noisy image x<sub>t</sub> at each of 50 sampling steps. Bottom: the model's prediction of the finished digit at that step. Guidance weight 2.</sub></p>

Everything here is written from scratch, including the noise schedule, the U-Net, classifier-free guidance, the DDPM and DDIM samplers and the evaluation. The model has 1.14 million parameters and was trained for 6,000 steps (100 minutes) on a laptop CPU, without a GPU.

Sample quality is judged by a separate MNIST classifier (99.6 % test accuracy) that the diffusion model never sees. Its 128-dimensional feature layer gives a Fréchet distance (FID) suited to digits, and its predictions show whether a generated digit is the class that was requested.

## Main findings

| Question | Answer, measured on 1,000 generated digits per setting |
|---|---|
| How close do samples get to real digits? | FID 6.0 with the stochastic DDPM sampler at 50 steps. Random sets of 1,000 real test digits score 7.5 ± 0.4 against the same training statistics, so by this measure the samples are as close to the training data as unseen real digits are |
| Which sampler is better at a fixed budget? | DDPM at every budget tested. With 10 network evaluations per digit, DDPM reached FID 8.3 and DDIM 17.1; DDIM levelled off at about 11.4 even with 250 steps |
| What does classifier-free guidance buy? | Label fidelity, at the cost of variety. Raising the guidance weight from 1 to 2 took class accuracy from 97.7 % to 100 % but cut within-class variety to 88 % of real digits and raised FID from 6.0 to 28.5 |
| Does the model copy training digits? | No sign of it. The median pixel distance from a generated digit to its nearest training digit was 4.45, against 4.38 for real test digits, and 0.3 % of generated digits were closer than the closest 1 % of test digits |
| How fast does quality arrive? | FID fell from 21.1 after 1,000 steps to 7.5 after 3,000 steps and 6.0 after 6,000 |

<p align="center"><img src="assets/samples.png" width="62%" alt="Twelve generated samples for each digit class"></p>
<p align="center"><sub>Twelve samples per class, DDPM with 50 steps and guidance weight 2, not selected.</sub></p>

## Method

**Forward process.** A clean digit x<sub>0</sub>, scaled to [−1, 1], is noised as x<sub>t</sub> = √ᾱ<sub>t</sub> x<sub>0</sub> + √(1 − ᾱ<sub>t</sub>) ε over T = 1,000 steps, with the cosine schedule of Nichol and Dhariwal (2021).

**Network.** A U-Net at resolutions 28, 14 and 7 with 32, 64 and 64 channels, one residual block per level on the way down and two on the way up, and self-attention at 7 × 7. The timestep enters through a sinusoidal embedding and the class through a learned embedding; both set a per-channel scale and shift inside every residual block. The final convolution starts at zero, so the untrained network predicts no noise.

**Training.** The network predicts ε with a mean-squared loss (Ho et al., 2020). The class label is replaced by a "no label" token for 10 % of examples, so the same network also learns the unconditional model needed for guidance (Ho and Salimans, 2022). AdamW was used at a peak learning rate of 5 × 10<sup>−4</sup> with 200 warm-up steps and cosine decay, batch 128 and gradient clipping at 1. Sampling uses an exponential moving average of the weights (decay 0.999). The full training state is saved every 250 steps, so an interrupted run continues where it stopped. The reported run was resumed twice this way, and its logged loss after each resume matched a separate run with the same seed to four decimal places (0.0384 at step 3,200 and 0.0374 at step 4,400).

**Samplers.** Both samplers work on any evenly spaced subsequence of the 1,000 timesteps:
- **DDPM** (ancestral) uses the re-spaced variances of Nichol and Dhariwal (2021) and adds fresh noise at every step.
- **DDIM** (Song et al., 2021) with η = 0 follows a deterministic path from the initial noise.

Both clip the predicted x<sub>0</sub> to [−1, 1] at each step. A unit test checks that each sampler returns the training image exactly when given the ideal noise predictor for a one-image data set.

**Guidance.** ε̂ = ε<sub>uncond</sub> + w (ε<sub>cond</sub> − ε<sub>uncond</sub>). With w = 1 the model is plainly conditional; with w = 0 it is unconditional, and larger w pushes samples towards what the model considers most typical of the class.

## 1. Sampler and sampling cost

<p align="center"><img src="assets/steps.png" width="66%" alt="FID against the number of denoising steps for DDPM and DDIM"></p>

| Steps (network evaluations per digit) | 5 | 10 | 20 | 50 | 100 | 250 | 1,000 |
|---|---|---|---|---|---|---|---|
| DDIM, FID | 51.4 | 17.1 | 12.9 | 11.8 | 11.3 | 11.4 | |
| DDPM, FID | | 8.3 | 7.8 | **6.0** | 6.7 | 7.5 | 6.5 |
| DDIM, requested class | 91.9 % | 96.0 % | 96.0 % | 96.1 % | 96.0 % | 95.8 % | |
| DDPM, requested class | | 98.1 % | 98.4 % | 97.7 % | 97.6 % | 97.3 % | 97.1 % |

All runs use the same weights and w = 1. From 20 steps upwards, DDPM scored between 6.0 and 7.8, while five random sets of real test digits scored between 7.1 and 8.3. Differences of this size are within sampling noise and should not be read as a ranking of step counts.

The result runs against the usual advice that DDIM is the better few-step sampler. A likely reason is the size of the model. DDIM integrates a deterministic path, so every error in the predicted noise is carried to the end, while DDPM adds fresh noise at each step, which the next denoising step partly corrects; Karras et al. (2022) describe the same effect for imperfect networks. DDIM's samples were also slightly more varied than real digits (variety 1.08 to 1.10), which fits stray strokes left on the path. Clipping the predicted x<sub>0</sub> was necessary: in a one-off check on 300 digits with DDIM at 20 steps, removing it raised FID from 20.4 to 1,875, while starting the path at t = 990 instead of 1,000 changed little (21.1).

A network evaluation on a batch of 500 digits takes about 1.2 seconds on this CPU, so 1,000 digits cost about 2.4 seconds per sampling step.

## 2. Classifier-free guidance

<p align="center"><img src="assets/guidance.png" width="96%" alt="FID, class accuracy and within-class variety against the guidance weight"></p>

| Guidance weight w | 0 (unconditional) | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|
| FID | 49.7 | **6.0** | 15.6 | 28.5 | 47.9 | 62.1 | 80.0 |
| Requested class | (11.7 %, chance) | 97.7 % | 99.7 % | 100 % | 100 % | 100 % | 100 % |
| Classifier confidence | 0.925 | 0.987 | 0.998 | 0.999 | 1.000 | 1.000 | 1.000 |
| Variety within a class (real = 100 %) | | 103 % | 92 % | 88 % | 85 % | 84 % | 85 % |

DDPM, 50 steps. Variety is the mean pairwise distance between classifier features of digits of the same class, divided by the same quantity for real test digits.

Guidance does what it promises: from w = 2 upwards every one of the 1,000 digits is the requested class. The price appears as a loss of variety, because guided digits converge on a few typical shapes (thick, upright, centred), and FID counts that narrowing as distance from the real distribution. The unconditional model (w = 0), which saw no label on only 10 % of training examples, is clearly weaker than the conditional one (FID 49.7 against 6.0).

## 3. Memorisation

<p align="center"><img src="assets/memorisation.png" width="66%" alt="Histogram of distances to the nearest training digit for generated and real test digits"></p>

A model that copies its training data would place generated digits unusually close to particular training digits. For each digit, the pixel distance (on a [0, 1] scale) to the nearest of the 60,000 training digits was computed and compared with the same distance for real test digits, which the model never saw.

| Digits | Median distance to nearest training digit | Closer than the nearest 1 % of test digits |
|---|---|---|
| Real test digits | 4.38 | 1.0 % (by definition) |
| Generated, w = 1 | 4.45 | 0.3 % |
| Generated, w = 2 | 4.34 | 1.1 % |
| Generated, w = 4 | 4.50 | 1.4 % |

The distributions overlap closely. The small rise in very close matches under strong guidance comes from plain digits such as "1", which are close to many training digits for real writers too.

## 4. Training

<p align="center"><img src="assets/training.png" width="96%" alt="Training loss and FID at checkpoints every 1,000 steps"></p>

| Training step | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 |
|---|---|---|---|---|---|---|
| FID (DDPM, 50 steps) | 21.1 | 8.9 | 7.5 | 7.0 | 6.3 | 6.0 |
| Requested class | 94.6 % | 96.5 % | 96.7 % | 97.3 % | 97.5 % | 97.7 % |

The loss flattens early, after about 1,000 steps, while sample quality keeps improving for the rest of the run. A low training loss alone is therefore a poor guide to when a diffusion model is finished.

<p align="center"><img src="assets/denoising.png" width="80%" alt="Three digits at seven points of the reverse process"></p>

## Limitations

- FID here uses features of a small MNIST classifier, so the values are not comparable with published Inception-based FID scores. FID from 1,000 samples is also biased upwards; all comparisons in this study use the same sample size.
- Generated digits score slightly better than real test digits (6.0 against 7.5) because FID is measured against the training set, which the model learned, while the test set was written by different people.
- One training run and one sampling seed per setting were used; the spread between real-digit subsets (± 0.4 FID) is the best available guide to noise.

## Reproduce

MNIST is read from Keras's `mnist.npz` file at `~/.keras/datasets/mnist.npz` (the file `keras.datasets.mnist.load_data()` creates); set `MNIST_NPZ` to use a copy elsewhere.

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m diffusion.classifier                     # judge network, about 10 minutes on CPU
python -m diffusion.train --steps 6000 --resume    # about 100 minutes on a laptop CPU; safe to restart
python -m diffusion.evaluate --part all            # several hours on CPU; finished settings are cached
python -m diffusion.evaluate --part merge
python -m diffusion.plots
pytest -q tests
```

The trained weights (`runs/unet/ema.pt`, 4.6 MB) and the judge classifier are included, so the evaluation can be repeated without training.

## Layout

```
src/diffusion/model.py       U-Net with time and class conditioning
src/diffusion/diffusion.py   cosine schedule, loss, DDPM and DDIM samplers, guidance
src/diffusion/train.py       training with weight averaging and resumable state
src/diffusion/classifier.py  independent MNIST classifier used as the judge
src/diffusion/evaluate.py    FID, class accuracy, variety and memorisation measurements
src/diffusion/plots.py       figures and the animation
tests/                       unit tests run in CI, including exact recovery by both samplers
```

## References

- Ho, J., Jain, A. and Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS*.
- Ho, J. and Salimans, T. (2022). Classifier-free diffusion guidance. *arXiv:2207.12598*.
- Karras, T., Aittala, M., Aila, T. and Laine, S. (2022). Elucidating the design space of diffusion-based generative models. *NeurIPS*.
- Nichol, A. and Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. *ICML*.
- Song, J., Meng, C. and Ermon, S. (2021). Denoising diffusion implicit models. *ICLR*.
- Heusel, M. et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *NeurIPS* (FID).
