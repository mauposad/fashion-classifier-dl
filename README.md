# Fashion-MNIST: Is It the Convolutions, or the Bottleneck?

[![CI](https://github.com/mauposad/fashion-classifier-dl/actions/workflows/ci.yml/badge.svg)](https://github.com/mauposad/fashion-classifier-dl/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mauposad/fashion-classifier-dl/blob/main/notebooks/train_on_colab.ipynb)

**[View the interactive report →](https://mauposad.github.io/fashion-classifier-dl/)**

A university deep-learning lab compared two models on Fashion-MNIST, 3-fold stratified CV, a random
search over L2 strength, and a CLIP zero-shot baseline:

- **Model A**, a 3,999-parameter dense network (784 → 5 → 4 → 10).
- **Model B**, a regularized, augmented CNN.

The CNN won by a wide margin. This repository rebuilds the lab as a tested, reproducible pipeline,
then runs the controls the lab skipped to find out *why* it won.

## TL;DR

| Model | Params | CV accuracy (3-fold) | Test accuracy | Test accuracy, 3 seeds | Lab notebook (test) |
|---|---:|---:|---:|---:|---:|
| Model A · dense 5-4 | 3,999 | 0.676 ± 0.105 | 0.566 | 0.662 ± 0.100 | 0.704 |
| Model B · CNN, default L2 | 220,874 | 0.852 ± 0.026 | 0.838 | 0.834 ± 0.003 | 0.858 |
| Model B · CNN, tuned L2 | 220,874 | — | 0.850 | 0.866 ± 0.014 | 0.859 |
| *MLP 256-128 (extension)* | 235,146 | **0.872 ± 0.002** | **0.869** | — | — |
| *CNN, no augmentation (extension)* | 220,874 | **0.902 ± 0.013** | — | — | — |
| *CLIP ViT-B/32, zero-shot (lab setup / best variant)* | — | — | 0.615 / **0.725** | — | 0.615 |

*All models trained 5 epochs (as in the lab), batch 128, Adam, seed 2027. The main run used a Colab T4 GPU;
the [report](https://mauposad.github.io/fashion-classifier-dl/) compares it with an independent full CPU run.*

**Key findings**

1. **The lab's conclusion holds.** Model B beats Model A by 17.6 pp in CV and 28.3 pp on the test set.
   Model A is unstable: retraining it with three seeds gives test accuracies from 0.566 to 0.766. The
   notebook's 0.704 falls inside that range.
2. **Most of the gap is the bottleneck, not the convolutions.** A plain dense MLP with ordinary layer
   sizes (256 and 128 units) scores 19.6 pp above Model A in CV, and edges out the 5-epoch CNN. Squeezing
   784 pixels through 5 then 4 units throws away most of the image.
3. **At 5 epochs, augmentation costs accuracy.** The same CNN without random flips, rotations and shifts
   scores 5.0 pp higher in CV (0.902 vs. 0.852). Augmentation is a regularizer that pays off over long
   training, and five epochs are not enough.
4. **The L2 search found noise.** The five candidates span 2.2 pp of CV accuracy against a 1.4 pp
   fold-to-fold SD. Three independent runs (the notebook, CPU, GPU) each picked a different winner
   (1.1e-5, 3.5e-4, 9.8e-4). "Tuned − default" on the test set flips sign between runs.
5. **The errors are upper-body garments.** Shirt is the hardest class (F1 0.62). The top confusions are
   Pullover → Shirt, Pullover → Coat and T-shirt → Shirt, whose average images are almost identical
   (cosine similarity 0.987 for Coat vs. Shirt). The CNN's mean confidence is 89% when right and 63% when
   wrong, so a confidence threshold is a usable review flag.
6. **CLIP's zero-shot score is mostly a preprocessing problem.** The lab's setup reproduces exactly
   (61.5% on all 10,000 test images). Inverting the images to dark-on-light, like the product photos
   CLIP learned from, and naming the domain in the prompt lifts it to 72.5% with no training.

> **Caveat.** Every comparison uses the lab's 5-epoch budget except the learning curves, so "better"
> means "better at 5 epochs". With 30 epochs the no-augmentation CNN still leads (0.900 test), but the
> augmented CNN's validation accuracy swings by several points from epoch to epoch. GPU kernels are not
> bit-for-bit deterministic, so individual numbers move by up to a few points between runs. The
> qualitative findings above held in both full runs (GPU and CPU).

## Results

<p align="center">
  <img src="reports/figures/cv_comparison.png" width="760" alt="Cross-validated accuracy per fold for Model A, Model B, the MLP and the no-augmentation CNN">
</p>

<p align="center">
  <img src="reports/figures/learning_curves.png" width="760" alt="Validation accuracy over 30 epochs for four models, with the lab's 5-epoch stopping point marked">
</p>

<details>
<summary><b>Test accuracy, L2 search, errors and CLIP</b></summary>

<img src="reports/figures/test_accuracy.png" alt="Test accuracy per model, with the notebook's values and seed repeats">
<img src="reports/figures/l2_search.png" alt="Mean CV accuracy ± 1 SD per L2 candidate">
<img src="reports/figures/confusion_cnn_tuned.png" alt="Confusion matrix of the tuned CNN on the test set">
<img src="reports/figures/per_class_f1.png" alt="Per-class F1 on the test set for each model">
<img src="reports/figures/misclassified.png" alt="The tuned CNN's most confident mistakes">
<img src="reports/figures/clip_accuracy.png" alt="CLIP zero-shot accuracy for two prompts on raw and inverted images">

</details>

## Data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research, MIT license) has
60,000 training and 10,000 test images: 28 × 28 grayscale, ten perfectly balanced clothing classes. It
is downloaded via `keras.datasets` on first run and validated (shapes, dtypes, label range, class balance).

## Pipeline

```mermaid
flowchart LR
    A[ingest<br/><sub>download + validate</sub>] --> B[eda<br/><sub>stats + figures</sub>]
    B --> C[train<br/><sub>CV · L2 search · test · seeds · 30-epoch curves</sub>]
    C --> D[report<br/><sub>static HTML</sub>]
    A --> K[clip<br/><sub>optional zero-shot</sub>]
    K --> D
    B -.-> E[(reports/eda.json<br/>figures/eda/)]
    C -.-> R[(reports/results.json<br/>figures/)]
    K -.-> L[(reports/clip.json)]
    D -.-> H[(docs/index.html)]
```

Every fit is cached on disk, keyed by a hash of its model, hyperparameters, data sizes and seed.
An interrupted run resumes where it stopped, and adding an experiment to
[`configs/pipeline.toml`](configs/pipeline.toml) trains only the new piece.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mauposad/fashion-classifier-dl.git
cd fashion-classifier-dl
make install          # .venv + pip install -e ".[dev]"

make quick            # 1-epoch smoke run of every stage on a small subsample
make pipeline         # full run: ~20 min on a T4 GPU, well over an hour on a laptop CPU
make install-clip && make clip   # optional CLIP stage
```

Or drive the CLI directly:

```bash
fashion-dl                         # all stages
fashion-dl train report            # selected stages
fashion-dl all --quick             # smoke run
fashion-dl all --cache-dir /path   # keep the fit cache elsewhere (e.g. Google Drive)
```

### Run it on a free GPU

[`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) runs the same pipeline on Colab:
open it with the badge above, keep the T4 runtime and **Run all**. The fit cache lives in your Google
Drive, so a disconnect costs nothing; rerun and it resumes. Results land in `MyDrive/fashion-dl/output/`.

## Project structure

```
├── configs/pipeline.toml        # seed, epochs, CV folds, L2 search, extensions
├── src/fashion_dl/
│   ├── data.py                  # download, validate, scale, one-hot
│   ├── models.py                # Model A, Model B (CNN), MLP builders
│   ├── experiments.py           # stratified folds, cached fit-and-score, CV
│   ├── metrics.py               # accuracy, AUC, per-class P/R/F1, top confusions
│   ├── clip.py                  # CLIP zero-shot prompts and inference
│   ├── reference.py             # the original notebook's numbers, for comparison
│   ├── plots.py                 # matplotlib figures
│   ├── config.py · cli.py       # TOML → typed config; `fashion-dl` entry point
│   └── pipeline/                # ingest · eda · train · clip · report stages
├── notebooks/train_on_colab.ipynb
├── tests/                       # pytest on a tiny synthetic split, no download needed
├── reports/                     # committed results.json, clip.json, eda.json, figures,
│                                #   replications/ (independent reruns)
└── docs/                        # generated static report (GitHub Pages)
```

## Testing

```bash
make test    # 35 tests: data validation, architectures and parameter counts, fold
             # stratification, cache keys, config, CLIP helpers, end-to-end pipeline run
make lint    # ruff check + ruff format --check
```

CI runs both on every push.

## Next steps

- **Augmentation with a real budget.** Train the augmented and plain CNNs to convergence with early
  stopping and a learning-rate schedule.
- **A specialist for upper-body garments.** Add a second-stage classifier for T-shirt / Pullover /
  Coat / Shirt, or route low-confidence predictions to review.
- **Tune what matters.** Learning rate and epoch count move accuracy far more than L2 does here.
- **Few-shot CLIP.** A linear probe on CLIP image features would show how much of the gap to the CNN
  comes from the zero-shot setup.

## License

[MIT](LICENSE). Fashion-MNIST © Zalando SE, MIT license.
