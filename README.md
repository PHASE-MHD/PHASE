<p align="center">
  <img src="assets/branding/phase-logo-primary-1600-white.png" width="330" alt="PHASE">
</p>

<h1 align="center">Multi-Regime Modeling of Incompressible Magnetohydrodynamics</h1>
<p align="center">Radhika Achikanath Chirakkara · Rajdeep Haldar · Zezheng Song · Jiequn Han</p>
<p align="center">
  <a href="https://iclr.cc/Conferences/2027"><img src="https://iclr.cc/static/core/img/ICLR-logo.svg" height="28" alt="International Conference on Learning Representations"></a>
  &nbsp; <strong>Accepted at <a href="https://iclr.cc/Conferences/2027">ICLR 2027</a></strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.37609">📄 Paper</a> &nbsp;·&nbsp;
  <a href="#research-video">▶ Video (1:51)</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/phaseMHD">🤗 Models</a> &nbsp;·&nbsp;
  <a href="docs/README.md">📖 Guides</a> &nbsp;·&nbsp;
  <a href="#citation">🔖 Cite PHASE</a>
</p>

How do a conducting fluid and its magnetic field change as turbulence develops? **PHASE predicts both fields from an initial state.** For two-dimensional incompressible magnetohydrodynamics (MHD), one trained operator can handle multiple Reynolds numbers, including values it never saw during training.

**Get started** · [Choose a checkpoint](#choose-a-checkpoint) · [Install PHASE](#install) · [Evaluate a model](docs/evaluation.md) · [Visualize results](docs/visualization.md)

## Research video

https://github.com/user-attachments/assets/9384b27a-0ffd-40c5-9c88-60aa16b40ff4

[Download the video (MP4, 7.8 MB)](https://raw.githubusercontent.com/PHASE-MHD/PHASE/main/assets/phase.mp4)

## PHASE framework

![PHASE adapts POSEIDON with Reynolds-number conditioning to predict velocity and magnetic fields. Conditional diffusion corrects the forecast, and Helmholtz projection keeps both fields divergence-free.](assets/phase-framework.png)

## What changes when the flow regime changes?

At **Re = Rm = 800**, a regime held out during training, multi-regime PHASE reduces the aggregate relative L² error on velocity and magnetic fields by **63%** compared with single-regime PHASE (0.114 → 0.042).

| Decaying turbulence | DINO | Single-regime PHASE | Multi-regime PHASE |
|:---|---:|---:|---:|
| Re = Rm = 1000 | 0.283 | 0.067 | **0.028** |
| Re = Rm = 800 · unseen | 0.287 | 0.114 | **0.042** |

[Table 3 of the paper](https://arxiv.org/pdf/2609.37609) reports these primary-field errors (P). Lower is better. The paper also evaluates vorticity, current density, energy spectra and field distributions.

## How PHASE works

1. **Transfer a fluid model.** Extend the pretrained POSEIDON transformer to read and predict magnetic fields alongside velocity.
2. **Condition on the regime.** Use the Reynolds numbers to adapt the operator to different levels of viscosity and magnetic diffusion.
3. **Preserve physical structure.** Train with vorticity and current-density losses and use Helmholtz projection to enforce divergence-free fields.
4. **Refine the forecast.** A conditional diffusion model estimates the residual error. Add the correction to the trajectory and project again.

## Choose a checkpoint

| Research goal | Checkpoint |
|:---|:---|
| Predict decaying turbulence across Reynolds numbers | [PHASE · Multi-regime](https://huggingface.co/phaseMHD/PHASE-Turbulence-MR) |
| Study turbulence at Re = Rm = 1000 | [PHASE · Single-regime](https://huggingface.co/phaseMHD/PHASE-Turbulence-SR-Re1000) |
| Follow the roll-up of a shear layer | [PHASE · Kelvin–Helmholtz](https://huggingface.co/phaseMHD/PHASE-KH-MR) |
| Compare against the turbulence baseline | [DINO · Re = 1000](https://huggingface.co/phaseMHD/DINO-Re1000) |

## Install

PHASE requires Python 3.11. Create the pinned environment and install the
package from the repository root:

```bash
git clone https://github.com/PHASE-MHD/PHASE.git
cd PHASE
conda env create -f environments/phase-cuda121.yml
conda activate phase
python -m pip install -e .
```

## Workflows

- Generate MHD trajectories with [MHD_DataGeneration](MHD_DataGeneration/README.md).
- Convert data and fit training-only statistics using the
  [preprocessing guide](docs/preprocessing.md).
- Reproduce the tFNO and DINO baselines, model ablations, decaying-turbulence
  PHASE models, and Kelvin--Helmholtz PHASE models through
  [docs/README.md](docs/README.md).
- Run held-out-test [evaluation](docs/evaluation.md) and
  [visualization](docs/visualization.md).

Canonical YAML files under [configs](configs/README.md) define every model,
dataset split, normalization, loss, optimizer, warm start, and checkpoint
selection rule.

After preprocessing, start a single-regime scOT training run with the following configuration. Replace both paths with your local directories.

```bash
export DATA_ROOT=/path/to/prepared/data
export OUTPUT_ROOT=/path/to/outputs

python scripts/train_scot.py \
  --config configs/turbulence/single_re/scot_re1000.yaml
```

Training data and model checkpoints are external artifacts and are not tracked
in Git.

## Development check

```bash
python -m compileall -q src scripts
python -m pip install -e ".[dev]"
python -m build
```

PHASE is released under the [MIT License](LICENSE). Adapted third-party
components are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you use PHASE, please cite the paper accepted at **ICLR 2027**. The entry below cites the 2026 arXiv preprint.

[📄 Read the PDF](https://arxiv.org/pdf/2609.37609) · [🔖 Citation file](CITATION.cff) · [📚 Download BibTeX](https://raw.githubusercontent.com/PHASE-MHD/PHASE/main/phase.bib)

```bibtex
@article{chirakkara2026phase,
  title = {{PHASE}: Multi-Regime Modeling of Incompressible Magnetohydrodynamics},
  author = {Radhika Achikanath Chirakkara and Rajdeep Haldar and Zezheng Song and Jiequn Han},
  journal = {arXiv preprint arXiv:2609.37609},
  year = {2026}
}
```
