<p align="center">
  <img src="assets/branding/phase-logo-primary-1600-white.png" width="330" alt="PHASE">
</p>

<h1 align="center">Multi-Regime Modeling of Incompressible Magnetohydrodynamics</h1>
<p align="center">Radhika Achikanath Chirakkara · Rajdeep Haldar · Zezheng Song · Jiequn Han</p>
<p align="center">
  <img alt="Accepted at ICLR 2027" src="https://img.shields.io/badge/ICLR_2027-Accepted-097D80?style=flat-square">
  <a href="https://arxiv.org/abs/2609.37609"><img alt="Read the paper" src="https://img.shields.io/badge/arXiv-2609.37609-B53249?style=flat-square"></a>
  <a href="https://huggingface.co/phaseMHD"><img alt="Hugging Face checkpoints" src="https://img.shields.io/badge/Hugging_Face-4_models-FFCA49?style=flat-square"></a>
  <a href="https://raw.githubusercontent.com/PHASE-MHD/PHASE/main/assets/phase.mp4"><img alt="Watch the 1 minute 51 second overview" src="https://img.shields.io/badge/Watch-1m_51s-305CCB?style=flat-square"></a>
</p>

How do a conducting fluid and its magnetic field change as turbulence develops? **PHASE predicts both fields from an initial state.** For two-dimensional incompressible magnetohydrodynamics (MHD), one trained operator can handle multiple Reynolds numbers, including values it never saw during training.

[**▶ Watch the research overview**](https://raw.githubusercontent.com/PHASE-MHD/PHASE/main/assets/phase.mp4) · [Get the models](#choose-a-checkpoint) · [Run experiments](#install) · [Cite PHASE](#citation)

[![PHASE adds a diffusion correction to the predicted trajectory and projects the result back to divergence-free fields.](assets/overview.png)](https://raw.githubusercontent.com/PHASE-MHD/PHASE/main/assets/phase.mp4)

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

**Accepted at ICLR 2027.** The [preprint](https://arxiv.org/abs/2609.37609) is available on arXiv.

```bibtex
@article{chirakkara2026phase,
  title = {{PHASE}: Multi-Regime Modeling of Incompressible Magnetohydrodynamics},
  author = {Achikanath Chirakkara, Radhika and Haldar, Rajdeep and Song, Zezheng and Han, Jiequn},
  journal = {arXiv preprint arXiv:2609.37609},
  year = {2026}
}
```
