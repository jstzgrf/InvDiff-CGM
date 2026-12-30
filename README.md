<div align="center">

# InvDiff-CGM

### Invertible Diffusion for Low-Memory Channel Gain Map Construction in Wireless Communication Networks

[![IEEE Communications Letters](https://img.shields.io/badge/IEEE%20Commun.%20Lett.-2026-00629B.svg)](https://doi.org/10.1109/LCOMM.2026.3683894)
[![arXiv](https://img.shields.io/badge/arXiv-2604.11255-b31b1b.svg)](https://arxiv.org/abs/2604.11255)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-jstzgrf%2FInvDiff--CGM-FFD21E.svg)](https://huggingface.co/jstzgrf/InvDiff-CGM)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Ruifeng Gao**<sup>1</sup>, **Sen Li**<sup>1</sup>, **Jue Wang**<sup>2</sup>, **Qiuming Zhu**<sup>3</sup>, and **Shu Sun**<sup>4</sup>

<sup>1</sup>School of Transportation and Civil Engineering, Nantong University, China  
<sup>2</sup>School of Information Science and Technology, Nantong University, China  
<sup>3</sup>College of Electronic and Information Engineering, Nanjing University of Aeronautics and Astronautics, China  
<sup>4</sup>School of Information Science and Electronic Engineering, Shanghai Jiao Tong University, China

**Official PyTorch Implementation**  
[Paper (IEEE Xplore)](https://doi.org/10.1109/LCOMM.2026.3683894) · [Preprint (arXiv)](https://arxiv.org/abs/2604.11255) · [Hugging Face Weights](https://huggingface.co/jstzgrf/InvDiff-CGM) · [Pretrained Weights](#pretrained-weights) · [BibTeX Citation](#citation)

</div>

---

## Overview

**InvDiff-CGM** is a dual-invertible diffusion framework for high-fidelity **Channel Gain Map (CGM)** construction—also widely studied as **Radio Map Estimation (RME)**, **path-loss map prediction**, **spectrum cartography**, and **Channel Knowledge Maps (CKMs)** in 6G environment-aware wireless networks—from sparse observations and 2D urban environmental priors under tight GPU memory budgets.

Conventional unrolled diffusion solvers for radio map construction cache intermediate activations across both network layers and diffusion steps, resulting in $\mathcal{O}(T)$ training memory scaling that typically requires multi-GPU clusters (e.g., 4×A100) and prohibits edge-side adaptation. InvDiff-CGM resolves this bottleneck through three core designs:

1. **Multi-step Invertible Iterative Sampler**: Reformulates deterministic DDIM denoising with orthogonal data-consistency projection ($\mathcal{A}\mathcal{A}^{\mathsf{T}} = \mathbf{I}$, $\eta = 1$) into mathematically invertible coupling steps, reconstructing intermediate states on the fly during back-propagation.
2. **Prior-Informed Invertible U-Net Noise Estimator**: Adapts a pruned 2-down / 2-up Stable Diffusion v1.5 U-Net (`conv_in`: $4 \to 12$ channels) by wrapping computationally heavy residual, self-attention, and injector layers in reversible modules, achieving near-constant $\mathcal{O}(1)$ peak training memory (**85.59% peak VRAM reduction** at $T=3$).
3. **Multi-Scale Prior-Informed Injector**: Continuously fuses image-domain representations and measurement back-projections $\mathcal{A}^{\mathsf{T}}(\mathbf{Y})$ across U-Net feature resolutions while conditioning the backbone on urban geometry priors $\mathbf{C} = (\mathbf{C}_b, \mathbf{c}_s)$ to preserve sharp building-induced shadowing boundaries.

<p align="center">
  <img src="assets/framework.png" width="92%" alt="Overview of InvDiff-CGM"/>
</p>

## Highlights

- **State-of-the-Art RME / CGM Fidelity**: Reaches **38.02 dB PSNR**, **0.9634 SSIM**, **0.00196 NMSE**, and **0.0123 RMSE** on the unseen-city test split of RadioMap3DSeer (verified open-source checkpoint: `38.17 dB` PSNR / `0.9638` SSIM / `0.001925` NMSE over all 8,080 test maps), achieving a **+1.83 dB PSNR** gain over RadioDiff-<i>k</i><sup>2</sup> (`36.19 dB`) and outperforming RadioDiff (`35.52 dB`), RadioDiff-Flux (`35.37 dB`), RadioDiff-Inverse (`33.23 dB`), RadioUNet (`28.79 dB`), and RME-GAN (`23.68 dB`).
- **Near-Constant $\mathcal{O}(1)$ Training Memory (85.59% VRAM Reduction)**: Reduces peak training GPU memory at $T=3$ from `49.0 GB` to **`6.9 GB`** (independently verified at `6.44 GB` vs. `>39.5 GB` CUDA OOM on a single A100-40GB), enabling full end-to-end training on a **single GPU** instead of the **4×A100 cluster** required by prior RadioDiff baselines.
- **Zero-Overhead Inference & Single-GPU Online Adaptation**: Constructs $256 \times 256$ urban path-loss maps in **`0.15 s/map`** (`0.80 GB` peak VRAM at `BS=1`, matching the non-invertible baseline) and supports online fine-tuning on 50 unseen maps (`38.19 dB` in `263.7 s` on a single RTX 4090; verified `38.13 dB` in `67.1 s` at `6.44 GB` peak VRAM on A100), where non-invertible diffusion encounters OOM.
- **Self-Contained Open-Source Release**: Provides clean PyTorch code alongside FP32 (`440.4 MB`) and FP16 (`220.5 MB`) pretrained weights with the exact orthonormal sampling operator $\mathbf{\Phi}$ bundled inside—enabling one-command reproduction of Table I, Table II, and Section IV-C without downloading Stable Diffusion v1.5 for evaluation.

---

## Main Results

### Quantitative Comparison on RadioMap3DSeer (Table I)

| Method | PSNR (dB) ↑ | SSIM ↑ | NMSE ↓ | RMSE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| RadioUNet | 28.79 | 0.8671 | 0.01308 | 0.0318 |
| RME-GAN | 23.68 | 0.7289 | 0.12487 | 0.0982 |
| RadioDiff | 35.52 | 0.9435 | 0.00410 | 0.0191 |
| RadioDiff-<i>k</i><sup>2</sup> | 36.19 | 0.9461 | 0.00274 | 0.0161 |
| RadioDiff-Inverse | 33.23 | 0.9159 | 0.00519 | 0.0210 |
| RadioDiff-Flux | 35.37 | 0.9400 | 0.00329 | 0.0177 |
| **InvDiff-CGM (Ours)** | **38.02** | **0.9634** | **0.00196** | **0.0123** |

<p align="center">
  <img src="assets/qualitative.png" width="72%" alt="Qualitative comparison on RadioMap3DSeer"/>
</p>

### Peak Training GPU Memory Utilization (Table II)

| Steps ($T$) | Invertible (GB) | Non-Invertible (GB) | Memory Reduction |
| :---: | :---: | :---: | :---: |
| 1 | **5.2** | 16.7 | 68.69% |
| 2 | **6.9** | 33.3 | 79.30% |
| 3 | **6.9** | 49.0 | **85.59%** |

- **Inference latency**: `0.15 s/map` (identical to the non-invertible baseline).
- **Online adaptation (Section IV-C)**: Fine-tuning on 50 unseen maps at batch size 4 completes in `263.7 s` and improves PSNR to `38.19 dB` on a single RTX 4090 (48 GB), whereas the non-invertible baseline fails with CUDA OOM.

---

## Repository Structure

```text
InvDiff-CGM/
├── assets/
│   ├── framework.png                  # Fig. 1: InvDiff-CGM framework overview
│   └── qualitative.png                # Fig. 2: Qualitative comparison on RadioMap3DSeer
├── invdiff/
│   ├── __init__.py
│   ├── backprop.py                    # RevModule, RevBackProp, and non-invertible baseline toggle
│   ├── forward.py                     # Pruned SD v1.5 U-Net dual-stream forward hooks
│   ├── model.py                       # InvDiffCGM, Step, Injector, strict checkpoint loader
│   ├── operators.py                   # Orthogonal block sampling operator (A, A^T) & pixel mask
│   ├── dataset.py                     # Scene-disjoint RadioMap3DSeer dataset loader
│   └── metrics.py                     # Float64-safe PSNR, SSIM, NMSE, RMSE
├── scripts/
│   └── export_clean_weights.py        # Export compact inference-only weights with bundled Phi
├── train.py                           # End-to-end training on RadioMap3DSeer (T=3, L1, AMP)
├── eval.py                            # Quantitative evaluation & qualitative figure export
├── profile_memory.py                  # Isolated-subprocess Table II VRAM & Sec. IV-C profiler
├── adapt_online.py                    # Reproduce Section IV-C 50-map online adaptation
├── CITATION.cff                       # GitHub citation metadata (one-click "Cite this repository")
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/jstzgrf/InvDiff-CGM.git
cd InvDiff-CGM

conda create -n invdiff python=3.10 -y
conda activate invdiff

# Install PyTorch matching your CUDA version (https://pytorch.org/get-started/locally/)
pip install torch torchvision

# Install remaining dependencies
pip install -r requirements.txt
```

> **Note**: `invdiff/model.py` loads only `UNet2DConditionModel` from Stable Diffusion v1.5 (rather than `StableDiffusionPipeline`), which avoids unnecessary text-encoder/VAE downloads and prevents `transformers>=5.0` import incompatibilities.

---

## Dataset Preparation

We evaluate InvDiff-CGM on the public **RadioMap3DSeer** dataset ([IEEE DataPort, DOI: 10.21227/0gtx-6v30](https://dx.doi.org/10.21227/0gtx-6v30)), consisting of 701 urban maps $\times$ 80 transmitter locations (56,080 path-loss maps at 3.5 GHz, $256 \times 256$ resolution, $1\ \text{m}^2/\text{pixel}$).

Extract the archive so the directory matches:

```text
/path/to/RadioMap3DSeer/
├── gain/                     # 0_0.png ... 700_79.png (ground-truth path-loss maps)
└── png/
    ├── buildingsWHeight/     # 0.png ... 700.png (building height prior C_b)
    ├── buildings_complete/   # 0.png ... 700.png (optional binary building mask)
    ├── antennasWHeight/      # 0_0.png ... 700_79.png (BS position & height c_s)
    └── antennas/             # 0_0.png ... 700_79.png (optional binary BS location)
```

Default scene-disjoint split:
- **Train**: maps `0–499` (40,000 samples)
- **Validation**: maps `500–599` (8,000 samples)
- **Test**: maps `600–700` (8,080 samples)

---

## Pretrained Weights

| Checkpoint | Dataset | Steps ($T$) | Sampling Operator | Size | SHA-256 (prefix) | Download |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `invdiff_cgm_radiomap3dseer_ep50.pth` (FP32) | RadioMap3DSeer | 3 | Orthogonal block CS ($B=32, R=0.10$, bundled $\mathbf{\Phi}$) | 440.4 MB | `5d64c63f...11fec217` | [GitHub Release](https://github.com/jstzgrf/InvDiff-CGM/releases/download/v1.0.0/invdiff_cgm_radiomap3dseer_ep50.pth) · [Hugging Face](https://huggingface.co/jstzgrf/InvDiff-CGM/resolve/main/invdiff_cgm_radiomap3dseer_ep50.pth) |
| `invdiff_cgm_radiomap3dseer_ep50_fp16.pth` (FP16) | RadioMap3DSeer | 3 | Orthogonal block CS ($B=32, R=0.10$, bundled $\mathbf{\Phi}$) | 220.5 MB | `1bc3f231...316cce4a` | [GitHub Release](https://github.com/jstzgrf/InvDiff-CGM/releases/download/v1.0.0/invdiff_cgm_radiomap3dseer_ep50_fp16.pth) · [Hugging Face](https://huggingface.co/jstzgrf/InvDiff-CGM/resolve/main/invdiff_cgm_radiomap3dseer_ep50_fp16.pth) |

Both checkpoints are mirrored on Hugging Face Hub at [jstzgrf/InvDiff-CGM](https://huggingface.co/jstzgrf/InvDiff-CGM). Full SHA-256 checksums for verification:
- `invdiff_cgm_radiomap3dseer_ep50.pth`: `5d64c63fa11a1d5e135132a447e213d9a90484a0ef57019776cffd7211fec217`
- `invdiff_cgm_radiomap3dseer_ep50_fp16.pth`: `1bc3f231a57a4a2a45e8c11ce320a36b2a25adc5cc05aa3e08d7f03c316cce4a`

> **Note on the Orthogonal Sampling Operator $\mathcal{A}$**: Consistent with Section III-B-2 and Eq. (5) ($\mathcal{A}\mathcal{A}^{\mathsf{T}} = \mathbf{I}$, $\mathcal{A}^{\mathsf{T}} = \mathcal{A}^{\dagger}$), the released checkpoint is trained end-to-end with an orthonormal block-based sensing matrix $\mathbf{\Phi} \in \mathbb{R}^{1024 \times 103}$ ($32 \times 32$ blocks at a $10\%$ measurement ratio) evaluated on 101 strictly unseen test cities (maps `600–700`, 8,080 maps). For self-contained reproducibility, the exact orthonormal matrix `phi_matrix` (~412 KB, FP32) is bundled directly inside the released `.pth` checkpoint and loaded automatically by `eval.py` and `adapt_online.py`. To train or evaluate with point-wise random spatial observation masks (e.g., MDT drive-test sampling where the mask varies per map), pass `--operator pixel_mask --cs_ratio 0.10`.

> To export a compact inference-only checkpoint (stripping optimizer states and bundling `phi_matrix`) from your own training run, use:
> ```bash
> python scripts/export_clean_weights.py \
>     --input outputs/invdiff_cgm/checkpoint_epoch_50.pth \
>     --output checkpoints/invdiff_cgm_radiomap3dseer_ep50.pth
> ```

---

## Quick Start

### 1. Evaluation & Qualitative Visualization (Table I & Fig. 2)

Evaluation instantiates the U-Net architecture directly from config and loads all weights and the bundled orthonormal sensing matrix `phi_matrix` strictly from `--checkpoint` (no Stable Diffusion download or external matrix file required):

```bash
python eval.py \
    --data_dir /path/to/RadioMap3DSeer \
    --checkpoint checkpoints/invdiff_cgm_radiomap3dseer_ep50.pth \
    --output_dir outputs/eval \
    --num_vis 8
```

### 2. Training from Pretrained SD v1.5 U-Net

```bash
python train.py \
    --data_dir /path/to/RadioMap3DSeer \
    --sd_model_path stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --output_dir outputs/invdiff_cgm \
    --T 3 \
    --operator block_cs \
    --block_size 32 \
    --cs_ratio 0.10 \
    --batch_size 4 \
    --epochs 50 \
    --lr 1e-4 \
    --milestones 25 38
```

> Point-wise random spatial mask sampling is also supported for custom experiments via `--operator pixel_mask --cs_ratio 0.10`.

### 3. Peak GPU Memory & Latency Profiling (Table II & Section IV-C)

Runs each `(T, invertible)` trial in an isolated subprocess on any CUDA GPU without downloading datasets or pretrained weights:

```bash
python profile_memory.py \
    --steps 1 2 3 \
    --train_batch_size 4 \
    --iter_batch_size 2 \
    --output_json outputs/profile_summary.json
```

### 4. Online Adaptation on 50 Unseen Maps (Section IV-C)

```bash
# Invertible (succeeds with low peak VRAM)
python adapt_online.py \
    --data_dir /path/to/RadioMap3DSeer \
    --checkpoint checkpoints/invdiff_cgm_radiomap3dseer_ep50.pth \
    --num_adapt_maps 50 \
    --batch_size 4

# Non-invertible baseline (reproduces OOM bottleneck under the same budget)
python adapt_online.py \
    --data_dir /path/to/RadioMap3DSeer \
    --checkpoint checkpoints/invdiff_cgm_radiomap3dseer_ep50.pth \
    --num_adapt_maps 50 \
    --batch_size 4 \
    --no_invertible
```

### 5. Ablation Studies (Section IV-B)

- **Without multi-scale prior-informed injector (Fig. 3)**: append `--no_injector` to `train.py` or `eval.py` (retains only the final global data-consistency projection).
- **Without invertible backpropagation (Table II)**: append `--no_invertible` to `train.py` or `profile_memory.py`.

---

## Citation

If you use this codebase, pretrained weights, or experimental setup in your research or benchmark comparisons, please cite our *IEEE Communications Letters* paper:

### BibTeX

```bibtex
@article{gao2026invdiff,
  author  = {Gao, Ruifeng and Li, Sen and Wang, Jue and Zhu, Qiuming and Sun, Shu},
  title   = {Invertible Diffusion for Low-Memory Channel Gain Map Construction in Wireless Communication Networks},
  journal = {IEEE Communications Letters},
  year    = {2026},
  volume  = {30},
  pages   = {1681--1685},
  doi     = {10.1109/LCOMM.2026.3683894}
}
```

### IEEE Plain-Text Reference

> R. Gao, S. Li, J. Wang, Q. Zhu, and S. Sun, "Invertible Diffusion for Low-Memory Channel Gain Map Construction in Wireless Communication Networks," *IEEE Communications Letters*, vol. 30, pp. 1681–1685, 2026, doi: 10.1109/LCOMM.2026.3683894.

You can also click the **"Cite this repository"** button on the GitHub sidebar (defined in [CITATION.cff](CITATION.cff)). Preprint available at [arXiv:2604.11255](https://arxiv.org/abs/2604.11255).

---

## Acknowledgements

This codebase builds upon the [RadioMap3DSeer](https://dx.doi.org/10.21227/0gtx-6v30) dataset, the [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) U-Net backbone via Hugging Face `diffusers`, and reversible-network concepts from [Re2TAL](https://github.com/happyharrycn/Re2TAL) and [IDM](https://github.com/Guaishou74851/IDM).

## License

This project is released under the [MIT License](LICENSE).
