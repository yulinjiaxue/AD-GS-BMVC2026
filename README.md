<div align="center">

# AD-GS: Anatomical Density-guided 3D Gaussian Splatting for Sparse-View CBCT Reconstruction

**BMVC 2026**

[![Paper](https://img.shields.io/badge/BMVC-2026-blue)](https://bmvc2026.org/)
[![Python](https://img.shields.io/badge/python-3.9+-green.svg)]()
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2F12.1-orange.svg)]()
[![License](https://img.shields.io/badge/license-Inria-blue.svg)](LICENSE.md)

A 3D Gaussian Splatting framework with **attenuation-aware MCMC densification** and **MedSAM-based semantic regularization** for sparse-view dental CBCT reconstruction.

</div>

![teaser](assets/teaser.png)

> AD-GS achieves superior fidelity and sharper details than both the 3DGS-based method R²-Gaussian and the classical analytical method FDK in sparse (30 views) CBCT reconstruction.

---

## Highlights

- **Attenuation-guided MCMC sampling (ADS).** Replaces the heuristic "clone-and-split" densification of standard 3DGS with a Markov Chain Monte Carlo birth-death process whose proposal distribution is biased by the current Gaussian density field. Primitives are progressively concentrated in high-attenuation regions (enamel, cortical bone) where clinically meaningful geometry lives.
- **MedSAM-based semantic regularization (SSR).** Adds a cosine-distance loss in the 352-dim feature space of a frozen MedSAM2 image encoder. The encoder is a *zero-shot* prior — no manual segmentation labels, no task-specific training — and injects multi-view anatomical consistency beyond the raw projection residual.
- **Phased optimization.** Geometry is built first under L1+SSIM+TV+isotropic losses, then SSR is activated after ~20k iterations to refine boundary connectivity without destabilising coarse structure.
- **15× faster than NeRF.** ~27 minutes per case on an RTX 4090, vs >7 hours for SAX-NeRF, while improving DSC/NSD/clDice/ASSD across 20/30/50 view settings on ToothFairy3.

## Method Overview

![pipeline](assets/pipeline.png)

The reconstruction pipeline: sparse-view projections → FDK initialization → Radiative Gaussians (Beer–Lambert) → Anatomical Density-guided MCMC sampling (ADS) → MedSAM-based semantic regularization (SSR) → attenuation volume. See `paper.pdf` in the submission package for the full description.

## Why does SSR help?

![sam_features](assets/sam_features.png)

PCA visualisation of zero-shot MedSAM2 features. The first three principal components, mapped to RGB, delineate clear dental structures and boundaries, providing a structural prior that is more sensitive to anatomical continuity than raw pixel-level intensity losses.

## Qualitative Results

![comparison](assets/comparison.png)

Reconstruction under different numbers of views. AD-GS is closest to the ground truth, especially in regions containing hard tissue. Baselines from left to right: GT, **Ours**, R²-Gaussian, FDK.

![results](assets/results.png)

Downstream tooth segmentation on the reconstructed CBCT volume. Side and frontal views of segmentation results obtained from different CBCT reconstructions. Surface-to-surface distance (SSD) errors are visualised with colour maps. AD-GS yields the most complete tooth segmentation and the lowest SSD.

## Repository Layout

```text
AD-GS/
├── train.py                 # Main training entry (ADS + SSR, i.e. "full" AD-GS)
├── train_no_medsam.py       # Ablation entry without the SSR module
├── test.py                  # Evaluate a trained model (vol + 2D projections)
├── initialize_pcd.py        # Build the FDK-based initialization point cloud
├── environment.yml          # Conda environment definition
├── requirements.txt         # pip dependencies
├── assets/                  # Figures from the paper (teaser, pipeline, results)
├── scripts/
│   ├── download_ckpts.sh    # Pull MedSAM2 / SAM2.1 tiny from Hugging Face
│   ├── train_all.py         # Train every case under a data folder
│   ├── visualize_scene.py   # Open3D visualization of cameras + GT volume
│   ├── plot_volume.py       # Slice plots of a reconstructed volume
│   ├── ours_to_naf_format.py# Convert internal format to NAF pickle
│   └── run_traditional_methods.py
└── r2_gaussian/
    ├── arguments/           # Argparse parameter groups
    ├── dataset/             # Scene / camera / projection loaders
    ├── gaussian/            # Radiative Gaussian model + Beer-Lambert rasterizer
    ├── utils/               # Loss, logging, metrics, plotting helpers
    ├── submodules/
    │   ├── simple-knn/                       # Inlined (was a git submodule)
    │   └── xray-gaussian-rasterization-voxelization/
    │       └── third_party/glm/              # Header-only GLM, inlined
    └── SAM/
        ├── get_feature.py   # MedSAM2 feature extractor used by SSR
        └── MedSAM2/         # Minimal MedSAM2 fork (inference code only)
            ├── sam2/        # SAM 2.1 model code
            └── checkpoints/ # Populated by `scripts/download_ckpts.sh`
```

## 1. Installation

Tested on Ubuntu 20.04 / 22.04 with an NVIDIA RTX 4090 (CUDA 11.8 or 12.1). The pipeline assumes a working CUDA toolchain; on Windows you may need to set `SET DISTUTILS_USE_SDK=1` before `pip install`.

```bash
# 1. Clone
git clone https://github.com/<YOUR_ORG>/AD-GS.git
cd AD-GS

# 2. (Recommended) Conda environment
conda env create --file environment.yml
conda activate ad-gs

#    — or — pip only
pip install -r requirements.txt

# 3. Build the two CUDA extensions shipped in this repo
pip install -e r2_gaussian/submodules/simple-knn
pip install -e r2_gaussian/submodules/xray-gaussian-rasterization-voxelization

# 4. Download the MedSAM2 / SAM2.1 tiny weights (~190 MB total)
pip install -U "huggingface_hub[cli]"
bash scripts/download_ckpts.sh
#   ^ defaults to <YOUR_HF_ORG>/AD-GS; override with:
#     ADGS_CKPT_REPO=my-org/my-ad-gs-weights bash scripts/download_ckpts.sh
```

The weights are expected at:

- `r2_gaussian/SAM/MedSAM2/checkpoints/MedSAM2_latest.pt`
- `r2_gaussian/SAM/MedSAM2/sam2/checkpoints/sam2.1_hiera_tiny.pt`

If you placed them elsewhere, export `MEDSAM2_ROOT=/path/to/MedSAM2` before launching training.

### External dependencies

The Beer-Lambert forward model is the same X-ray rasterizer used by [R²-Gaussian](https://github.com/Ruyi-Zha/r2_gaussian); install steps for those submodules are listed above. TIGRE is **not** required for training or evaluation — only for the optional data-generation scripts in the original R²-Gaussian release.

## 2. Data

AD-GS is evaluated on 10 randomly sampled cases from the [ToothFairy3](https://github.com/Healthcare-Robotics/ToothFairy) challenge. Each case ships as a directory in R²-Gaussian format:

```text
data/
└── toothfairy3/
    └── cone_ntrain_30_angle_360/
        └── <case_name>/
            ├── meta_data.json     # Scanner geometry, projection parameters
            ├── vol_gt.npy         # 256x256x256 reference volume
            ├── init_*.npy         # Initialization point cloud (FDK-based)
            ├── proj_train/        # *.npy — N training projections
            └── proj_test/         # *.npy — held-out projections for 2D eval
```

You can either:

1. **Use the ToothFairy3 preprocessed splits** — see the [ToothFairy Challenge page](https://toothfairy-challenge.org/) for the official download instructions. After downloading, run `python initialize_pcd.py --data <case_dir>` for each case to (re)generate the initialization point cloud.
2. **Bring your own CBCT scans** in the same `meta_data.json` format. See the [R²-Gaussian dataset README](https://github.com/Ruyi-Zha/r2_gaussian#2-dataset) for the schema; AD-GS reuses the exact same loader.

> **Note.** This repository does not bundle patient data or trained reconstructions — they are not part of the open-source release.

## 3. Training

### 3.1 Single case

```bash
# Full AD-GS (ADS + SSR)
python train.py -s data/toothfairy3/cone_ntrain_30_angle_360/<case_name> \
                -m output/<case_name> \
                --iterations 30000

# Ablation: ADS only (no MedSAM-based SSR)
python train_no_medsam.py -s data/toothfairy3/cone_ntrain_30_angle_360/<case_name> \
                          -m output/<case_name>_no_ssr \
                          --iterations 30000
```

Default hyperparameters (uniform across all view counts in the paper):

| Loss / param        | Symbol      | Value  |
|---------------------|-------------|--------|
| L1                  |             | 1.0    |
| SSIM                | `lambda_dssim` | 0.25 |
| Total variation     | `lambda_tv`    | 0.05 |
| Isotropic rank reg. | `lambda_iso`   | 0.01 |
| Semantic reg. (SSR) | `lambda_sem`   | 0.10  |
| Iterations          |             | 30 000 |
| Densify until iter  |             | 15 000 |
| Max Gaussians       |             | 500 000 |

Override any of these through the corresponding CLI flag (see `python train.py --help`).

### 3.2 All cases in a folder

```bash
python scripts/train_all.py \
    --source data/toothfairy3/cone_ntrain_30_angle_360 \
    --output output/toothfairy3/cone_ntrain_30_angle_360 \
    --device 0
```

## 4. Evaluation

```bash
python test.py -m output/<case_name>                # evaluate at last iteration
python test.py -m output/<case_name> --iteration 30000
python test.py -m output/<case_name> --skip_recon    # 2D metrics only
```

`test.py` writes:

- `eval/iter_*/eval2d_*.yml` — per-projection PSNR/SSIM (train + test views)
- `point_cloud/iteration_*/vol_pred.npy` and `vol_gt.npy` — reconstructed and reference volumes
- `metrics_3d.yml` — PSNR/SSIM in 3D

For tooth segmentation, we run the off-the-shelf [ToothSeg](https://github.com/Healthcare-Robotics/ToothSeg) model on `vol_pred.npy` and compute DSC / NSD / clDice / ASSD as reported in the paper.

## 5. Visualization

```bash
# Open3D scene viewer (cameras + GT volume mesh)
python scripts/visualize_scene.py -s data/toothfairy3/cone_ntrain_30_angle_360/<case_name>

# Slice comparison
python scripts/plot_volume.py --pred output/<case_name>/point_cloud/iteration_30000/vol_pred.npy \
                              --gt   data/toothfairy3/cone_ntrain_30_angle_360/<case_name>/vol_gt.npy
```

## 6. Repository Conventions

- `output/` is created at training time and ignored by git.
- `data/` is ignored by git. Use the links above to obtain the ToothFairy3 splits.
- `r2_gaussian/SAM/MedSAM2/checkpoints/` is **populated by `scripts/download_ckpts.sh`** and is not committed.
- The two CUDA submodules (`simple-knn`, `xray-gaussian-rasterization-voxelization`) are vendored — there is **no `git submodule update` step**.

## 7. Citation

If you use this code, please cite:

```bibtex
@inproceedings{adgs2026bmvc,
  title     = {AD-GS: Anatomical Density-guided 3D Gaussian Splatting
               for Sparse-View {CBCT} Reconstruction},
  author    = {AD-GS Authors},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2026}
}
```

## 8. Acknowledgements

- **3DGS rasterizer / Beer-Lambert formulation**: [R²-Gaussian (NeurIPS 2024)](https://github.com/Ruyi-Zha/r2_gaussian) and the original [3D Gaussian Splatting (SIGGRAPH 2023)](https://github.com/graphdeco-inria/gaussian-splatting).
- **MCMC densification**: [3DGS-MCMC (NeurIPS 2024)](https://github.com/ubc-vision/3dgs-mcmc).
- **Semantic features**: [MedSAM2](https://github.com/bowang-lab/MedSAM2) and [SAM 2.1](https://github.com/facebookresearch/sam2).
- **Isotropic regularizer**: [3DGS effective-rank analysis (NeurIPS 2024)](https://github.com/jeongwhanchoi/effective-rank-3dgs).

This project is released under the [Inria Gaussian Splatting License](LICENSE.md).
