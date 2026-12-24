# Single-Distance X-Ray Phase Retrieval via Serialized Physical Constraints

Official MATLAB implementation for the manuscript:
> **Mitigating the Low-Pass Bottleneck in Single-Distance X-Ray Phase Retrieval via Serialized Physical Constraints**
> Penghao Geng, Detian Li, Meili Qi*, and Shengkun Yao*

## Overview

This repository provides a training-free, physics-constrained iterative phase retrieval framework for diffuser-free, single-distance hard X-ray in-line holography. By coupling a Sobolev-preconditioned Wirtinger gradient descent under a paraxial Fresnel diffraction model with edge-preserving Charbonnier total variation (TV) regularization, hard X-ray non-positivity ($\phi \le 0$) and background support constraints, and a monotonic energy-controlled FISTA scheme, the algorithm mitigates the low-pass resolution bottleneck of conventional linearized analytical baselines while suppressing high-frequency quantum noise amplification.

## Requirements

* **Software:** MATLAB R2020b or later (tested on MATLAB R2022b).
* **Required Toolboxes:**
  * Image Processing Toolbox
  * Statistics and Machine Learning Toolbox
* **Optional Hardware Acceleration:**
  * Parallel Computing Toolbox with a CUDA-enabled NVIDIA GPU (the scripts automatically detect GPU availability and seamlessly fall back to CPU execution if no compatible GPU is found).

## Repository Structure & Script-to-Figure Mapping

All four scripts are self-contained and use relative paths. Outputs (metrics `.csv`, high-resolution comparison `.png`, and 8-bit/32-bit `.tif` reconstructions) are automatically saved to `./results/`.

| Script | Description | Reproduced Manuscript / SM Results |
| :--- | :--- | :--- |
| `run_sim_benchmark.m` | Five-method simulation benchmark (TIE/Paganin, MBA, sCTF, Standard FISTA-TV, Proposed) under a $2\times$ oversampled, $2\times 2$ detector-binned inverse-crime-free protocol ($N_F = 0.1$, $10^5$ photons/pixel). | **Main Text:** Fig. 2, Table I |
| `run_ablation_study.m` | Step-by-step component ablation study (TIE, Pure Wirtinger, +Sobolev, +Charbonnier TV, Full Proposed) under the same inverse-crime-free protocol. | **Supplementary Material:** Sec. S6, Table S1, Figs. S6–S7 |
| `run_exp_magnesium.m` | Five-method experimental comparison on the $2048 \times 2048$ corroded biodegradable Mg-$x$Ag alloy hologram ($11\text{ keV}$, $\mu = 0.017$, $N_F \approx 5.32 \times 10^{-4}$). | **Main Text:** Fig. 3; **SM:** Sec. S7, Table S2(a), Fig. S10(a) |
| `run_exp_spider.m` | Five-method experimental comparison on the $2048 \times 2048$ weakly absorbing spider attachment hair hologram ($11\text{ keV}$, $\mu = 0.001$, $N_F \approx 7.72 \times 10^{-5}$). | **Main Text:** Fig. 4; **SM:** Sec. S7, Table S2(b), Fig. S10(b) |

## Experimental Dataset Preparation

The two experimental synchrotron X-ray holograms (acquired at the P05 imaging beamline, PETRA III, DESY, operated by Helmholtz-Zentrum Hereon; beamtime proposals I-20180109 and I-20191467) are publicly available from the **SelfPhish** benchmark repository (Yang *et al.*, *Opt. Express* **33**, 35832 (2025)):

* **GitHub:** [https://github.com/XYangXRay/selfphish](https://github.com/XYangXRay/selfphish)
* **Zenodo Archive:** [https://doi.org/10.5281/zenodo.16413563](https://doi.org/10.5281/zenodo.16413563)

To run the experimental benchmark scripts, download the two normalized `.tiff` holograms from the SelfPhish repository and place them in a `./data/` directory at the root of this repository:

```text
Single-Distance-XRay-Phase-Retrieval/
├── run_sim_benchmark.m
├── run_ablation_study.m
├── run_exp_magnesium.m
├── run_exp_spider.m
├── README.md
├── LICENSE
└── data/
    ├── magnesium_wire.tiff    (from SelfPhish: data/smart_phase/magnesium_wire.tiff)
    └── spider_hair.tiff       (from SelfPhish: data/spider/spider_hair.tiff)
```

*(Note: The simulation scripts `run_sim_benchmark.m` and `run_ablation_study.m` generate synthetic holograms on the fly and do not require any external data files.)*

## Quick Start

1. Clone or download this repository and open MATLAB in the repository root directory.
2. Run the numerical simulation benchmarks directly:
   ```matlab
   run_sim_benchmark
   run_ablation_study
   ```
3. After placing the two `.tiff` files into `./data/`, run the experimental synchrotron benchmarks:
   ```matlab
   run_exp_magnesium
   run_exp_spider
   ```

All physical parameters and algorithmic hyperparameters are summarized in **Supplementary Material, Sec. S8 and Table S4**.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgments

We acknowledge X. Yang *et al.* (*Opt. Express* **33**, 35832, 2025), S. Meyer *et al.* (*Metals* **11**, 1422, 2021), S. Flenner *et al.* (*Opt. Express* **28**, 37514, 2020), DESY (PETRA III), and Helmholtz-Zentrum Hereon for acquiring and publicly sharing the P05 imaging beamline benchmark datasets.