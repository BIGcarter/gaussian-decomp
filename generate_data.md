# Data Generation Documentation

## Overview
This project involves generating synthetic 1D spectral data containing multiple Gaussian components. The data generation process is split into two stages:
1.  **Stage 1**: Simple, separated Gaussian components (for initial training).
2.  **Stage 2**: Complex, blended Gaussian components with statistical validation (for advanced training).

Two scripts handle this:
*   `data_generate.py`: Main script for generating Stage 1 and Stage 2 data (sequential).
*   `data_generate_parallel.py`: Optimized script for generating Stage 2 data in parallel.

## 1. Stage 1 Generation (`generate_stage1_dataset`)
Designed for creating easier datasets where components are well-separated.

### Key Features
*   **Separation Constraint**: Enforces a minimum separation (`sep_k * max(sigma_i, sigma_j)`) between components to prevent heavy overlapping.
*   **Parameters**:
    *   `K`: Randomly sampled from `[1, k_max]`.
    *   `sigma`: Uniformly sampled in channel units (`sigma_min` to `sigma_max`).
    *   `mu`: Uniformly sampled within `[0, 1]` (respecting edge margins).
    *   `A`: Uniformly sampled (`A_min` to `A_max`).
*   **Noise**: Added based on a target SNR range (`minsnr_min` to `minsnr_max`).
*   **Output**: Returns spectra and metadata (Ground Truth parameters). Note that for Stage 1, the "Simulated Truth" is directly used as the training target.

## 2. Stage 2 Generation (`generate_stage2_dataset` / `_parallel`)
Designed for creating realistic, challenging datasets with blended components, using statistical model selection (BIC) to define the Ground Truth.

### Generation Logic
1.  **Simulation (The "Physical" Reality)**:
    *   **K_sim**: Number of components, sampled from `[k_min_belend, k_max_belend]`.
    *   **Placement Strategy**: Uses a "Random Walk" approach to place components relative to each other, controlled by `d_min` and `d_max` (separation in units of combined sigma).
        *   Allows for controlled blending (e.g., `d_min=1.5` allows partial overlap).
    *   **Parameters**: `A`, `mu`, `sigma` sampled similarly to Stage 1 but with different ranges tailored for blending.
    *   **Noise**: Added to create the "Noisy Spectrum".

2.  **Statistical Inference (The "Labeling" Process)**:
    *   Since blending makes the "true" number of components ambiguous (e.g., two very close Gaussians look like one), we don't blindly trust `K_sim`.
    *   **Curve Fitting**: Fits 1 to `K_fit_max` Gaussian models to the noisy spectrum using `scipy.optimize.curve_fit`.
    *   **Model Selection (BIC)**: Calculates the Bayesian Information Criterion (BIC) for each fit.
        *   Formula: $BIC = n \cdot \ln(RSS/n) + k \cdot \ln(n)$
        *   Where $n$ is the number of data points (512), $RSS$ is the Residual Sum of Squares, and $k$ is the number of free parameters ($3 \times \text{components}$).
    *   **Parsimony Principle**: Selects `K_true` (the label) using a threshold (`delta_bic_accept`). It picks the simplest model (smallest K) that explains the data "almost as well" as the best model.
        *   `K_true` may be less than `K_sim` if components are too blended or too faint.

3.  **Quality Control (Rejection Sampling)**:
    *   Rejects samples where the fit failed or `Reduced Chi2` is too high (poor fit).
    *   Rejects samples where `K_true` differs significantly from `K_sim` (e.g., `|K_sim - K_true| > 1`), ensuring the dataset focuses on "resolvable" or "near-resolvable" cases rather than completely ambiguous ones.

### Parallel Generation (`data_generate_parallel.py`)
*   Wraps the single-sample generation logic of Stage 2.
*   Uses `joblib` and `multiprocessing` to generate batches of samples on multiple CPU cores.
*   Handles random seeding carefully (`base_seed + offset`) to ensure reproducibility.
*   Supports appending to existing `.npz` files (`--add_number`).

## Output Format (`.npz`)
The generated data is saved as a compressed NumPy file containing:
*   `spectra`: (N, 512) - The noisy input spectra.
*   **Metadata arrays** (N, k_max):
    *   `A`, `mu`, `sigma`, `mask`: The **Target** parameters (derived from statistical fit, `K_true`).
    *   `A_sim`, `mu_sim`, `sigma_sim`, `mask_sim`: The **Simulation** parameters (physical truth, `K_sim`).
    *   `K_true`, `K_sim`: Component counts.
    *   `BIC_1toK`: BIC values for all fitted models.
    *   `noise`, `max_snr`, `min_snr`, `chi2`: Quality metrics.

## Usage Examples

**Generate Stage 1 Data (Simple):**
```bash
python data_generate.py --stage stage1 --num_sample 1000 --prefix my_stage1
```

**Generate Stage 2 Data (Complex, Parallel):**
```bash
python data_generate_parallel.py --num_sample 5000 --n_jobs 8 --prefix my_stage2
```

**Visualize Existing Data:**
```bash
python data_generate.py --justshow ./sim_data/my_stage2.npz --shownum 5
```
