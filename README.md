# WKSL — Weighted Koopman Subspace Lifting for Data-Enabled Predictive Control

**Automatic kernel/observable discovery, nonlinearity diagnostics, and Auto-Bilinear SQP-DeePC for nonlinear control systems — with unit tests and Lean 4 formal proofs.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Lean 4](https://img.shields.io/badge/Formal%20Verification-Lean%204-5C2D91)](https://lean-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](./LICENSE)

---

## Overview

Applying Data-Enabled Predictive Control (DeePC) to nonlinear dynamics usually requires manually guessing lifting dictionaries or kernel hyperparameters, and state-only liftings can diverge when strong bilinear state-input coupling is present.

**WKSL** automates observable discovery directly from input-output trajectory data:
- Competes multiple Sobolev-weighted kernel families (`poly`, `smooth_spectral`, `hybrid`, `multiscale`) with causal projection to select lifting dimension and regularization automatically,
- Separates state-linearizable, input-nonlinear, and intrinsic bilinear coupling components, activating bilinear channels when needed,
- Pairs clean Python modules (`src/`) with reproducible benchmark scripts (`experiments/`), gradient/recovery unit tests (`tests/`), and Lean 4 proof scripts (`lean/WKSLProofs.lean`).

---

## Benchmark Results & Figures

| Multi-System Benchmark Comparison | Closed-Loop Tracking Trajectories |
| :---: | :---: |
| ![Benchmark Comparison](assets/fig1_benchmark_comparison.png) | ![Closed-Loop Trajectories](assets/fig2_closed_loop_trajectories.png) |

| Observable Discovery & Nonlinearity Breakdown | Noise Robustness & Compute Pareto |
| :---: | :---: |
| ![Discovery](assets/fig3_discovery_and_certificate.png) | ![Noise and Pareto](assets/fig4_noise_and_pareto.png) |

### Bilinear Ablation Highlights (Nonlinear Chemical Reactor Benchmark)

| Configuration | Open-Loop NMSE | Closed-Loop RMSE | Steady-State RMSE | Diverged? | Mean Solve Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| WKSL (State-Only Refit) | `0.0170` | `13.99` | `14.80` | Yes | `0.94 ms` |
| **WKSL (Auto-Bilinear Active Channels)** | **`0.0022`** | **`0.53`** | **`0.11`** | **No** | **`3.37 ms`** |

---

## Repository Structure

```text
wksl-koopman-lifting/
├── src/
│   ├── wksl.py                              # Core WKSL observable selector & nonlinearity diagnostics
│   ├── deepc.py                             # Lifted & Auto-Bilinear SQP-DeePC solver
│   ├── hankel.py                            # Behavioral Hankel matrix & causal projection utilities
│   ├── baselines.py                         # Kernel-EDMD, polynomial & standard DeePC comparators
│   └── systems.py                           # Nonlinear benchmark plants (bilinear, reactor, oscillator)
├── examples/quickstart_wksl.py              # Minimal quickstart example
├── experiments/                             # Multi-seed, ablation, robustness & plotting scripts
├── tests/test_gradients_and_exact_recovery.py
├── lean/WKSLProofs.lean                     # Lean 4 formal proof suite
└── assets/                                  # Benchmark result plots
```

---

## Quick Start

```bash
git clone https://github.com/kucukdemiral/wksl-koopman-lifting.git
cd wksl-koopman-lifting
pip install -r requirements.txt

# Run unit tests
pytest -v

# Run minimal quickstart example
python examples/quickstart_wksl.py

# Run full benchmark & ablation suites
python experiments/run_benchmarks.py
python experiments/ablation_and_scaling.py
```

---

## License

MIT License — see [LICENSE](./LICENSE).
