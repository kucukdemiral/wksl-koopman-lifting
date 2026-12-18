"""Quickstart example: Automatic Koopman Lifter Discovery + Convex-QP DeePC in 15 lines."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.deepc import DeePCConfig, LiftedDeePCController, simulate_closed_loop_deepc
from src.hankel import extract_behavioral_windows
from src.systems import InvertedPendulum
from src.wksl import WKSLConfig, WKSLLifter


def main():
    # 1. Collect offline input-output trajectories from an unknown nonlinear plant
    plant = InvertedPendulum()
    offline_data = plant.generate_dataset(n_traj=20, T=50, noise_std=0.01, seed=0)

    # 2. Automatically discover optimal Koopman lifters, kernel family, p*, and mu*
    wksl = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0))
    wksl.fit(offline_data, T_ini=1, T_f=12)

    cert = wksl.certificate_
    print(f"Auto-selected kernel family : {wksl.selected_family_} (mode={wksl._mode})")
    print(f"Auto-selected dimension p*  : {wksl.p}")
    print(f"Auto-calibrated DeePC mu*   : {wksl.mu_:.3e}")
    print(
        f"4-Way Nonlinearity Cert     : "
        f"state_captured={cert.state_captured_fraction*100:.1f}%, "
        f"input={cert.input_nonlin_fraction*100:.1f}%, "
        f"bilinear={cert.bilinear_fraction*100:.1f}%, "
        f"floor={cert.noise_lag_floor_fraction*100:.1f}%"
    )

    # 3. Plug directly into classical convex-QP DeePC
    windows = extract_behavioral_windows(offline_data, T_ini=1, T_f=12)
    ctrl = LiftedDeePCController(
        windows=windows,
        lift_fn=wksl.transform,
        u_min=plant.u_min,
        u_max=plant.u_max,
        config=DeePCConfig(
            Q_diag=np.array([30.0, 2.0]),
            R_diag=np.array([0.02]),
            R_du_diag=np.array([0.05]),
            mu=wksl.mu_,
        ),
        bil_fn=wksl.bil_fn,
    )
    ref = plant.default_reference(90)
    res = simulate_closed_loop_deepc(plant, ctrl, x0=np.array([-1.4, 0.5]), ref_traj=ref, noise_std=0.01)
    print(f"Closed-loop tracking RMSE   : {res['tracking_rmse']:.4f} rad")


if __name__ == "__main__":
    main()
