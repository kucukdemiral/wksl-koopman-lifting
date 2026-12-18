"""Physical Interpretability & Input-Sensitivity Check (Editorial Review Section 4 & Minor #16):
1. Fits least-squares reconstruction weights exclusively on independent calibration
   trajectories (seed=998, 10 clean trajectories) and scores out-of-sample R^2
   exclusively on unseen test trajectories (seed=999, 10 clean trajectories).
2. Compares WKSL against Linear, equal-dimension truncated Poly-deg3 (p*), and
   equal-dimension RBF-TPS(p*) features (Minor #16) so subspace expressiveness is
   evaluated fairly against equal-capacity dictionaries.
3. Evaluates ExothermicCSTR's Arrhenius reaction rate r(x) using the exact
   simulator state clipping (x1 in [-0.2, 1.2], x2 in [-1.0, 7.5]).
4. Tests the learned 1-step input sensitivity dy_hat_{2,t+1}/du_t directly against
   the true simulator ZOH input sensitivity across both sides of x_{2,j} = 1.8.
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines import PolynomialLifter, RBFLifter
from src.deepc import DeePCConfig, LiftedDeePCController
from src.hankel import extract_behavioral_windows
from src.systems import (
    BilinearDCMotor,
    ControlledLorenz,
    ExactFiniteKoopman,
    InvertedPendulum,
    RunawayArrheniusCSTR,
    TwoLinkManipulator,
)
from src.wksl import WKSLConfig, WKSLLifter


def independent_subspace_r2(
    B_cal: np.ndarray,
    vals_cal: np.ndarray,
    B_test: np.ndarray,
    vals_test: np.ndarray,
) -> float:
    """Fit least-squares coefficients on calibration set (seed=998) and score R^2 on unseen test set (seed=999)."""
    coef, _, _, _ = np.linalg.lstsq(B_cal, vals_cal, rcond=None)
    pred_test = B_test @ coef
    denom = float(np.sum((vals_test - np.mean(vals_test)) ** 2)) + 1e-15
    return float(1.0 - np.sum((vals_test - pred_test) ** 2) / denom)


def true_one_step_sensitivity(sys_obj, S_batch: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Compute exact simulator 1-step ZOH Jacobian dy_{t+1}/du_t at u=0 for each state in S_batch."""
    K = S_batch.shape[0]
    J = np.zeros((K, sys_obj.n_y, sys_obj.m), dtype=np.float64)
    for i in range(K):
        x = S_batch[i]
        for j in range(sys_obj.m):
            up = np.zeros(sys_obj.m); up[j] = eps
            um = np.zeros(sys_obj.m); um[j] = -eps
            yp = sys_obj.observe(sys_obj.step(x, up))
            ym = sys_obj.observe(sys_obj.step(x, um))
            J[i, :, j] = (yp - ym) / (2.0 * eps)
    return J


def direct_r2(y_true: np.ndarray, y_hat: np.ndarray) -> float:
    """Direct unadjusted R^2 between learned sensitivity y_hat and true sensitivity y_true (no OLS refit)."""
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-15
    return float(1.0 - np.sum((y_true - y_hat) ** 2) / denom)


def simulator_clipped_arrhenius_rate(s: np.ndarray) -> np.ndarray:
    """Exact Arrhenius rate r(x) used inside RunawayArrheniusCSTR._ode."""
    x1 = np.clip(s[:, 0], -0.2, 1.2)
    x2 = np.clip(s[:, 1], -1.0, 7.5)
    return 0.078 * (1.0 - x1) * np.exp(x2 / (1.0 + x2 / 20.0))


def _canonical_poly3_prefix(S_tr: np.ndarray, S_eval: np.ndarray, p_dim: int) -> np.ndarray:
    """First p_dim standardized canonical degree-lexicographic polynomial monomials (deg 2..3)."""
    from itertools import combinations_with_replacement
    mean = np.mean(S_tr, axis=0)
    std = np.std(S_tr, axis=0) + 1e-8
    Sn = (S_eval - mean[None, :]) / std[None, :]
    d = Sn.shape[1]
    cols = []
    for deg in (2, 3):
        for idx in combinations_with_replacement(range(d), deg):
            c = np.ones(Sn.shape[0], dtype=np.float64)
            for a in idx:
                c *= Sn[:, a]
            cols.append(c)
            if len(cols) >= p_dim:
                return np.column_stack(cols)
    return np.column_stack(cols) if cols else np.zeros((Sn.shape[0], 0))


def main() -> None:
    checks = [
        (
            "ExactFiniteKoopman",
            ExactFiniteKoopman(),
            10,
            {
                "x1^2": lambda s: s[:, 0] ** 2,
                "x1^3": lambda s: s[:, 0] ** 3,
            },
            False,
        ),
        (
            "InvertedPendulum",
            InvertedPendulum(),
            12,
            {
                "sin(theta) (gravity torque)": lambda s: np.sin(s[:, 0]),
                "cos(theta) * omega (1st Lie deriv)": lambda s: np.cos(s[:, 0]) * s[:, 1],
            },
            False,
        ),
        (
            "ControlledLorenz",
            ControlledLorenz(),
            12,
            {
                "x1 * x3 (convective lobe coupling)": lambda s: s[:, 0] * s[:, 2],
                "x1 * x2 (vertical heat transport)": lambda s: s[:, 0] * s[:, 1],
            },
            False,
        ),
        (
            "BilinearDCMotor",
            BilinearDCMotor(),
            10,
            {
                "x1^2 (state nonlinearity)": lambda s: s[:, 0] ** 2,
            },
            True,
        ),
        (
            "ExothermicCSTR",
            RunawayArrheniusCSTR(),
            10,
            {
                "r_sim(x) (clipped Arrhenius rate)": simulator_clipped_arrhenius_rate,
            },
            True,
        ),
        (
            "TwoLinkPendulum",
            TwoLinkManipulator(),
            12,
            {
                "tau_nl,1 (position-coupled torque 1)": lambda s: 5.5 * np.sin(s[:, 0]) - 1.2 * np.sin(s[:, 0] - s[:, 1]),
                "tau_nl,2 (position-coupled torque 2)": lambda s: 4.5 * np.sin(s[:, 1]) + 1.2 * np.sin(s[:, 0] - s[:, 1]),
            },
            False,
        ),
    ]

    print("=" * 108)
    print("  INDEPENDENT OBSERVABLE RECONSTRUCTION (FIT SEED=998 -> SCORE SEED=999) VS EQUAL-DIM BASELINES")
    print("=" * 108)
    report = {}

    train_specs = {
        "ExactFiniteKoopman": (16, 45, 0.0, np.array([0.0, 20.0]), np.array([0.05])),
        "InvertedPendulum": (20, 50, 0.0, np.array([30.0, 2.0]), np.array([0.02])),
        "ControlledLorenz": (24, 55, 0.01, np.array([30.0, 30.0, 5.0]), np.array([0.02, 0.02])),
        "BilinearDCMotor": (18, 50, 0.0, np.array([0.0, 25.0]), np.array([0.05])),
        "ExothermicCSTR": (22, 50, 0.01, np.array([0.0, 25.0]), np.array([0.05])),
        "TwoLinkPendulum": (24, 50, 0.02, np.array([30.0, 30.0, 2.0, 2.0]), np.array([0.02, 0.02])),
    }

    for name, sys_obj, T_f, state_targets, check_gain in checks:
        n_tr, T_tr, n_std, q_d, r_d = train_specs[name]
        ds_tr = sys_obj.generate_dataset(n_tr, T_tr, noise_std=n_std, seed=100)
        ds_cal = sys_obj.generate_dataset(10, T_tr, noise_std=0.0, seed=998)
        ds_te = sys_obj.generate_dataset(10, T_tr, noise_std=0.0, seed=999)

        win_tr = extract_behavioral_windows(ds_tr, 1, T_f, 1)
        win_cal = extract_behavioral_windows(ds_cal, 1, T_f, 1)
        win_te = extract_behavioral_windows(ds_te, 1, T_f, 1)
        S_tr = win_tr.S_anchor.T
        S_cal = win_cal.S_anchor.T
        S_te = win_te.S_anchor.T

        wksl = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_tr, 1, T_f, 1)
        p_eq = max(1, int(wksl.p))
        rbf_eq = RBFLifter(n_centers=p_eq, kernel="thinplate", seed=0).fit(ds_tr, 1, T_f, 1)
        poly_full = PolynomialLifter(degree=3).fit(ds_tr, 1, T_f, 1)

        B_lin_cal = np.column_stack([np.ones(len(S_cal)), S_cal])
        B_lin_te = np.column_stack([np.ones(len(S_te)), S_te])
        B_wksl_cal = np.column_stack([np.ones(len(S_cal)), S_cal, wksl.transform(S_cal)])
        B_wksl_te = np.column_stack([np.ones(len(S_te)), S_te, wksl.transform(S_te)])
        B_polyeq_cal = np.column_stack([np.ones(len(S_cal)), S_cal, _canonical_poly3_prefix(S_tr, S_cal, p_eq)])
        B_polyeq_te = np.column_stack([np.ones(len(S_te)), S_te, _canonical_poly3_prefix(S_tr, S_te, p_eq)])
        B_polyfull_cal = np.column_stack([np.ones(len(S_cal)), S_cal, poly_full.transform(S_cal)])
        B_polyfull_te = np.column_stack([np.ones(len(S_te)), S_te, poly_full.transform(S_te)])
        B_rbfeq_cal = np.column_stack([np.ones(len(S_cal)), S_cal, rbf_eq.transform(S_cal)])
        B_rbfeq_te = np.column_stack([np.ones(len(S_te)), S_te, rbf_eq.transform(S_te)])

        p_bil_sel = int(wksl.certificate_.p_bil_selected) if wksl.certificate_ is not None else 0
        p_v_sel = int(wksl.certificate_.p_v_selected) if wksl.certificate_ is not None else 0
        ch_kind = str(wksl.certificate_.channel_kind_selected) if wksl.certificate_ is not None else "none"
        print(f"\n>>> {name} (fam={wksl.selected_family_}, p*={wksl.p}, p_v*={p_v_sel} [{ch_kind}])")
        entry = {
            "family": wksl.selected_family_,
            "p": int(wksl.p),
            "p_bil": p_bil_sel,
            "p_v": p_v_sel,
            "channel_kind": ch_kind,
            "n_raw_evals": int(wksl.n_raw_evals_),
            "calibration_seed": 998,
            "test_seed": 999,
            "state_r2": {},
            "input_sensitivity": {},
        }
        for obs_name, fn in state_targets.items():
            v_cal = fn(S_cal)
            v_te = fn(S_te)
            r2_lin = independent_subspace_r2(B_lin_cal, v_cal, B_lin_te, v_te)
            r2_polyeq = independent_subspace_r2(B_polyeq_cal, v_cal, B_polyeq_te, v_te)
            r2_polyfull = independent_subspace_r2(B_polyfull_cal, v_cal, B_polyfull_te, v_te)
            r2_rbfeq = independent_subspace_r2(B_rbfeq_cal, v_cal, B_rbfeq_te, v_te)
            r2_wksl = independent_subspace_r2(B_wksl_cal, v_cal, B_wksl_te, v_te)
            entry["state_r2"][obs_name] = {
                "linear_r2": r2_lin,
                "poly3_eqdim_r2": r2_polyeq,
                "poly3_full_r2": r2_polyfull,
                "rbf_eqdim_r2": r2_rbfeq,
                "wksl_r2": r2_wksl,
            }
            print(
                f"  {obs_name:38s}: Lin={r2_lin:.4f} | Poly3(p*)={r2_polyeq:.4f} | "
                f"RBF(p*)={r2_rbfeq:.4f} | WKSL={r2_wksl:.6f}"
            )

        if check_gain:
            wksl_st = WKSLLifter(WKSLConfig(p_max=10, enable_auto_bilinear=False, enable_stage3=True, seed=0)).fit(ds_tr, 1, T_f, 1)
            ctrl_act = LiftedDeePCController(
                win_tr, wksl.transform if wksl.p > 0 else None, sys_obj.u_min, sys_obj.u_max,
                DeePCConfig(Q_diag=q_d, R_diag=r_d, mu=max(1e-6, wksl.mu_)), bil_fn=wksl.bil_fn
            )
            ctrl_st = LiftedDeePCController(
                win_tr, wksl_st.transform if wksl_st.p > 0 else None, sys_obj.u_min, sys_obj.u_max,
                DeePCConfig(Q_diag=q_d, R_diag=r_d, mu=max(1e-6, wksl_st.mu_)), bil_fn=None
            )
            J_true = true_one_step_sensitivity(sys_obj, S_te)[:, 1, 0]
            J_act = ctrl_act.one_step_input_sensitivity(S_te)[:, 1, 0]
            J_st = ctrl_st.one_step_input_sensitivity(S_te)[:, 1, 0]

            r2_st_sens = direct_r2(J_true, J_st)
            r2_act_sens = direct_r2(J_true, J_act)
            sens_info = {
                "state_only_direct_r2": r2_st_sens,
                "wksl_direct_r2": r2_act_sens,
            }
            print(f"  1-step gain dy2/du direct R^2 (no OLS fit): state-only={r2_st_sens:.4f} -> WKSL={r2_act_sens:.4f}")

            if name == "ExothermicCSTR":
                cool_mask = S_te[:, 1] < 1.75
                hot_mask = S_te[:, 1] > 1.85
                sign_acc_act_cool = float(np.mean(np.sign(J_act[cool_mask]) == np.sign(J_true[cool_mask])))
                sign_acc_act_hot = float(np.mean(np.sign(J_act[hot_mask]) == np.sign(J_true[hot_mask])))
                n_cool_int = int(np.sum(cool_mask))
                n_hot_int = int(np.sum(hot_mask))
                n_cool_match = int(np.sum(np.sign(J_act[cool_mask]) == np.sign(J_true[cool_mask])))
                n_hot_match = int(np.sum(np.sign(J_act[hot_mask]) == np.sign(J_true[hot_mask])))
                sens_info.update({
                    "u_eval": 0.0,
                    "band_excluded": 0.05,
                    "n_cool": n_cool_int,
                    "n_cool_match": n_cool_match,
                    "n_hot": n_hot_int,
                    "n_hot_match": n_hot_match,
                    "cool_mean_true": float(np.mean(J_true[cool_mask])),
                    "cool_mean_wksl": float(np.mean(J_act[cool_mask])),
                    "hot_mean_true": float(np.mean(J_true[hot_mask])),
                    "hot_mean_wksl": float(np.mean(J_act[hot_mask])),
                    "cool_sign_acc_wksl": sign_acc_act_cool,
                    "hot_sign_acc_wksl": sign_acc_act_hot,
                })
                print(
                    f"  Jacket reversal sign check: cool (x2<1.75, n={n_cool_int}) "
                    f"true={sens_info['cool_mean_true']:+.4f}, WKSL={sens_info['cool_mean_wksl']:+.4f} "
                    f"({n_cool_match}/{n_cool_int} = {sign_acc_act_cool*100:.1f}%); "
                    f"hot (x2>1.85, n={n_hot_int}) true={sens_info['hot_mean_true']:+.4f}, "
                    f"WKSL={sens_info['hot_mean_wksl']:+.4f} ({n_hot_match}/{n_hot_int} = {sign_acc_act_hot*100:.1f}%)"
                )
            entry["input_sensitivity"] = sens_info

        report[name] = entry

    os.makedirs("results", exist_ok=True)
    with open("results/interpretability_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved interpretability report to results/interpretability_results.json")


if __name__ == "__main__":
    main()
