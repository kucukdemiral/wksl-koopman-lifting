"""Comprehensive Ablation, Sensitivity & Scaling Study for WKSL (M5, M6, M7, M8, M9, Q1, Q4, Q5, Q6):
  1. Auxiliary-Channel Selection Ablation on BilinearDCMotor & ExothermicCSTR
     (full refit + isolated fixed-state CSTR channel ablation).
  2. Two-Sided vs One-Sided FWL Projection Ablation (ExactFiniteKoopman).
  3. Schur-Cholesky Whitening Conditioning Ablation (InvertedPendulum).
  4. Sample-Efficiency Scaling on InvertedPendulum (n_traj in [5, 8, 12, 18, 26]).
  5. Corrected ControlledLorenz Rollout & Supervised-Selection Ablation (M8):
     evaluates true pre-whitening canonical 9+2 truncation (computing ONLY the 11
     retained terms and their analytical derivatives), OFR-Poly 9+2, archived
     post-whitening eigen-truncation, full cubic 16+34, and WKSL 9+2 under
     3 repeated forward/reverse timing passes.
  6. ExothermicCSTR Steady-State Admissibility & Transient Reachability Check (M9).
  7. PartialObsDuffing Regularized PCA & Saturation-Envelope Ablation (M5 & Q4).
  8. Sampling-Period Delta_t ZOH Scaling Sweep on BilinearDCMotor (Q5 & Minor #11).
  9. One-at-a-Time Hyperparameter Sensitivity Study on InvertedPendulum & ExothermicCSTR (M6).
 10. Repeated-Split / 5-Fold CV Order-Stability (M7 & Q1) & T_ini = 2 Full-State Check (Q6).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.linalg import solve_triangular

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines import (
    CVPolynomialLifter,
    DeepKoopmanMLPLifter,
    DelayKoopmanLifter,
    KBDeePCLifter,
    KoopmanSubspaceMLPLifter,
    LinearLifter,
    OFRPolynomialLifter,
    PolynomialLifter,
    RBFLifter,
    RoKDeePCLifter,
    SINDyMPCLifter,
)
from src.deepc import (
    DeePCConfig,
    LiftedDeePCController,
    OracleNMPCController,
    compute_true_steady_state_input,
    simulate_closed_loop_deepc,
)
from src.hankel import (
    build_offline_bilinear_inputs,
    build_past_lifted_block,
    causal_deepc_predict,
    extract_behavioral_windows,
    split_dataset_trajectories,
)
from src.systems import (
    BilinearDCMotor,
    ControlledLorenz,
    ExactFiniteKoopman,
    InvertedPendulum,
    PartialObsDuffing,
    RunawayArrheniusCSTR,
)
from src.wksl import WKSLConfig, WKSLLifter, _schur_whiten_apply, _schur_whiten_fit
from experiments.run_benchmarks import common_test_t_start, evaluate_open_loop_nmse


def _u_ref_seq(sys_obj, ref_traj: np.ndarray, Q_diag: np.ndarray, R_diag: np.ndarray) -> np.ndarray:
    cache: Dict[Tuple[float, ...], np.ndarray] = {}
    out = np.zeros((ref_traj.shape[0], sys_obj.m), dtype=np.float64)
    for k in range(ref_traj.shape[0]):
        rk = tuple(np.round(ref_traj[k], 5))
        if rk not in cache:
            cache[rk] = compute_true_steady_state_input(sys_obj, ref_traj[k], Q_diag, R_diag)
        out[k] = cache[rk]
    return out


def _make_prewhitened_canonical_lorenz_9_2(win_fit):
    """True pre-whitening canonical truncation for ControlledLorenz (d_s=3, m=2):
      - State lift (9 terms): all 6 degree-2 monomials in standardized s = [s0, s1, s2]
        (s0^2, s0*s1, s0*s2, s1^2, s1*s2, s2^2) PLUS first 3 degree-3 monomials in
        degree-lexicographic order (s0^3, s0^2*s1, s0^2*s2), followed by Schur-Cholesky
        whitening strictly on those 9 retained columns.
      - Joint input lift (2 terms): standardized s0*u0 and s0*u1 ONLY.
    Evaluates and differentiates ONLY the 9 + 2 = 11 retained functions (M8).
    """
    S_tr = win_fit.S_anchor.T
    U_tr = win_fit.U_f[: win_fit.m].T
    s_mean = np.mean(S_tr, axis=0)
    s_std = np.std(S_tr, axis=0) + 1e-8
    inv_s = 1.0 / s_std
    u_mean = np.mean(U_tr, axis=0)
    u_std = np.std(U_tr, axis=0) + 1e-8
    inv_u = 1.0 / u_std

    def _raw_state_and_jac(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        K = S.shape[0]
        Sn = (S - s_mean[None, :]) * inv_s[None, :]
        s0, s1, s2 = Sn[:, 0], Sn[:, 1], Sn[:, 2]
        F = np.column_stack([
            s0 * s0, s0 * s1, s0 * s2, s1 * s1, s1 * s2, s2 * s2,
            s0 * s0 * s0, s0 * s0 * s1, s0 * s0 * s2,
        ])
        J = np.zeros((K, 9, 3), dtype=np.float64)
        J[:, 0, 0] = 2.0 * s0 * inv_s[0]
        J[:, 1, 0] = s1 * inv_s[0]; J[:, 1, 1] = s0 * inv_s[1]
        J[:, 2, 0] = s2 * inv_s[0]; J[:, 2, 2] = s0 * inv_s[2]
        J[:, 3, 1] = 2.0 * s1 * inv_s[1]
        J[:, 4, 1] = s2 * inv_s[1]; J[:, 4, 2] = s1 * inv_s[2]
        J[:, 5, 2] = 2.0 * s2 * inv_s[2]
        J[:, 6, 0] = 3.0 * (s0 * s0) * inv_s[0]
        J[:, 7, 0] = 2.0 * s0 * s1 * inv_s[0]; J[:, 7, 1] = (s0 * s0) * inv_s[1]
        J[:, 8, 0] = 2.0 * s0 * s2 * inv_s[0]; J[:, 8, 2] = (s0 * s0) * inv_s[2]
        return F, J

    F_tr, _ = _raw_state_and_jac(S_tr)
    A_orth, L_chol, _ = _schur_whiten_fit(F_tr, win_fit.Y_anchor.T, eps_w=1e-6)
    G_w = solve_triangular(L_chol, np.eye(9, dtype=np.float64), lower=True)
    Ay_w = G_w @ A_orth[1:, :].T
    b0_w = -(G_w @ A_orth[0, :])

    def _st_fn(S: np.ndarray) -> np.ndarray:
        F, _ = _raw_state_and_jac(S)
        return b0_w[None, :] + F @ G_w.T - S @ Ay_w.T

    def _st_vj(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        F, J = _raw_state_and_jac(S)
        val = b0_w[None, :] + F @ G_w.T - S @ Ay_w.T
        jac = np.einsum("pr,krd->kpd", G_w, J) - Ay_w[None, :, :]
        return val, jac

    _st_fn.value_and_jac = _st_vj  # type: ignore[attr-defined]

    # Fit mean/std of the 2 retained joint terms strictly on training fold
    Sn_tr = (S_tr - s_mean[None, :]) * inv_s[None, :]
    Un_tr = (U_tr - u_mean[None, :]) * inv_u[None, :]
    V_raw_tr = np.column_stack([Sn_tr[:, 0] * Un_tr[:, 0], Sn_tr[:, 0] * Un_tr[:, 1]])
    v_mean = np.mean(V_raw_tr, axis=0)
    v_std = np.std(V_raw_tr, axis=0) + 1e-8
    inv_v = 1.0 / v_std

    def _in_fn(S: np.ndarray, U: np.ndarray) -> np.ndarray:
        s0 = (S[:, 0] - s_mean[0]) * inv_s[0]
        u0 = (U[:, 0] - u_mean[0]) * inv_u[0]
        u1 = (U[:, 1] - u_mean[1]) * inv_u[1]
        V = np.column_stack([s0 * u0, s0 * u1])
        return (V - v_mean[None, :]) * inv_v[None, :]

    def _in_vj(S: np.ndarray, U: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        K = S.shape[0]
        s0 = (S[:, 0] - s_mean[0]) * inv_s[0]
        u0 = (U[:, 0] - u_mean[0]) * inv_u[0]
        u1 = (U[:, 1] - u_mean[1]) * inv_u[1]
        val = (np.column_stack([s0 * u0, s0 * u1]) - v_mean[None, :]) * inv_v[None, :]
        jS = np.zeros((K, 2, 3), dtype=np.float64)
        jS[:, 0, 0] = inv_s[0] * u0 * inv_v[0]
        jS[:, 1, 0] = inv_s[0] * u1 * inv_v[1]
        jU = np.zeros((K, 2, 2), dtype=np.float64)
        jU[:, 0, 0] = s0 * inv_u[0] * inv_v[0]
        jU[:, 1, 1] = s0 * inv_u[1] * inv_v[1]
        return val, jS, jU

    _in_fn.is_zoh_ulift = True  # type: ignore[attr-defined]
    _in_fn.value_and_jac = _in_vj  # type: ignore[attr-defined]
    return _st_fn, _in_fn


def run_ablation_and_scaling() -> None:
    t0_all = time.perf_counter()
    os.makedirs("results", exist_ok=True)
    out: Dict[str, Any] = {}
    t_c10 = common_test_t_start(1, 1, extra_delays=5)
    t_c12 = common_test_t_start(1, 1, extra_delays=5)

    print("=" * 98)
    print("  1. AUXILIARY-CHANNEL SELECTION ABLATION: BilinearDCMotor & ExothermicCSTR (+ Isolated Fixed-State)")
    print("=" * 98)

    # 1a. BilinearDCMotor
    sys_bil = BilinearDCMotor()
    ds_tr_b = sys_bil.generate_dataset(18, 50, noise_std=0.0, seed=100)
    ds_te_b = sys_bil.generate_dataset(10, 50, noise_std=0.0, seed=999)
    win_tr_b = extract_behavioral_windows(ds_tr_b, 1, 10)
    win_te_b = extract_behavioral_windows(ds_te_b, 1, 10, min_t_start=t_c10)
    ref_bil = sys_bil.default_reference(80)
    u_ref_bil = _u_ref_seq(sys_bil, ref_bil, np.array([0.0, 25.0]), np.array([0.05]))

    ab_bil = {}
    for label, enable_bil in [("WKSL (State-Only Refit)", False), ("WKSL (Active Channels)", True)]:
        w = WKSLLifter(WKSLConfig(p_max=10, enable_auto_bilinear=enable_bil, enable_stage3=True, seed=0)).fit(ds_tr_b, 1, 10)
        ol, _ = evaluate_open_loop_nmse(win_tr_b, win_te_b, w, ds_tr_b, ds_te_b, t_c10)
        ctrl = LiftedDeePCController(
            win_tr_b, w.transform if w.p > 0 else None, sys_bil.u_min, sys_bil.u_max,
            DeePCConfig(
                Q_diag=np.array([0.0, 25.0]), R_diag=np.array([0.05]), R_du_diag=np.array([0.05]),
                lambda_sigma=2e4, mu=max(1e-6, w.mu_), lambda_eq=1e5, bil_rti_iters=2, use_centered_cost=True,
            ),
            bil_fn=w.bil_fn,
            iterated_rollout=bool(getattr(w, "iterated_rollout_", False)),
        )
        cl = simulate_closed_loop_deepc(sys_bil, ctrl, np.array([0.9, -0.7]), ref_bil, noise_std=0.0, seed=321, u_ref_true=u_ref_bil)
        ab_bil[label] = {
            "family": w.selected_family_,
            "p": int(w.p),
            "p_bil": int(w.certificate_.p_bil_selected) if w.certificate_ else 0,
            "p_v": int(w.certificate_.p_v_selected) if w.certificate_ else 0,
            "channel_kind": str(w.certificate_.channel_kind_selected) if w.certificate_ else "none",
            "ol_nmse": float(ol),
            "cl_rmse": float(cl["tracking_rmse"]),
            "ss_rmse": float(cl["steady_state_rmse"]),
            "closed_loop_cost": float(cl["closed_loop_cost"]),
            "diverged": bool(cl["diverged"]),
            "solve_ms_mean": float(cl["solve_ms_mean"]),
        }
        print(f"  [DC Motor] {label:28s} | fam={w.selected_family_:14s} p={w.p:2d}, p_v={ab_bil[label]['p_v']} | OL={ol:.3e} | RMSE={cl['tracking_rmse']:.4f}")
    out["bilinear_ablation"] = ab_bil

    # 1b. ExothermicCSTR (Full refit + Isolated fixed-state channel ablation per Editorial Review!)
    sys_cstr = RunawayArrheniusCSTR()
    ds_tr_c = sys_cstr.generate_dataset(22, 50, noise_std=0.01, seed=100)
    ds_te_c = sys_cstr.generate_dataset(10, 50, noise_std=0.0, seed=999)
    win_tr_c = extract_behavioral_windows(ds_tr_c, 1, 10)
    win_te_c = extract_behavioral_windows(ds_te_c, 1, 10, min_t_start=t_c10)
    ref_cstr = sys_cstr.default_reference(100)
    u_ref_cstr = _u_ref_seq(sys_cstr, ref_cstr, np.array([0.0, 25.0]), np.array([0.05]))

    ab_cstr = {}
    w_cstr_act = None
    for label, enable_bil in [("WKSL (State-Only Refit)", False), ("WKSL (Active Channels)", True)]:
        w = WKSLLifter(WKSLConfig(p_max=10, enable_auto_bilinear=enable_bil, enable_stage3=True, seed=0)).fit(ds_tr_c, 1, 10)
        if enable_bil:
            w_cstr_act = w
        ol, _ = evaluate_open_loop_nmse(win_tr_c, win_te_c, w, ds_tr_c, ds_te_c, t_c10)
        ctrl = LiftedDeePCController(
            win_tr_c, w.transform if w.p > 0 else None, sys_cstr.u_min, sys_cstr.u_max,
            DeePCConfig(
                Q_diag=np.array([0.0, 25.0]), R_diag=np.array([0.05]), R_du_diag=np.array([0.05]),
                lambda_sigma=2e4, mu=max(1e-6, w.mu_), lambda_eq=1e5, bil_rti_iters=2, use_centered_cost=True,
            ),
            bil_fn=w.bil_fn,
            iterated_rollout=bool(getattr(w, "iterated_rollout_", False)),
        )
        cl = simulate_closed_loop_deepc(sys_cstr, ctrl, np.array([0.12, 0.80]), ref_cstr, noise_std=0.01, seed=321, u_ref_true=u_ref_cstr)
        ab_cstr[label] = {
            "family": w.selected_family_,
            "p": int(w.p),
            "p_bil": int(w.certificate_.p_bil_selected) if w.certificate_ else 0,
            "p_v": int(w.certificate_.p_v_selected) if w.certificate_ else 0,
            "channel_kind": str(w.certificate_.channel_kind_selected) if w.certificate_ else "none",
            "mu": float(w.mu_),
            "ol_nmse": float(ol),
            "cl_rmse": float(cl["tracking_rmse"]),
            "ss_rmse": float(cl["steady_state_rmse"]),
            "closed_loop_cost": float(cl["closed_loop_cost"]),
            "diverged": bool(cl["diverged"]),
            "x_at_67": [float(v) for v in cl["xs"][67]],
            "y2_final": float(cl["ys"][-1, 1]),
            "u_final": float(cl["us"][-1, 0]),
            "solve_ms_mean": float(cl["solve_ms_mean"]),
        }
        print(f"  [CSTR    ] {label:28s} | fam={w.selected_family_:14s} p={w.p:2d}, p_v={ab_cstr[label]['p_v']} | OL={ol:.3e} | RMSE={cl['tracking_rmse']:.4f} (div={cl['diverged']})")

    # Isolated fixed-state ablation: hold exact 6 ANOVA state features, iterated rollout, and ridge mu fixed; drop ONLY the 1 ZOH input channel!
    assert w_cstr_act is not None
    yp_iso = causal_deepc_predict(win_tr_c, win_te_c, mu=w_cstr_act.mu_, lift_fn=w_cstr_act.transform, bil_fn=None, iterated_rollout=True)
    den_c = float(np.sum((win_te_c.Y_f - np.mean(win_te_c.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12
    ol_iso = float(np.sum((win_te_c.Y_f - yp_iso) ** 2)) / den_c
    ctrl_iso = LiftedDeePCController(
        win_tr_c, w_cstr_act.transform, sys_cstr.u_min, sys_cstr.u_max,
        DeePCConfig(
            Q_diag=np.array([0.0, 25.0]), R_diag=np.array([0.05]), R_du_diag=np.array([0.05]),
            lambda_sigma=2e4, mu=max(1e-6, w_cstr_act.mu_), lambda_eq=1e5, bil_rti_iters=2, use_centered_cost=True,
        ),
        bil_fn=None, iterated_rollout=True,
    )
    cl_iso = simulate_closed_loop_deepc(sys_cstr, ctrl_iso, np.array([0.12, 0.80]), ref_cstr, noise_std=0.01, seed=321, u_ref_true=u_ref_cstr)
    ab_cstr["WKSL (Fixed-State, Drop Channel)"] = {
        "family": w_cstr_act.selected_family_,
        "p": int(w_cstr_act.p),
        "p_bil": 0,
        "p_v": 0,
        "channel_kind": "none (isolated drop)",
        "mu": float(w_cstr_act.mu_),
        "ol_nmse": float(ol_iso),
        "cl_rmse": float(cl_iso["tracking_rmse"]),
        "ss_rmse": float(cl_iso["steady_state_rmse"]),
        "closed_loop_cost": float(cl_iso["closed_loop_cost"]),
        "diverged": bool(cl_iso["diverged"]),
        "y2_final": float(cl_iso["ys"][-1, 1]),
        "solve_ms_mean": float(cl_iso["solve_ms_mean"]),
    }
    print(
        f"  [CSTR    ] {'WKSL (Fixed-State, Drop Ch)':28s} | fam={w_cstr_act.selected_family_:14s} p={w_cstr_act.p:2d}, p_v=0 | "
        f"OL={ol_iso:.3e} | RMSE={cl_iso['tracking_rmse']:.4f} (div={cl_iso['diverged']})"
    )
    out["reactor_bilinear_ablation"] = ab_cstr

    print("\n" + "=" * 98)
    print("  2. TWO-SIDED VS ONE-SIDED FWL RESIDUALIZATION ABLATION (Theorem 1)")
    print("=" * 98)
    sys_ex = ExactFiniteKoopman()
    ds_tr_ex = sys_ex.generate_dataset(16, 45, noise_std=0.0, seed=100)
    ds_te_ex = sys_ex.generate_dataset(10, 45, noise_std=0.0, seed=999)
    win_tr_ex = extract_behavioral_windows(ds_tr_ex, 1, 10)
    win_te_ex = extract_behavioral_windows(ds_te_ex, 1, 10, min_t_start=t_c10)
    fwl_ab = {}
    for lbl, fwl_flag in [("One-Sided Residual", False), ("Two-Sided FWL", True)]:
        w_ex = WKSLLifter(WKSLConfig(p_max=10, enable_fwl=fwl_flag, seed=0)).fit(ds_tr_ex, 1, 10)
        ol_ex, _ = evaluate_open_loop_nmse(win_tr_ex, win_te_ex, w_ex, ds_tr_ex, ds_te_ex, t_c10)
        fwl_ab[lbl] = {"p": int(w_ex.p), "ol_nmse": float(ol_ex), "family": w_ex.selected_family_}
        print(f"  {lbl:24s} | p*={w_ex.p:2d} ({w_ex.selected_family_}) | OL NMSE={ol_ex:.3e}")
    out["fwl_ablation"] = fwl_ab

    print("\n" + "=" * 98)
    print("  3. REGRESSOR CONDITIONING ABLATION (Empirical kappa(W_1) on InvertedPendulum)")
    print("=" * 98)
    sys_p = InvertedPendulum()
    ds_tr_p = sys_p.generate_dataset(20, 50, noise_std=0.0, seed=100)
    win_tr_p = extract_behavioral_windows(ds_tr_p, 1, 12)
    w_p = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_tr_p, 1, 12)
    Zp_wksl = build_past_lifted_block(win_tr_p, w_p.transform)
    W_wksl = np.vstack([np.ones((1, win_tr_p.N)), Zp_wksl, win_tr_p.U_f[:1]])
    cond_wksl = float(np.linalg.cond(W_wksl))

    S_anc = win_tr_p.S_anchor.T
    raw_poly = np.column_stack([
        S_anc[:, 0] ** 2, S_anc[:, 0] * S_anc[:, 1], S_anc[:, 1] ** 2,
        S_anc[:, 0] ** 3, S_anc[:, 0] ** 2 * S_anc[:, 1], S_anc[:, 0] * S_anc[:, 1] ** 2, S_anc[:, 1] ** 3,
    ])
    W_raw_poly = np.vstack([np.ones((1, win_tr_p.N)), win_tr_p.Y_p, raw_poly.T, win_tr_p.U_f[:1]])
    cond_raw_poly = float(np.linalg.cond(W_raw_poly))

    poly3_w = PolynomialLifter(degree=3).fit(ds_tr_p, 1, 12)
    Zp_wpoly = build_past_lifted_block(win_tr_p, poly3_w.transform)
    W_whitened_poly = np.vstack([np.ones((1, win_tr_p.N)), Zp_wpoly, win_tr_p.U_f[:1]])
    cond_whitened_poly = float(np.linalg.cond(W_whitened_poly))

    if w_p._mode == "stage3":
        def raw_wksl_fn(S: np.ndarray) -> np.ndarray:
            Ss = w_p.ambient_.standardize(S)
            F = np.cos(Ss @ w_p._Om_s3.T + w_p._b_s3[None, :]) @ w_p._Ws_s3.T if w_p.ambient_.D_rff > 0 else np.zeros((S.shape[0], w_p.p))
            if w_p.ambient_.D_poly > 0:
                from src.wksl import _poly_basis
                F = F + _poly_basis(Ss, max_deg=w_p._poly_deg_s3) @ w_p._Wp_s3.T
            return F
    else:
        raw_wksl_fn = lambda S: w_p.ambient_.transform(S) @ w_p._W_rkhs.T

    Zp_raw_wksl = build_past_lifted_block(win_tr_p, raw_wksl_fn)
    W_raw_wksl = np.vstack([np.ones((1, win_tr_p.N)), Zp_raw_wksl, win_tr_p.U_f[:1]])
    cond_raw_wksl = float(np.linalg.cond(W_raw_wksl))

    print(f"  Empirical kappa(W_1) — Raw Poly-3 (p=7)         : {cond_raw_poly:.2f}")
    print(f"  Empirical kappa(W_1) — Whitened Poly-3 (p=7)    : {cond_whitened_poly:.2f} ({cond_raw_poly/cond_whitened_poly:.1f}x)")
    print(f"  Empirical kappa(W_1) — Raw WKSL (p*={w_p.p})         : {cond_raw_wksl:.2f}")
    print(f"  Empirical kappa(W_1) — Whitened WKSL (p*={w_p.p})    : {cond_wksl:.2f} ({cond_raw_wksl/cond_wksl:.1f}x vs Raw WKSL)")
    out["conditioning"] = {
        "raw_poly3_cond": cond_raw_poly,
        "whitened_poly3_cond": cond_whitened_poly,
        "poly3_whitening_ratio": cond_raw_poly / cond_whitened_poly,
        "unwhitened_wksl_cond": cond_raw_wksl,
        "wksl_schur_cond": cond_wksl,
        "wksl_whitening_ratio": cond_raw_wksl / cond_wksl,
        "improvement_ratio": cond_raw_poly / cond_wksl,
    }

    print("\n" + "=" * 98)
    print("  4. SAMPLE-EFFICIENCY SCALING ON InvertedPendulum (n_traj in [5, 8, 12, 18, 26])")
    print("=" * 98)
    ds_te_p = sys_p.generate_dataset(10, 50, noise_std=0.0, seed=999)
    win_te_p = extract_behavioral_windows(ds_te_p, 1, 12, min_t_start=t_c12)
    sample_res = {}
    for n_tr in [5, 8, 12, 18, 26]:
        ds_sub = sys_p.generate_dataset(n_tr, 50, noise_std=0.0, seed=200)
        win_sub = extract_behavioral_windows(ds_sub, 1, 12)
        wk_sub = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_sub, 1, 12)
        pm_sub = max(1, int(wk_sub.p))
        row = {}
        print(f"  n_traj = {n_tr:2d} (N_cols = {win_sub.N:4d}):")
        for mname, lf in [
            ("Linear DeePC", LinearLifter().fit(ds_sub, 1, 12)),
            ("Delay-Koopman", DelayKoopmanLifter(extra_delays=5).fit(ds_sub, 1, 12)),
            ("RoKDeePC (2023)", RoKDeePCLifter().fit(ds_sub, 1, 12)),
            ("KB-DeePC (2025)", KBDeePCLifter(degree=2).fit(ds_sub, 1, 12)),
            ("CV-Poly (ad.)", CVPolynomialLifter().fit(ds_sub, 1, 12)),
            ("OFR-Poly (ad.)", OFRPolynomialLifter(p_max=10, include_trig=True).fit(ds_sub, 1, 12)),
            ("SINDy-MPC (ad.)", SINDyMPCLifter().fit(ds_sub, 1, 12)),
            ("RBF-TPS(50)", RBFLifter(50, "thinplate", seed=0).fit(ds_sub, 1, 12)),
            ("DeepKoopman-MLP(8)", DeepKoopmanMLPLifter(8, 32, 5, 200, seed=0).fit(ds_sub, 1, 12)),
            ("K-SPC-MLP(p*)", KoopmanSubspaceMLPLifter(pm_sub, 32, 120, seed=0).fit(ds_sub, 1, 12)),
            ("WKSL (Full)", wk_sub),
        ]:
            nmse, _ = evaluate_open_loop_nmse(win_sub, win_te_p, lf, ds_sub, ds_te_p, t_c12)
            row[mname] = {"p": int(lf.p), "ol_nmse": float(nmse)}
            print(f"    {mname:19s} | p={lf.p:4d} | Test T_f NMSE = {nmse:.3e}")
        sample_res[str(n_tr)] = row
    out["sample_efficiency"] = sample_res

    print("\n" + "=" * 98)
    print("  5. CORRECTED LORENZ ROLLOUT & SELECTION ABLATION (M8: TRUE PRE-WHITENED 9+2 & OFR 9+2)")
    print("=" * 98)
    sys_lor = ControlledLorenz()
    ds_tr_l = sys_lor.generate_dataset(24, 55, noise_std=0.01, seed=100)
    ds_te_l = sys_lor.generate_dataset(10, 55, noise_std=0.0, seed=999)
    ds_fr_l = sys_lor.generate_dataset(10, 55, noise_std=0.0, seed=20261203)
    win_tr_l = extract_behavioral_windows(ds_tr_l, 1, 12)
    win_te_l = extract_behavioral_windows(ds_te_l, 1, 12, min_t_start=t_c12)
    win_fr_l = extract_behavioral_windows(ds_fr_l, 1, 12, min_t_start=t_c12)
    ref_lor = sys_lor.default_reference(90)
    u_ref_lor = _u_ref_seq(sys_lor, ref_lor, np.array([30.0, 30.0, 5.0]), np.array([0.02, 0.02]))
    ds_lA, ds_lB = split_dataset_trajectories(ds_tr_l, val_fraction=0.5, seed=17, stratify=True)
    w_lA, w_lB = extract_behavioral_windows(ds_lA, 1, 12), extract_behavioral_windows(ds_lB, 1, 12)
    den_lB = float(np.sum((w_lB.Y_f - w_lB.Y_f.mean(1, keepdims=True)) ** 2)) + 1e-12
    den_lA = float(np.sum((w_lA.Y_f - w_lA.Y_f.mean(1, keepdims=True)) ** 2)) + 1e-12

    wk_lor = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_tr_l, 1, 12)
    cvp_lor = CVPolynomialLifter().fit(ds_tr_l, 1, 12)
    p3_dir = PolynomialLifter(degree=3).fit(ds_tr_l, 1, 12)

    def _cv_tune_iter_mu(stA, inA, stB, inB) -> float:
        zpA, zpB_ev = build_past_lifted_block(w_lA, stA), build_past_lifted_block(w_lB, stA)
        zpB, zpA_ev = build_past_lifted_block(w_lB, stB), build_past_lifted_block(w_lA, stB)
        vpA, vfA = build_offline_bilinear_inputs(w_lA, inA) if inA is not None else (None, None)
        vpB, vfB = build_offline_bilinear_inputs(w_lB, inB) if inB is not None else (None, None)
        _, best_mu = min(
            (
                0.5 * (
                    float(np.sum((causal_deepc_predict(w_lA, w_lB, zpA, zpB_ev, mu=m_c, lift_fn=stA, bil_fn=inA, V_p_tr=vpA, V_f_tr=vfA, iterated_rollout=True) - w_lB.Y_f) ** 2)) / den_lB
                    + float(np.sum((causal_deepc_predict(w_lB, w_lA, zpB, zpA_ev, mu=m_c, lift_fn=stB, bil_fn=inB, V_p_tr=vpB, V_f_tr=vfB, iterated_rollout=True) - w_lA.Y_f) ** 2)) / den_lA
                ),
                float(m_c),
            )
            for m_c in np.logspace(-7, 2, 19)
        )
        return best_mu

    # (a) Iterated state-only Poly-3 (16+0)
    stA_3 = PolynomialLifter(3)._fit_map_on_windows(w_lA)[0]
    stB_3 = PolynomialLifter(3)._fit_map_on_windows(w_lB)[0]
    stAll_3 = PolynomialLifter(3)._fit_map_on_windows(win_tr_l)[0]
    mu_it3 = _cv_tune_iter_mu(stA_3, None, stB_3, None)

    # (b) TRUE Pre-Whitened Canonical Poly (9+2) — computes ONLY the 11 retained functions & derivatives!
    stA_can, inA_can = _make_prewhitened_canonical_lorenz_9_2(w_lA)
    stB_can, inB_can = _make_prewhitened_canonical_lorenz_9_2(w_lB)
    stAll_can, inAll_can = _make_prewhitened_canonical_lorenz_9_2(win_tr_l)
    mu_can = _cv_tune_iter_mu(stA_can, inA_can, stB_can, inB_can)

    # (c) OFR-Poly Matched (9+2): 9 ERR-selected polynomial state terms + 2 canonical joint terms
    def _make_ofr_9_2(win_fit):
        from src.baselines import _fit_schur_whitener
        S_f = win_fit.S_anchor.T
        mean_f = np.mean(S_f, axis=0)
        std_f = np.std(S_f, axis=0) + 1e-8
        P_all, _ = OFRPolynomialLifter._build_candidates_and_jac(S_f, mean_f, std_f, include_trig=False)
        sel_idx = OFRPolynomialLifter._ofr_select_indices(P_all, win_fit.Y_anchor.T, win_fit.Y_f[: win_fit.n_y].T, 9)[:9]
        A_orth, W_white = _fit_schur_whitener(P_all[:, sel_idx], win_fit.Y_anchor.T)
        n_y_f = win_fit.n_y
        d_s_f = S_f.shape[1]

        def _st_ofr(X: np.ndarray) -> np.ndarray:
            Pc, _ = OFRPolynomialLifter._build_candidates_and_jac(X, mean_f, std_f, include_trig=False)
            B = np.hstack([np.ones((X.shape[0], 1), dtype=np.float64), X[:, -n_y_f:]])
            return (Pc[:, sel_idx] - B @ A_orth) @ W_white

        def _st_ofr_vj(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            Pc, Jc = OFRPolynomialLifter._build_candidates_and_jac(X, mean_f, std_f, include_trig=False)
            B = np.hstack([np.ones((X.shape[0], 1), dtype=np.float64), X[:, -n_y_f:]])
            val = (Pc[:, sel_idx] - B @ A_orth) @ W_white
            J_raw = Jc[:, sel_idx, :].copy()
            J_raw[:, :, d_s_f - n_y_f :] -= A_orth[1:, :].T[None, :, :]
            jac = np.einsum("krd,rp->kpd", J_raw, W_white)
            return val, jac

        _st_ofr.value_and_jac = _st_ofr_vj  # type: ignore[attr-defined]
        _, in_2 = _make_prewhitened_canonical_lorenz_9_2(win_fit)
        return _st_ofr, in_2

    stA_ofr, inA_ofr = _make_ofr_9_2(w_lA)
    stB_ofr, inB_ofr = _make_ofr_9_2(w_lB)
    stAll_ofr, inAll_ofr = _make_ofr_9_2(win_tr_l)
    mu_ofr = _cv_tune_iter_mu(stA_ofr, inA_ofr, stB_ofr, inB_ofr)

    # (d) Archived Post-Whitening Eigen-Truncated (9+2) (transparently documented per Editorial Review)
    p_m_st = int(wk_lor.p)
    p_m_in = int(wk_lor.certificate_.p_v_selected) if wk_lor.certificate_ else 0

    def _make_eig_trunc_poly(win_fit):
        st_full = PolynomialLifter(3)._fit_map_on_windows(win_fit)[0]
        in_full = CVPolynomialLifter._fit_joint_monomials(win_fit, 3)

        def _st_tr(S):
            return st_full(S)[:, :p_m_st]

        def _st_tr_vj(S):
            v, j = st_full.value_and_jac(S)
            return v[:, :p_m_st], j[:, :p_m_st, :]

        _st_tr.value_and_jac = _st_tr_vj  # type: ignore[attr-defined]

        def _in_tr(S, U):
            return in_full(S, U)[:, :p_m_in]

        def _in_tr_vj(S, U):
            v, jS, jU = in_full.value_and_jac(S, U)
            return v[:, :p_m_in], jS[:, :p_m_in, :], jU[:, :p_m_in, :]

        _in_tr.is_zoh_ulift = True  # type: ignore[attr-defined]
        _in_tr.value_and_jac = _in_tr_vj  # type: ignore[attr-defined]
        return _st_tr, _in_tr

    stA_eig, inA_eig = _make_eig_trunc_poly(w_lA)
    stB_eig, inB_eig = _make_eig_trunc_poly(w_lB)
    stAll_eig, inAll_eig = _make_eig_trunc_poly(win_tr_l)
    mu_eig = _cv_tune_iter_mu(stA_eig, inA_eig, stB_eig, inB_eig)

    lor_variants = [
        ("Poly-3 Direct (16+0)", p3_dir.transform, None, False, p3_dir.mu_, 16, 0, 16),
        ("Poly-3 Iterated State (16+0)", stAll_3, None, True, mu_it3, 16, 0, 16),
        ("Post-Whitening Eigen-Trunc (9+2)", stAll_eig, inAll_eig, True, mu_eig, p_m_st, p_m_in, 50),
        ("Canonical Pre-Whitened Poly (9+2)", stAll_can, inAll_can, True, mu_can, 9, 2, 11),
        ("OFR-Poly Matched (9+2)", stAll_ofr, inAll_ofr, True, mu_ofr, 9, 2, 11),
        ("CV-Poly Joint (16+34)", cvp_lor.transform, cvp_lor.bil_fn, True, cvp_lor.mu_, int(cvp_lor.p), int(cvp_lor.p_v_extra_), int(cvp_lor.n_raw_evals_)),
        (f"WKSL Supervised ({p_m_st}+{p_m_in})", wk_lor.transform, wk_lor.bil_fn, bool(wk_lor.iterated_rollout_ or wk_lor.bil_fn is not None), wk_lor.mu_, p_m_st, p_m_in, int(wk_lor.n_raw_evals_)),
    ]

    lor_ab = {}
    den_999 = float(np.sum((win_te_l.Y_f - win_te_l.Y_f.mean(1, keepdims=True)) ** 2)) + 1e-12
    den_fr = float(np.sum((win_fr_l.Y_f - win_fr_l.Y_f.mean(1, keepdims=True)) ** 2)) + 1e-12
    # 3 repeated alternating timing passes to remove single-run host jitter (Minor #15)
    timing_meds: Dict[str, List[float]] = {v[0]: [] for v in lor_variants}
    timing_p95s: Dict[str, List[float]] = {v[0]: [] for v in lor_variants}
    timing_means: Dict[str, List[float]] = {v[0]: [] for v in lor_variants}
    cl_cache_lor: Dict[str, Dict[str, Any]] = {}
    for rep in range(3):
        order_it = lor_variants if (rep % 2 == 0) else list(reversed(lor_variants))
        for vname, sfn, bfn, it_flag, mu_v, p_st, p_in, raw_d in order_it:
            cfg_l = DeePCConfig(
                Q_diag=np.array([30.0, 30.0, 5.0]), R_diag=np.array([0.02, 0.02]), R_du_diag=np.array([0.04, 0.04]),
                lambda_sigma=2e4, mu=max(1e-6, float(mu_v)), bil_rti_iters=2, use_centered_cost=True,
            )
            c_loc = LiftedDeePCController(win_tr_l, sfn, sys_lor.u_min, sys_lor.u_max, cfg_l, bil_fn=bfn, iterated_rollout=it_flag)
            r_loc = simulate_closed_loop_deepc(sys_lor, c_loc, np.array([1.1, 1.3, 0.6]), ref_lor, noise_std=0.01, seed=321, u_ref_true=u_ref_lor)
            timing_meds[vname].append(float(r_loc["solve_ms_median"]))
            timing_p95s[vname].append(float(r_loc["solve_ms_p95"]))
            timing_means[vname].append(float(r_loc["solve_ms_mean"]))
            cl_cache_lor[vname] = r_loc

    for vname, sfn, bfn, it_flag, mu_v, p_st, p_in, raw_d in lor_variants:
        yp_999 = causal_deepc_predict(win_tr_l, win_te_l, mu=mu_v, lift_fn=sfn, bil_fn=bfn, iterated_rollout=it_flag)
        yp_fr = causal_deepc_predict(win_tr_l, win_fr_l, mu=mu_v, lift_fn=sfn, bil_fn=bfn, iterated_rollout=it_flag)
        ol_999 = float(np.sum((win_te_l.Y_f - yp_999) ** 2)) / den_999
        ol_fr = float(np.sum((win_fr_l.Y_f - yp_fr) ** 2)) / den_fr
        r1 = cl_cache_lor[vname]
        ms_med = float(np.mean(timing_meds[vname]))
        ms_p95 = float(np.mean(timing_p95s[vname]))
        ms_mean = float(np.mean(timing_means[vname]))
        lor_ab[vname] = {
            "p": p_st,
            "p_v": p_in,
            "n_raw_evals": raw_d,
            "mu": float(mu_v),
            "ol_nmse": ol_999,
            "ol_nmse_fresh": ol_fr,
            "cl_rmse": float(r1["tracking_rmse"]),
            "ss_rmse": float(r1["steady_state_rmse"]),
            "closed_loop_cost": float(r1["closed_loop_cost"]),
            "solve_ms_mean": ms_mean,
            "solve_ms_median": ms_med,
            "solve_ms_p95": ms_p95,
        }
        print(
            f"  {vname:34s} | p={p_st:2d}+{p_in:2d} (rawD={raw_d:2d}) | OL999={ol_999:.3e} | "
            f"OLfr={ol_fr:.3e} | RMSE={r1['tracking_rmse']:.4f} | med/p95={ms_med:.2f}/{ms_p95:.2f}ms"
        )
    out["lorenz_rollout_ablation"] = lor_ab

    print("\n" + "=" * 98)
    print("  6. CSTR STEADY-STATE ADMISSIBILITY & TRANSIENT TRAJECTORY CHECK (M9 & Appendix A)")
    print("=" * 98)
    def _cstr_eq_u(x2_val: float) -> Tuple[float, float]:
        a = 0.078 * float(np.exp(x2_val / (1.0 + x2_val / 20.0)))
        x1_e = a / (1.0 + a)
        u_e = (10.5 * x1_e - 1.35 * x2_val) / (x2_val - 1.8)
        return x1_e, u_e

    x1_225, u_225 = _cstr_eq_u(2.25)
    x1_210, u_210 = _cstr_eq_u(2.10)
    x1_360, u_360 = _cstr_eq_u(3.60)
    x_eq_360 = np.array([x1_360, 3.60], dtype=np.float64)
    x_cl_67 = np.array(ab_cstr["WKSL (Active Channels)"]["x_at_67"], dtype=np.float64)

    # Constant u=+2.2 from x_eq(3.60) and x_cl(67)
    def _trace_cooling(x_start: np.ndarray, k_heat_steps: int = 0) -> Dict[str, Any]:
        xc = x_start.copy()
        xs_t = [xc.copy()]
        for stp in range(500):
            u_in = -2.2 if stp < k_heat_steps else 2.2
            xc = sys_cstr.step(xc, np.array([u_in]))
            xs_t.append(xc.copy())
        arr = np.array(xs_t)
        idx_min = int(np.argmin(arr[:100, 1]))
        return {
            "min_x2": float(arr[idx_min, 1]),
            "step_of_min": idx_min,
            "x2_at_step33": float(arr[33, 1]),
            "peak_x2": float(np.max(arr[:50, 1])),
            "x_asymptotic": [float(arr[-1, 0]), float(arr[-1, 1])],
        }

    tr_eq360_const = _trace_cooling(x_eq_360, 0)
    tr_eq360_heat4 = _trace_cooling(x_eq_360, 4)
    tr_cl67_const = _trace_cooling(x_cl_67, 0)
    tr_cl67_heat5 = _trace_cooling(x_cl_67, 5)
    out["cstr_reachability"] = {
        "target_225": {"x1_eq": x1_225, "u_eq": u_225, "admissible": abs(u_225) <= 2.2},
        "target_210": {"x1_eq": x1_210, "u_eq": u_210, "admissible": abs(u_210) <= 2.2},
        "upper_branch_eq_at_umax": tr_eq360_const["x_asymptotic"],
        "from_eq360_const_u22": tr_eq360_const,
        "from_eq360_4heat_then_cool": tr_eq360_heat4,
        "x_cl_at_step_67": [float(v) for v in x_cl_67],
        "from_cl67_const_u22": tr_cl67_const,
        "from_cl67_5heat_then_cool": tr_cl67_heat5,
    }
    print(f"  Admissible equilibrium x2=2.25 : u* = {u_225:.4f} (in [-2.2, 2.2])")
    print(f"  Inadmissible equilibrium x2=2.10: u* = {u_210:.4f} (> 2.2)")
    print(f"  Unique upper-branch eq under u=+2.2: x2_inf = {tr_eq360_const['x_asymptotic'][1]:.4f}")
    print(f"  Transient from x_eq(3.60) under u=+2.2: min x2 = {tr_eq360_const['min_x2']:.4f} at step {tr_eq360_const['step_of_min']} (4x heat -> {tr_eq360_heat4['min_x2']:.4f})")
    print(f"  Transient from x_cl(67) under u=+2.2  : min x2 = {tr_cl67_const['min_x2']:.4f} at step {tr_cl67_const['step_of_min']} (5x heat -> {tr_cl67_heat5['min_x2']:.4f})")

    print("\n" + "=" * 98)
    print("  7. PartialObsDuffing REGULARIZED PCA & SATURATION-ENVELOPE ABLATION (M5 & Q4)")
    print("=" * 98)
    sys_po = PartialObsDuffing()
    t_c_po = common_test_t_start(3, 3, extra_delays=5)
    ds_tr_po = sys_po.generate_dataset(20, 55, noise_std=0.015, seed=100)
    ds_te_po = sys_po.generate_dataset(10, 55, noise_std=0.0, seed=999)
    win_tr_po = extract_behavioral_windows(ds_tr_po, 3, 10, 3)
    win_te_po = extract_behavioral_windows(ds_te_po, 3, 10, 3, min_t_start=t_c_po)
    ref_po = sys_po.default_reference(90)
    u_ref_po = _u_ref_seq(sys_po, ref_po, np.array([25.0]), np.array([0.08]))
    oos_ref_po = np.where(np.arange(90) * sys_po.dt < 2.4, 1.65, np.where(np.arange(90) * sys_po.dt < 4.8, -1.55, 0.0))[:, None]
    u_ref_po_oos = _u_ref_seq(sys_po, oos_ref_po, np.array([25.0]), np.array([0.08]))

    po_ab = {}
    for lbl, cfg_po in [
        ("Reg-PCA (2e-3) + B=2.6 (Default)", WKSLConfig(p_max=10, enable_stage3=True, seed=0)),
        ("Reg-PCA (5e-4) + B=2.6", WKSLConfig(p_max=10, enable_stage3=True, wiener_reg_rel=5e-4, seed=0)),
        ("Reg-PCA (1e-2) + B=2.6", WKSLConfig(p_max=10, enable_stage3=True, wiener_reg_rel=1e-2, seed=0)),
        ("Plain Std + B=2.6 (No PCA)", WKSLConfig(p_max=10, enable_stage3=True, wiener_pca_override=False, soft_bound_override=2.6, seed=0)),
        ("Unreg Whitening + B=2.6 (lam=0)", WKSLConfig(p_max=10, enable_stage3=True, wiener_pca_override=True, wiener_reg_rel=0.0, soft_bound_override=2.6, seed=0)),
        ("Reg-PCA + B=inf (No Sat)", WKSLConfig(p_max=10, enable_stage3=True, soft_bound_override=0.0, seed=0)),
    ]:
        w_po = WKSLLifter(cfg_po).fit(ds_tr_po, 3, 10, 3)
        ol_po, _ = evaluate_open_loop_nmse(win_tr_po, win_te_po, w_po, ds_tr_po, ds_te_po, t_c_po)
        cfg_cl_po = DeePCConfig(Q_diag=np.array([25.0]), R_diag=np.array([0.08]), R_du_diag=np.array([0.10]), lambda_sigma=1e4, mu=max(1e-6, w_po.mu_), use_centered_cost=True)
        c_nom = LiftedDeePCController(win_tr_po, w_po.transform if w_po.p > 0 else None, sys_po.u_min, sys_po.u_max, cfg_cl_po, bil_fn=w_po.bil_fn, iterated_rollout=bool(w_po.iterated_rollout_))
        r_nom = simulate_closed_loop_deepc(sys_po, c_nom, np.array([-1.0, 0.3]), ref_po, noise_std=0.015, seed=321, u_ref_true=u_ref_po)
        c_oos = LiftedDeePCController(win_tr_po, w_po.transform if w_po.p > 0 else None, sys_po.u_min, sys_po.u_max, cfg_cl_po, bil_fn=w_po.bil_fn, iterated_rollout=bool(w_po.iterated_rollout_))
        r_oos = simulate_closed_loop_deepc(sys_po, c_oos, np.array([-2.2, 1.8]), oos_ref_po, noise_std=0.015, seed=321, u_ref_true=u_ref_po_oos)
        po_ab[lbl] = {
            "family": w_po.selected_family_, "p": int(w_po.p),
            "ol_nmse": float(ol_po),
            "nom_cl_rmse": float(r_nom["tracking_rmse"]), "nom_div": bool(r_nom["diverged"]),
            "oos_cl_rmse": float(r_oos["tracking_rmse"]), "oos_div": bool(r_oos["diverged"]),
        }
        print(f"  {lbl:34s} | p={w_po.p:2d} | OL={ol_po:.3e} | Nom RMSE={r_nom['tracking_rmse']:.4f} (div={r_nom['diverged']}) | OOS RMSE={r_oos['tracking_rmse']:.4f} (div={r_oos['diverged']})")
    out["partial_obs_pca_ablation"] = po_ab

    print("\n" + "=" * 98)
    print("  8. SAMPLING-PERIOD Delta_t ZOH SCALING SWEEP ON BilinearDCMotor (Q5 & Minor #11)")
    print("=" * 98)
    dt_sweep = {}
    for dt_val in [0.02, 0.04, 0.08, 0.12]:
        s_dt = BilinearDCMotor(dt=dt_val)
        ds_tr_dt = s_dt.generate_dataset(18, 50, noise_std=0.0, seed=100)
        ds_te_dt = s_dt.generate_dataset(10, 50, noise_std=0.0, seed=999)
        w_tr_dt = extract_behavioral_windows(ds_tr_dt, 1, 10)
        w_te_dt = extract_behavioral_windows(ds_te_dt, 1, 10, min_t_start=t_c10)
        ref_dt = s_dt.default_reference(80)
        uref_dt = _u_ref_seq(s_dt, ref_dt, np.array([0.0, 25.0]), np.array([0.05]))

        # Quantify exact quadratic-in-u ZOH curvature |y(x,u) + y(x,-u) - 2*y(x,0)| / 2 at u=u_max
        S_probe = w_te_dt.S_anchor.T[:100]
        u_hi = np.array([2.0])
        zoh_quad = np.array([
            0.5 * np.linalg.norm(s_dt.step(x, u_hi) + s_dt.step(x, -u_hi) - 2.0 * s_dt.step(x, np.zeros(1)))
            for x in S_probe
        ])
        zoh_quad_rms = float(np.sqrt(np.mean(zoh_quad ** 2)))

        w_act = WKSLLifter(WKSLConfig(p_max=10, enable_auto_bilinear=True, enable_stage3=True, seed=0)).fit(ds_tr_dt, 1, 10)
        w_st = WKSLLifter(WKSLConfig(p_max=10, enable_auto_bilinear=False, enable_stage3=True, seed=0)).fit(ds_tr_dt, 1, 10)
        ol_act, _ = evaluate_open_loop_nmse(w_tr_dt, w_te_dt, w_act, ds_tr_dt, ds_te_dt, t_c10)
        ol_st, _ = evaluate_open_loop_nmse(w_tr_dt, w_te_dt, w_st, ds_tr_dt, ds_te_dt, t_c10)

        c_act = LiftedDeePCController(
            w_tr_dt, w_act.transform if w_act.p > 0 else None, s_dt.u_min, s_dt.u_max,
            DeePCConfig(Q_diag=np.array([0.0, 25.0]), R_diag=np.array([0.05]), R_du_diag=np.array([0.05]), lambda_sigma=2e4, mu=max(1e-6, w_act.mu_), use_centered_cost=True),
            bil_fn=w_act.bil_fn, iterated_rollout=bool(w_act.iterated_rollout_),
        )
        c_st = LiftedDeePCController(
            w_tr_dt, w_st.transform if w_st.p > 0 else None, s_dt.u_min, s_dt.u_max,
            DeePCConfig(Q_diag=np.array([0.0, 25.0]), R_diag=np.array([0.05]), R_du_diag=np.array([0.05]), lambda_sigma=2e4, mu=max(1e-6, w_st.mu_), use_centered_cost=True),
            bil_fn=None, iterated_rollout=False,
        )
        r_act = simulate_closed_loop_deepc(s_dt, c_act, np.array([0.9, -0.7]), ref_dt, noise_std=0.0, seed=321, u_ref_true=uref_dt)
        r_st = simulate_closed_loop_deepc(s_dt, c_st, np.array([0.9, -0.7]), ref_dt, noise_std=0.0, seed=321, u_ref_true=uref_dt)
        dt_sweep[str(dt_val)] = {
            "dt": dt_val,
            "zoh_u2_rms": zoh_quad_rms,
            "zoh_u2_over_dt2": float(zoh_quad_rms / (dt_val ** 2)),
            "p_star": int(w_act.p),
            "p_v_star": int(w_act.certificate_.p_v_selected) if w_act.certificate_ else 0,
            "channel_kind": str(w_act.certificate_.channel_kind_selected) if w_act.certificate_ else "none",
            "ol_nmse_active": float(ol_act),
            "ol_nmse_state_only": float(ol_st),
            "cl_rmse_active": float(r_act["tracking_rmse"]),
            "cl_rmse_state_only": float(r_st["tracking_rmse"]),
        }
        print(
            f"  dt={dt_val:.2f}s | ZOH u^2 RMS={zoh_quad_rms:.4e} (/{dt_val**2:.4f}={zoh_quad_rms/dt_val**2:.3f}) | "
            f"p_v={dt_sweep[str(dt_val)]['p_v_star']} ({dt_sweep[str(dt_val)]['channel_kind']}) | "
            f"OL: {ol_st:.2e}->{ol_act:.2e} | CL: {r_st['tracking_rmse']:.4f}->{r_act['tracking_rmse']:.4f}"
        )
    out["dt_zoh_scaling"] = dt_sweep

    print("\n" + "=" * 98)
    print("  9. ONE-AT-A-TIME HYPERPARAMETER SENSITIVITY (M6: InvertedPendulum & ExothermicCSTR)")
    print("=" * 98)
    ref_p = sys_p.default_reference(90)
    u_ref_p = _u_ref_seq(sys_p, ref_p, np.array([30.0, 2.0]), np.array([0.02]))
    sens_grid = [
        ("default", {}),
        ("eta=0.005", {"dim_penalty": 0.005}),
        ("eta=0.040", {"dim_penalty": 0.040}),
        ("tau_ord=0.005", {"parsimony_tol": 0.005}),
        ("tau_ord=0.030", {"parsimony_tol": 0.030}),
        ("tau_bil=0.020", {"bilinear_threshold": 0.020}),
        ("tau_bil=0.080", {"bilinear_threshold": 0.080}),
        ("gamma=0.75", {"horizon_decay": 0.75}),
        ("gamma=0.95", {"horizon_decay": 0.95}),
        ("B=2.0", {"soft_bound_override": 2.0}),
        ("B=4.0", {"soft_bound_override": 4.0}),
        ("B=inf", {"soft_bound_override": 0.0}),
    ]
    import concurrent.futures
    sens_out: Dict[str, Any] = {"InvertedPendulum": {}, "ExothermicCSTR": {}}
    for pkey, syso, ds_tr_s, ds_te_s, w_tr_s, w_te_s, T_fs, nstd_s, x0_s, ref_s, uref_s, Qs, Rs, Rdus, tc_s in [
        ("InvertedPendulum", sys_p, ds_tr_p, ds_te_p, win_tr_p, win_te_p, 12, 0.0, np.array([-1.4, 0.5]), ref_p, u_ref_p, np.array([30.0, 2.0]), np.array([0.02]), np.array([0.05]), t_c12),
        ("ExothermicCSTR", sys_cstr, ds_tr_c, ds_te_c, win_tr_c, win_te_c, 10, 0.01, np.array([0.12, 0.80]), ref_cstr, u_ref_cstr, np.array([0.0, 25.0]), np.array([0.05]), np.array([0.05]), t_c10),
    ]:
        print(f"  [{pkey}]")
        def _eval_one_hp(item):
            s_lbl, kw = item
            w_s = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=False, seed=0, **kw)).fit(ds_tr_s, 1, T_fs, 1)
            ol_s, _ = evaluate_open_loop_nmse(w_tr_s, w_te_s, w_s, ds_tr_s, ds_te_s, tc_s)
            c_s = LiftedDeePCController(
                w_tr_s, w_s.transform if w_s.p > 0 else None, syso.u_min, syso.u_max,
                DeePCConfig(Q_diag=Qs, R_diag=Rs, R_du_diag=Rdus, lambda_sigma=2e4, mu=max(1e-6, w_s.mu_), use_centered_cost=True),
                bil_fn=w_s.bil_fn, iterated_rollout=bool(w_s.iterated_rollout_),
            )
            r_s = simulate_closed_loop_deepc(syso, c_s, x0_s, ref_s, noise_std=nstd_s, seed=321, u_ref_true=uref_s)
            pv_s = int(w_s.certificate_.p_v_selected) if w_s.certificate_ else 0
            return s_lbl, {
                "family": w_s.selected_family_, "p": int(w_s.p), "p_v": pv_s,
                "ol_nmse": float(ol_s), "cl_rmse": float(r_s["tracking_rmse"]), "diverged": bool(r_s["diverged"]),
            }
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as tp:
            for s_lbl, res_hp in tp.map(_eval_one_hp, sens_grid):
                sens_out[pkey][s_lbl] = res_hp
                print(f"    {s_lbl:14s} | fam={res_hp['family']:14s} p={res_hp['p']:2d} p_v={res_hp['p_v']} | OL={res_hp['ol_nmse']:.3e} | CL={res_hp['cl_rmse']:.4f}")
    out["hyperparameter_sensitivity"] = sens_out

    print("\n" + "=" * 98)
    print(" 10. REPEATED-SPLIT CV STABILITY (Q1 & M7) & T_ini = 2 FULL-STATE SENSITIVITY (Q6)")
    print("=" * 98)
    # 10a. Repeated 2-fold CV (3 different outer split seeds) vs single 2-fold CV across 5 datasets on InvertedPendulum & ExothermicCSTR
    cv_stab: Dict[str, Any] = {}
    for pkey, syso, ntr_s, T_fs, nstd_s in [
        ("InvertedPendulum", sys_p, 20, 12, 0.0),
        ("ExothermicCSTR", sys_cstr, 22, 10, 0.01),
    ]:
        ds_te_loc = syso.generate_dataset(10, 50, noise_std=0.0, seed=999)
        win_te_loc = extract_behavioral_windows(ds_te_loc, 1, T_fs, 1, min_t_start=t_c12)
        single_ps, single_ols, rep_ps, rep_ols = [], [], [], []
        for s_idx in range(5):
            ds_loc = syso.generate_dataset(ntr_s, 50, noise_std=nstd_s, seed=100 + 13 * s_idx)
            w_tr_loc = extract_behavioral_windows(ds_loc, 1, T_fs, 1)
            # Single 2-fold split (default outer_split_seed=17)
            w_single = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=False, seed=s_idx, outer_split_seed=17)).fit(ds_loc, 1, T_fs, 1)
            ol_sg, _ = evaluate_open_loop_nmse(w_tr_loc, win_te_loc, w_single, ds_loc, ds_te_loc, t_c12)
            single_ps.append(int(w_single.p))
            single_ols.append(float(ol_sg))
            # 3x repeated 2-fold split consensus: evaluate candidate orders averaged over 3 independent splits
            split_ps = [int(w_single.p)]
            for sp_seed in (29, 43):
                w_sp = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=False, seed=s_idx, outer_split_seed=sp_seed)).fit(ds_loc, 1, T_fs, 1)
                split_ps.append(int(w_sp.p))
            med_p = int(round(float(np.median(split_ps))))
            w_rep = WKSLLifter(WKSLConfig(p_max=max(1, med_p), enable_stage3=False, seed=s_idx, outer_split_seed=17)).fit(ds_loc, 1, T_fs, 1)
            ol_rp, _ = evaluate_open_loop_nmse(w_tr_loc, win_te_loc, w_rep, ds_loc, ds_te_loc, t_c12)
            rep_ps.append(int(w_rep.p))
            rep_ols.append(float(ol_rp))
        cv_stab[pkey] = {
            "single_2fold_p": single_ps,
            "single_2fold_p_std": float(np.std(single_ps, ddof=1)),
            "single_2fold_ol_mean": float(np.mean(single_ols)),
            "repeated_3x2_p": rep_ps,
            "repeated_3x2_p_std": float(np.std(rep_ps, ddof=1)),
            "repeated_3x2_ol_mean": float(np.mean(rep_ols)),
        }
        print(
            f"  [CV Stab | {pkey:16s}] 1x2-fold p={single_ps} (SD={np.std(single_ps,ddof=1):.2f}, OL={np.mean(single_ols):.3e}) "
            f"vs 3x2-fold p={rep_ps} (SD={np.std(rep_ps,ddof=1):.2f}, OL={np.mean(rep_ols):.3e})"
        )
    out["cv_split_stability"] = cv_stab

    # 10b. T_ini = 2 sensitivity on full-state InvertedPendulum & ExothermicCSTR (Q6)
    tini_ab: Dict[str, Any] = {}
    for pkey, syso, ds_tr_s, ds_te_s, T_fs, nstd_s, x0_s, ref_s, uref_s, Qs, Rs, Rdus in [
        ("InvertedPendulum", sys_p, ds_tr_p, ds_te_p, 12, 0.0, np.array([-1.4, 0.5]), ref_p, u_ref_p, np.array([30.0, 2.0]), np.array([0.02]), np.array([0.05])),
        ("ExothermicCSTR", sys_cstr, ds_tr_c, ds_te_c, 10, 0.01, np.array([0.12, 0.80]), ref_cstr, u_ref_cstr, np.array([0.0, 25.0]), np.array([0.05]), np.array([0.05])),
    ]:
        tini_ab[pkey] = {}
        t_c_2 = common_test_t_start(2, 1, extra_delays=5)
        for ti in (1, 2):
            w_tr_ti = extract_behavioral_windows(ds_tr_s, ti, T_fs, 1)
            w_te_ti = extract_behavioral_windows(ds_te_s, ti, T_fs, 1, min_t_start=t_c_2)
            w_ti = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_tr_s, ti, T_fs, 1)
            ol_ti, _ = evaluate_open_loop_nmse(w_tr_ti, w_te_ti, w_ti, ds_tr_s, ds_te_s, t_c_2)
            c_ti = LiftedDeePCController(
                w_tr_ti, w_ti.transform if w_ti.p > 0 else None, syso.u_min, syso.u_max,
                DeePCConfig(Q_diag=Qs, R_diag=Rs, R_du_diag=Rdus, lambda_sigma=2e4, mu=max(1e-6, w_ti.mu_), use_centered_cost=True),
                bil_fn=w_ti.bil_fn, iterated_rollout=bool(w_ti.iterated_rollout_),
            )
            r_ti = simulate_closed_loop_deepc(syso, c_ti, x0_s, ref_s, noise_std=nstd_s, seed=321, u_ref_true=uref_s)
            pv_ti = int(w_ti.certificate_.p_v_selected) if w_ti.certificate_ else 0
            tini_ab[pkey][f"T_ini={ti}"] = {
                "p": int(w_ti.p), "p_v": pv_ti, "family": w_ti.selected_family_,
                "ol_nmse": float(ol_ti), "cl_rmse": float(r_ti["tracking_rmse"]), "diverged": bool(r_ti["diverged"]),
            }
            print(f"  [T_ini | {pkey:16s}] T_ini={ti}: fam={w_ti.selected_family_:14s} p={w_ti.p}, p_v={pv_ti} | OL={ol_ti:.3e} | CL={r_ti['tracking_rmse']:.4f}")
    out["tini_fullstate_sensitivity"] = tini_ab

    with open("results/ablation_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved all 10 ablation & sensitivity results to results/ablation_results.json in {time.perf_counter()-t0_all:.1f}s")


if __name__ == "__main__":
    run_ablation_and_scaling()
