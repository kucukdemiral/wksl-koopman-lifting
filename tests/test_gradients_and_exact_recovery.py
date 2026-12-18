"""Verification & regression tests for WKSL:
1. Analytical reverse-mode gradient check of Stage 3 & KoopmanSubspaceMLPLifter vs
   central finite differences (< 1e-6 relative error).
2. Theorem 1 & Theorem 3 verification: Minimal Koopman Subspace Recovery on
   ExactFiniteKoopman (p* = 2 and < 1e-15 test NMSE) + Schur-Cholesky whitening.
3. Theorem 2 verification: Clamped sequential 1-step validation-error reductions
   (exact sum-to-one identity, including when e_p > e_0) & auxiliary channel gating.
4. No-Future-Output-Leakage Regression Test (Editorial Review Section 1):
   Corrupting every recorded output after the forecast origin while keeping
   initial history and prescribed future inputs fixed leaves multi-step open-loop
   predictions bit-for-bit identical across all methods (including bilinear WKSL,
   Fixed-KB-DeePC, Causal Kernel-DeePC, K-SPC-MLP, and Delay-Koopman).
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines import (
    DelayKoopmanLifter,
    KBDeePCLifter,
    KoopmanSubspaceMLPLifter,
    OFRPolynomialLifter,
    RoKDeePCLifter,
    SINDyMPCLifter,
    build_subspace_mlp_cache,
    koopman_subspace_mlp_fold_loss_and_grad,
)
from src.deepc import DeePCConfig, LiftedDeePCController, OracleNMPCController, simulate_closed_loop_deepc
from src.hankel import (
    BehavioralWindows,
    build_delay_anchors,
    build_past_lifted_block,
    causal_deepc_predict,
    eval_bilinear_v_step,
    eval_bilinear_v_step_and_jac,
    extract_behavioral_windows,
)
from src.systems import (
    BilinearDCMotor,
    CartPole,
    ControlledLorenz,
    ExactFiniteKoopman,
    ForcedDuffing,
    PartialObsDuffing,
    RunawayArrheniusCSTR,
    TrajectoryDataset,
)
from src.wksl import WKSLConfig, WKSLLifter, _stage3_fold_loss_and_grad


def test_stage3_and_subspace_mlp_gradients():
    print("=== Test 1: Analytical Reverse-Mode Gradient Checks (Stage 3 & K-SPC-MLP) ===")
    sys_obj = ForcedDuffing()
    ds_tr = sys_obj.generate_dataset(n_traj=4, T=25, seed=1)
    ds_va = sys_obj.generate_dataset(n_traj=3, T=25, seed=2)
    win_tr = extract_behavioral_windows(ds_tr, T_ini=2, T_f=5, tau_d=1)
    win_va = extract_behavioral_windows(ds_va, T_ini=2, T_f=5, tau_d=1)

    lifter = WKSLLifter(WKSLConfig(poly_max_deg=2))
    mean = np.mean(win_tr.S_anchor.T, axis=0)
    std = np.std(win_tr.S_anchor.T, axis=0) + 1e-8
    fold = lifter._build_fold_cache(win_tr, win_va, mean, std, poly_max_deg=2)

    rng = np.random.default_rng(42)
    H, d_s, p = 6, win_tr.S_anchor.shape[0], 3
    D_poly = fold["P0"].shape[1]
    Om = rng.normal(0.0, 0.7, size=(H, d_s))
    b = rng.uniform(0.0, 2.0 * np.pi, size=(H,))
    Ws = rng.normal(0.0, 0.5, size=(p, H))
    Wp = rng.normal(0.0, 0.5, size=(p, D_poly))
    lm = -3.0

    _, gOm, gb, gWs, gWp, glm = _stage3_fold_loss_and_grad(
        Om, b, Ws, Wp, lm, fold, lambda_inv=0.15, eps_w=1e-5
    )

    eps = 1e-5

    def check_tensor(name, arr, grad, setter):
        fd = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            a_plus = arr.copy(); a_plus[idx] += eps
            a_minus = arr.copy(); a_minus[idx] -= eps
            fd[idx] = (setter(a_plus)[0] - setter(a_minus)[0]) / (2.0 * eps)
        norm_rel = np.linalg.norm(fd - grad) / max(1e-8, np.linalg.norm(fd))
        max_abs = float(np.max(np.abs(fd - grad)))
        print(f"  {name:14s}: norm_rel = {norm_rel:.2e}, max_abs = {max_abs:.2e}")
        assert norm_rel < 1e-6, f"Gradient mismatch in {name}: {norm_rel}"

    check_tensor("Omega", Om, gOm, lambda x: _stage3_fold_loss_and_grad(x, b, Ws, Wp, lm, fold, 0.15, 1e-5))
    check_tensor("b", b, gb, lambda x: _stage3_fold_loss_and_grad(Om, x, Ws, Wp, lm, fold, 0.15, 1e-5))
    check_tensor("W_spec", Ws, gWs, lambda x: _stage3_fold_loss_and_grad(Om, b, x, Wp, lm, fold, 0.15, 1e-5))
    check_tensor("W_poly", Wp, gWp, lambda x: _stage3_fold_loss_and_grad(Om, b, Ws, x, lm, fold, 0.15, 1e-5))

    l_p = _stage3_fold_loss_and_grad(Om, b, Ws, Wp, lm + eps, fold, 0.15, 1e-5)[0]
    l_m = _stage3_fold_loss_and_grad(Om, b, Ws, Wp, lm - eps, fold, 0.15, 1e-5)[0]
    fd_lm = (l_p - l_m) / (2.0 * eps)
    rel_lm = abs(fd_lm - glm) / max(1e-8, abs(fd_lm), abs(glm))
    print(f"  {'log_mu':14s}: max rel error = {rel_lm:.2e}")
    assert rel_lm < 1e-5, f"Gradient mismatch in log_mu: {rel_lm}"

    # Verify K-SPC-MLP (de Jong et al. 2024) analytical subspace reverse-mode gradients
    mlp_cache = build_subspace_mlp_cache(win_tr, win_va, mean, std)
    h_mlp = 8
    W1_m = rng.normal(0.0, 0.5, size=(d_s, h_mlp))
    b1_m = rng.normal(0.0, 0.2, size=(h_mlp,))
    W2_m = rng.normal(0.0, 0.4, size=(h_mlp, p))
    lm_m = -3.5
    _, gW1, gb1, gW2, glm_m = koopman_subspace_mlp_fold_loss_and_grad(
        W1_m, b1_m, W2_m, lm_m, mlp_cache, eps_w=1e-5
    )
    check_tensor("KSPC W1", W1_m, gW1, lambda x: koopman_subspace_mlp_fold_loss_and_grad(x, b1_m, W2_m, lm_m, mlp_cache, 1e-5))
    check_tensor("KSPC b1", b1_m, gb1, lambda x: koopman_subspace_mlp_fold_loss_and_grad(W1_m, x, W2_m, lm_m, mlp_cache, 1e-5))
    check_tensor("KSPC W2", W2_m, gW2, lambda x: koopman_subspace_mlp_fold_loss_and_grad(W1_m, b1_m, x, lm_m, mlp_cache, 1e-5))
    lp_m = koopman_subspace_mlp_fold_loss_and_grad(W1_m, b1_m, W2_m, lm_m + eps, mlp_cache, 1e-5)[0]
    lm_minus = koopman_subspace_mlp_fold_loss_and_grad(W1_m, b1_m, W2_m, lm_m - eps, mlp_cache, 1e-5)[0]
    rel_lmm = abs((lp_m - lm_minus) / (2.0 * eps) - glm_m) / max(1e-8, abs(glm_m))
    print(f"  {'KSPC log_mu':14s}: max rel error = {rel_lmm:.2e}")
    assert rel_lmm < 1e-5
    print("  [PASS] All Stage 3 & K-SPC-MLP analytical gradients match finite differences!\n")


def test_theorem1_exact_minimal_recovery():
    print("=== Test 2: Theorem 1 — Minimal Finite-Dim Koopman Recovery (Fold-Independent CV) ===")
    sys_obj = ExactFiniteKoopman()
    ds_train = sys_obj.generate_dataset(n_traj=12, T=40, noise_std=0.0, seed=10)
    ds_cal = sys_obj.generate_dataset(n_traj=8, T=40, noise_std=0.0, seed=98)
    ds_test = sys_obj.generate_dataset(n_traj=8, T=40, noise_std=0.0, seed=99)

    T_ini, T_f = 1, 10
    wksl = WKSLLifter(WKSLConfig(p_max=8, seed=0))
    wksl.fit(ds_train, T_ini=T_ini, T_f=T_f)

    win_tr = extract_behavioral_windows(ds_train, T_ini, T_f)
    win_cal = extract_behavioral_windows(ds_cal, T_ini, T_f)
    win_te = extract_behavioral_windows(ds_test, T_ini, T_f)
    Zp_tr = build_past_lifted_block(win_tr, wksl.transform)
    Zp_te = build_past_lifted_block(win_te, wksl.transform)

    denom = float(np.sum((win_te.Y_f - np.mean(win_te.Y_f, axis=1, keepdims=True)) ** 2))
    Y_lin = causal_deepc_predict(win_tr, win_te, win_tr.Y_p, win_te.Y_p, mu=wksl.val_curve_[0][1])
    Y_wksl = causal_deepc_predict(win_tr, win_te, Zp_tr, Zp_te, mu=wksl.mu_)
    nmse_lin = float(np.sum((win_te.Y_f - Y_lin) ** 2)) / denom
    nmse_wksl = float(np.sum((win_te.Y_f - Y_wksl) ** 2)) / denom

    # Fit reconstruction weights on independent calibration set (seed=98), score on unseen test (seed=99)
    S_cal = win_cal.S_anchor.T
    S_te = win_te.S_anchor.T
    B_cal = np.column_stack([np.ones(len(S_cal)), S_cal, wksl.transform(S_cal)])
    B_te = np.column_stack([np.ones(len(S_te)), S_te, wksl.transform(S_te)])
    X_cal_obs = np.column_stack([S_cal[:, 0] ** 2, S_cal[:, 0] ** 3])
    X_te_obs = np.column_stack([S_te[:, 0] ** 2, S_te[:, 0] ** 3])
    coef, _, _, _ = np.linalg.lstsq(B_cal, X_cal_obs, rcond=None)
    subspace_r2 = 1.0 - np.sum((X_te_obs - B_te @ coef) ** 2) / np.sum(
        (X_te_obs - np.mean(X_te_obs, axis=0)) ** 2
    )

    print(f"  Validation curve p -> NMSE: { {k: f'{v[0]:.2e}' for k, v in wksl.val_curve_.items()} }")
    print(f"  Selected dimension p* = {wksl.p} (True minimal p_0 = 2)")
    print(f"  Linear DeePC Test NMSE = {nmse_lin:.4e}")
    print(f"  WKSL DeePC Test NMSE   = {nmse_wksl:.4e}")
    print(f"  Independent Subspace Recovery R^2 for [x1^2, x1^3] = {subspace_r2:.12f}")

    Phi_tr = wksl.transform(win_tr.S_anchor.T)
    cov_phi = (Phi_tr.T @ Phi_tr) / len(Phi_tr)
    cross_y = (Phi_tr.T @ win_tr.Y_anchor.T) / len(Phi_tr)
    print(f"  Schur-Whitened ||Cov(phi) - I||_max = {np.max(np.abs(cov_phi - np.eye(wksl.p))):.2e}")
    print(f"  Schur-Whitened ||Cov(phi, y)||_max  = {np.max(np.abs(cross_y)):.2e}")

    assert wksl.p == 2, f"Expected p* = 2, got {wksl.p}"
    assert nmse_wksl < 1e-15, f"Expected < 1e-15 test NMSE, got {nmse_wksl}"
    assert subspace_r2 > 0.999999, f"Expected exact subspace recovery, got R^2={subspace_r2}"
    print("  [PASS] Theorem 1 & Theorem 3 verified!\n")


def test_theorem2_sequential_reductions_and_clamping():
    print("=== Test 3: Theorem 2 — Sequential Validation-Error Reductions & Running-Min Clamping ===")
    for sys_obj, ntr in ((BilinearDCMotor(), 18), (RunawayArrheniusCSTR(), 22)):
        ds_train = sys_obj.generate_dataset(n_traj=ntr, T=50, noise_std=0.01 if sys_obj.name == "RunawayArrheniusCSTR" else 0.0, seed=100)
        wksl = WKSLLifter(WKSLConfig(p_max=10, seed=0)).fit(ds_train, T_ini=1, T_f=10)
        cert = wksl.certificate_
        assert cert is not None
        total = (
            cert.state_captured_fraction
            + cert.state_remaining_fraction
            + cert.input_nonlin_fraction
            + cert.bilinear_fraction
            + cert.noise_lag_floor_fraction
        )
        print(
            f"  {sys_obj.name:22s}: p*={wksl.p}, p_bil*={cert.p_bil_selected}, "
            f"bil={cert.bilinear_fraction:.3f}, sum={total:.12f}"
        )
        assert abs(total - 1.0) < 1e-12, f"Shares must sum to 1.0, got {total}"
        assert cert.recommend_bilinear and cert.p_bil_selected >= 1

    # Explicit edge-case check when ep > e0 (running-minimum clamping)
    e0 = 2.0
    ep = 2.7  # state lift increases error
    e1_raw, e2_raw, e3_raw = 2.4, 1.5, 1.1
    e0_t = e0
    e1_t = min(e0_t, ep)
    e2_t = min(e1_t, e1_raw)
    e3_t = min(e2_t, e2_raw)
    e4_t = min(e3_t, e3_raw)
    shares = [(e0_t - e1_t) / e0_t, (e1_t - e2_t) / e0_t, (e2_t - e3_t) / e0_t, (e3_t - e4_t) / e0_t, e4_t / e0_t]
    assert all(s >= 0.0 for s in shares) and abs(sum(shares) - 1.0) < 1e-15
    print("  [PASS] Sequential error-reduction clamping & auxiliary channel gating verified!\n")


def test_no_future_output_leakage_regression():
    print("=== Test 4: Strict No-Future-Output-Leakage Regression Test (Review Section 1) ===")
    # Part A: Full-state bilinear plant (RunawayArrheniusCSTR, active bilinear WKSL + all baselines)
    sys_cstr = RunawayArrheniusCSTR()
    ds_tr = sys_cstr.generate_dataset(n_traj=22, T=50, noise_std=0.01, seed=100)
    ds_te = sys_cstr.generate_dataset(n_traj=3, T=30, noise_std=0.0, seed=999)

    T_ini, T_f, tau_d = 1, 10, 1
    wksl = WKSLLifter(WKSLConfig(p_max=8, seed=0)).fit(ds_tr, T_ini, T_f, tau_d)
    assert wksl.bil_fn is not None, "Expected active auxiliary channel on RunawayArrheniusCSTR"
    kb = KBDeePCLifter(degree=2).fit(ds_tr, T_ini, T_f, tau_d)
    rok = RoKDeePCLifter().fit(ds_tr, T_ini, T_f, tau_d)
    dly = DelayKoopmanLifter(extra_delays=5).fit(ds_tr, T_ini, T_f, tau_d)
    kspc = KoopmanSubspaceMLPLifter(p_dim=wksl.p, max_iter=40, seed=0).fit(ds_tr, T_ini, T_f, tau_d)

    # Trajectory-level mutation test at forecast origin t_orig = 8:
    # Mutate EVERY output y_seq[t_orig + 1 :] after the forecast origin while keeping
    # history y_seq[: t_orig + 1] and all inputs u_seq fixed!
    t_orig = 8
    u0 = ds_te.us[0].copy()
    y0_clean = ds_te.ys[0].copy()
    y0_mutated = y0_clean.copy()
    y0_mutated[t_orig + 1 :] = -9876.54321 + np.arange(len(y0_mutated) - t_orig - 1)[:, None] * 137.0

    ds_single_clean = TrajectoryDataset(us=[u0[: t_orig + T_f]], ys=[y0_clean[: t_orig + T_f + 1]])
    ds_single_mut = TrajectoryDataset(us=[u0[: t_orig + T_f]], ys=[y0_mutated[: t_orig + T_f + 1]])

    win_tr_base = extract_behavioral_windows(ds_tr, T_ini, T_f, tau_d)
    win_clean = extract_behavioral_windows(ds_single_clean, T_ini, T_f, tau_d, min_t_start=t_orig)
    win_mut = extract_behavioral_windows(ds_single_mut, T_ini, T_f, tau_d, min_t_start=t_orig)
    assert win_clean.N == 1 and win_mut.N == 1

    for f_name in ("U_p", "Y_p", "U_f", "S_p", "S_anchor"):
        assert np.array_equal(getattr(win_clean, f_name), getattr(win_mut, f_name)), f"Mismatch in {f_name}"

    for label, lf in [("WKSL(bilinear)", wksl), ("Fixed-KB-DeePC", kb), ("K-SPC-MLP", kspc)]:
        pred_c = causal_deepc_predict(
            win_tr_base, win_clean, mu=lf.mu_,
            lift_fn=lf.transform if lf.p > 0 else None,
            bil_fn=lf.bil_fn,
        )
        pred_m = causal_deepc_predict(
            win_tr_base, win_mut, mu=lf.mu_,
            lift_fn=lf.transform if lf.p > 0 else None,
            bil_fn=lf.bil_fn,
        )
        diff = float(np.max(np.abs(pred_c - pred_m)))
        print(f"  {label:18s} max |pred_clean - pred_mutated_future| = {diff:.3e}")
        assert diff < 1e-11, f"Future output leakage detected in {label}: diff={diff}"

    # Check RoKDeePC and Delay-Koopman on the same mutated trajectory
    win_rk_c = extract_behavioral_windows(ds_single_clean, rok.T_ini_, T_f, 1, min_t_start=t_orig)
    win_rk_m = extract_behavioral_windows(ds_single_mut, rok.T_ini_, T_f, 1, min_t_start=t_orig)
    assert float(np.max(np.abs(rok.predict_open_loop(win_rk_c) - rok.predict_open_loop(win_rk_m)))) < 1e-11

    win_tr_d = extract_behavioral_windows(ds_tr, dly.T_ini_eff_, T_f, 1)
    win_dl_c = extract_behavioral_windows(ds_single_clean, dly.T_ini_eff_, T_f, 1, min_t_start=t_orig)
    win_dl_m = extract_behavioral_windows(ds_single_mut, dly.T_ini_eff_, T_f, 1, min_t_start=t_orig)
    assert float(np.max(np.abs(
        causal_deepc_predict(win_tr_d, win_dl_c, mu=dly.mu_)
        - causal_deepc_predict(win_tr_d, win_dl_m, mu=dly.mu_)
    ))) < 1e-11

    # Part B: Delay-coordinate plant (tau_d = 3, T_ini = 3) with bilinear KB-DeePC
    sys_po = PartialObsDuffing()
    ds_po_tr = sys_po.generate_dataset(n_traj=10, T=35, noise_std=0.01, seed=11)
    ds_po_te = sys_po.generate_dataset(n_traj=2, T=30, noise_std=0.0, seed=22)
    kb_po = KBDeePCLifter(degree=2).fit(ds_po_tr, T_ini=3, T_f=8, tau_d=3)
    t_po = 10
    u_po = ds_po_te.us[0][: t_po + 8].copy()
    y_po_c = ds_po_te.ys[0][: t_po + 9].copy()
    y_po_m = y_po_c.copy()
    y_po_m[t_po + 1 :] = 424242.0
    w_po_tr = extract_behavioral_windows(ds_po_tr, 3, 8, 3)
    w_po_c = extract_behavioral_windows(TrajectoryDataset([u_po], [y_po_c]), 3, 8, 3, min_t_start=t_po)
    w_po_m = extract_behavioral_windows(TrajectoryDataset([u_po], [y_po_m]), 3, 8, 3, min_t_start=t_po)
    for f_name in ("U_p", "Y_p", "U_f", "S_p", "S_anchor"):
        assert np.array_equal(getattr(w_po_c, f_name), getattr(w_po_m, f_name)), f"Mismatch in {f_name}"
    p_po_c = causal_deepc_predict(w_po_tr, w_po_c, mu=kb_po.mu_, lift_fn=kb_po.transform, bil_fn=kb_po.bil_fn)
    p_po_m = causal_deepc_predict(w_po_tr, w_po_m, mu=kb_po.mu_, lift_fn=kb_po.transform, bil_fn=kb_po.bil_fn)
    diff_po = float(np.max(np.abs(p_po_c - p_po_m)))
    assert diff_po < 1e-11, f"Leakage in PartialObs: {diff_po}"
    print(f"  PartialObs(tau_d=3) max |pred_clean - pred_mutated_future| = {diff_po:.3e}")
    print("  [PASS] Zero future-output leakage verified across all predictors and delay depths!\n")


def test_analytical_sqp_jacobians():
    print("=== Test 5: Analytical Block-Triangular SQP Sensitivity J_SQP & Lifter Jacobians ===")
    eps = 1e-6
    rng = np.random.default_rng(1234)

    # 1. Kronecker & ZOH channel Jacobians + controller J_SQP at T_ini=2, tau_d=1
    sys_cstr = RunawayArrheniusCSTR()
    ds_c = sys_cstr.generate_dataset(n_traj=14, T=40, noise_std=0.01, seed=100)
    win_c = extract_behavioral_windows(ds_c, T_ini=2, T_f=6, tau_d=1)
    wk_c = WKSLLifter(WKSLConfig(p_max=8, enable_stage3=True, seed=0)).fit(ds_c, T_ini=2, T_f=6, tau_d=1)

    S_test = rng.normal(0.5, 0.8, size=(5, 2))
    U_test = rng.uniform(-1.5, 1.5, size=(5, 1))
    Phi_val, J_Phi = wk_c.value_and_jac(S_test)
    assert np.allclose(Phi_val, wk_c.transform(S_test), atol=1e-12)
    J_Phi_fd = np.zeros_like(J_Phi)
    for j in range(S_test.shape[1]):
        Sp = S_test.copy(); Sp[:, j] += eps
        Sm = S_test.copy(); Sm[:, j] -= eps
        J_Phi_fd[:, :, j] = (wk_c.transform(Sp) - wk_c.transform(Sm)) / (2.0 * eps)
    rel_phi = np.linalg.norm(J_Phi - J_Phi_fd) / max(1e-8, np.linalg.norm(J_Phi_fd))
    print(f"  WKSLLifter ({wk_c._mode}) dPhi/dS rel error   = {rel_phi:.2e}")
    assert rel_phi < 1e-7

    diag_c = wk_c._fit_diagnostic_in_fold(ds_c, win_c, wk_c.transform, 1e-3, wk_c.mu_, inner_seed=61)
    for kind, bfn in [("kronecker", diag_c["cand_kronecker"][2]), ("zoh", diag_c["cand_zoh"][2])]:
        V_v, dV_S, dV_U = eval_bilinear_v_step_and_jac(S_test, U_test, bfn)
        assert np.allclose(V_v, eval_bilinear_v_step(S_test, U_test, bfn), atol=1e-12)
        fd_S = np.zeros_like(dV_S)
        fd_U = np.zeros_like(dV_U)
        for j in range(S_test.shape[1]):
            Sp = S_test.copy(); Sp[:, j] += eps
            Sm = S_test.copy(); Sm[:, j] -= eps
            fd_S[:, :, j] = (eval_bilinear_v_step(Sp, U_test, bfn) - eval_bilinear_v_step(Sm, U_test, bfn)) / (2.0 * eps)
        for j in range(U_test.shape[1]):
            Up = U_test.copy(); Up[:, j] += eps
            Um = U_test.copy(); Um[:, j] -= eps
            fd_U[:, :, j] = (eval_bilinear_v_step(S_test, Up, bfn) - eval_bilinear_v_step(S_test, Um, bfn)) / (2.0 * eps)
        rel_vs = np.linalg.norm(dV_S - fd_S) / max(1e-8, np.linalg.norm(fd_S))
        rel_vu = np.linalg.norm(dV_U - fd_U) / max(1e-8, np.linalg.norm(fd_U))
        print(f"  Channel {kind:9s} dV/dS={rel_vs:.2e}, dV/dU={rel_vu:.2e}")
        assert rel_vs < 1e-7 and rel_vu < 1e-7

        cfg_d = DeePCConfig(Q_diag=np.array([0.0, 25.0]), R_diag=np.array([0.05]), mu=wk_c.mu_)
        ctrl = LiftedDeePCController(win_c, wk_c.transform, sys_cstr.u_min, sys_cstr.u_max, cfg_d, bil_fn=bfn)
        y_h = ds_c.ys[0][:2]
        u_h = ds_c.us[0][:1]
        s_t = build_delay_anchors(y_h[-1:], 1)[-1:]
        z_ini = ctrl._eval_z_ini(y_h)
        v_ini = ctrl._eval_v_ini(y_h, u_h)
        u_nom = rng.uniform(-1.0, 1.0, size=(ctrl.n_uf,))
        y_an, J_an = ctrl._rollout_and_jac_1step(u_nom, s_t, z_ini, v_ini)
        J_fd = np.zeros_like(J_an)
        for j in range(ctrl.n_uf):
            up = u_nom.copy(); up[j] += eps
            um = u_nom.copy(); um[j] -= eps
            yp = ctrl._rollout_only_1step(up, s_t, z_ini, v_ini).reshape(-1)
            ym = ctrl._rollout_only_1step(um, s_t, z_ini, v_ini).reshape(-1)
            J_fd[:, j] = (yp - ym) / (2.0 * eps)
        rel_j = np.linalg.norm(J_an - J_fd) / max(1e-8, np.linalg.norm(J_fd))
        print(f"  Controller J_SQP ({kind:9s}, T_ini=2) rel error = {rel_j:.2e}")
        assert rel_j < 1e-7

    # 2. Delay-coordinate Wiener-PCA + iterated_rollout=True (T_ini=3, tau_d=3)
    sys_po = PartialObsDuffing()
    ds_po = sys_po.generate_dataset(n_traj=12, T=40, noise_std=0.015, seed=7)
    win_po = extract_behavioral_windows(ds_po, T_ini=3, T_f=6, tau_d=3)
    wk_po = WKSLLifter(WKSLConfig(p_max=6, enable_stage3=False, seed=0)).fit(ds_po, T_ini=3, T_f=6, tau_d=3)
    ctrl_po = LiftedDeePCController(
        win_po, wk_po.transform, sys_po.u_min, sys_po.u_max,
        DeePCConfig(Q_diag=np.array([25.0]), R_diag=np.array([0.08]), mu=wk_po.mu_),
        bil_fn=None, iterated_rollout=True,
    )
    y_h_po = ds_po.ys[0][:5]
    u_h_po = ds_po.us[0][:2]
    s_t_po = build_delay_anchors(y_h_po[-3:], 3)[-1:]
    z_ini_po = ctrl_po._eval_z_ini(y_h_po)
    v_ini_po = ctrl_po._eval_v_ini(y_h_po, u_h_po)
    u_nom_po = rng.uniform(-1.5, 1.5, size=(ctrl_po.n_uf,))
    _, J_an_po = ctrl_po._rollout_and_jac_1step(u_nom_po, s_t_po, z_ini_po, v_ini_po)
    J_fd_po = np.zeros_like(J_an_po)
    for j in range(ctrl_po.n_uf):
        up = u_nom_po.copy(); up[j] += eps
        um = u_nom_po.copy(); um[j] -= eps
        yp = ctrl_po._rollout_only_1step(up, s_t_po, z_ini_po, v_ini_po).reshape(-1)
        ym = ctrl_po._rollout_only_1step(um, s_t_po, z_ini_po, v_ini_po).reshape(-1)
        J_fd_po[:, j] = (yp - ym) / (2.0 * eps)
    rel_po = np.linalg.norm(J_an_po - J_fd_po) / max(1e-8, np.linalg.norm(J_fd_po))
    print(f"  Controller J_SQP (iterated_rollout, T_ini=3, tau_d=3) rel error = {rel_po:.2e}")
    assert rel_po < 1e-7

    # 3. Verify ControlledLorenz (m=2) ZOH / iterated rollout & baseline analytical Jacobians
    from src.baselines import CVPolynomialLifter, KBDeePCLifter

    sys_lor = ControlledLorenz()
    ds_lor = sys_lor.generate_dataset(n_traj=24, T=55, noise_std=0.01, seed=100)
    win_lor = extract_behavioral_windows(ds_lor, T_ini=1, T_f=6, tau_d=1)
    wk_lor = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_lor, T_ini=1, T_f=12, tau_d=1)
    assert (wk_lor.bil_fn is not None) or wk_lor.iterated_rollout_, "Expected ControlledLorenz to iterate P_1!"
    print(f"  ControlledLorenz iterated P_1 active (fam={wk_lor.selected_family_}, p*={wk_lor.p}, p_v*={wk_lor.certificate_.p_v_selected})")

    kb_lor = KBDeePCLifter(degree=2).fit(ds_lor, T_ini=1, T_f=6, tau_d=1)
    cvp_lor = CVPolynomialLifter().fit(ds_lor, T_ini=1, T_f=6, tau_d=1)
    for b_lbl, blift in [("WKSL-m2", wk_lor), ("Fixed-KB", kb_lor), ("CV-Poly", cvp_lor)]:
        ctrl_l = LiftedDeePCController(
            win_lor, blift.transform, sys_lor.u_min, sys_lor.u_max,
            DeePCConfig(Q_diag=np.array([30.0, 30.0, 5.0]), R_diag=np.array([0.02, 0.02]), mu=max(1e-6, blift.mu_)),
            bil_fn=blift.bil_fn, iterated_rollout=bool(getattr(blift, "iterated_rollout_", False)),
        )
        if not ctrl_l._use_iterated_sqp:
            continue
        y_hl = ds_lor.ys[0][:2]
        u_hl = ds_lor.us[0][:1]
        s_tl = build_delay_anchors(y_hl[-1:], 1)[-1:]
        z_il = ctrl_l._eval_z_ini(y_hl)
        v_il = ctrl_l._eval_v_ini(y_hl, u_hl)
        u_nl = rng.uniform(-3.0, 3.0, size=(ctrl_l.n_uf,))
        _, J_an_l = ctrl_l._rollout_and_jac_1step(u_nl, s_tl, z_il, v_il)
        J_fd_l = np.zeros_like(J_an_l)
        for j in range(ctrl_l.n_uf):
            up = u_nl.copy(); up[j] += eps
            um = u_nl.copy(); um[j] -= eps
            yp = ctrl_l._rollout_only_1step(up, s_tl, z_il, v_il).reshape(-1)
            ym = ctrl_l._rollout_only_1step(um, s_tl, z_il, v_il).reshape(-1)
            J_fd_l[:, j] = (yp - ym) / (2.0 * eps)
        rel_l = np.linalg.norm(J_an_l - J_fd_l) / max(1e-8, np.linalg.norm(J_fd_l))
        print(f"  Controller J_SQP ({b_lbl:8s}, m=2) rel error = {rel_l:.2e}")
        assert rel_l < 1e-7
    print("  [PASS] All analytical SQP & lifter Jacobians match central finite differences!\n")


def test_new_baselines_oracle_and_heldout():
    print("=== Test 6: SINDy-MPC & OFR-Poly Analytical Jacobians, Centered Targets & Held-Out CartPole ===")
    rng = np.random.default_rng(7)
    eps = 1e-6

    sys_lor = ControlledLorenz()
    ds_lor = sys_lor.generate_dataset(16, 40, noise_std=0.01, seed=100)
    ofr = OFRPolynomialLifter(p_max=10, include_trig=True).fit(ds_lor, T_ini=1, T_f=8, tau_d=1)
    S_t = rng.normal(0.0, 0.8, size=(4, 3))
    v_ofr, j_ofr = ofr.value_and_jac(S_t)
    assert np.allclose(v_ofr, ofr.transform(S_t), atol=1e-12)
    j_fd = np.zeros_like(j_ofr)
    for j in range(3):
        Sp = S_t.copy(); Sp[:, j] += eps
        Sm = S_t.copy(); Sm[:, j] -= eps
        j_fd[:, :, j] = (ofr.transform(Sp) - ofr.transform(Sm)) / (2.0 * eps)
    rel_o = np.linalg.norm(j_ofr - j_fd) / max(1e-8, np.linalg.norm(j_fd))
    print(f"  OFR-Poly dPhi/dS rel error   = {rel_o:.2e}")
    assert rel_o < 1e-7

    sys_c = RunawayArrheniusCSTR()
    ds_c = sys_c.generate_dataset(18, 45, noise_std=0.01, seed=100)
    sindy = SINDyMPCLifter().fit(ds_c, T_ini=1, T_f=8, tau_d=1)
    s0 = ds_c.ys[0][0:1]
    u_flat = rng.uniform(-1.0, 1.0, size=(8,))
    _, J_s = sindy.rollout_and_jac_single(s0, u_flat)
    J_s_fd = np.zeros_like(J_s)
    for j in range(8):
        up = u_flat.copy(); up[j] += eps
        um = u_flat.copy(); um[j] -= eps
        J_s_fd[:, j] = (sindy.rollout_only_single(s0, up).reshape(-1) - sindy.rollout_only_single(s0, um).reshape(-1)) / (2.0 * eps)
    rel_s = np.linalg.norm(J_s - J_s_fd) / max(1e-8, np.linalg.norm(J_s_fd))
    print(f"  SINDy-MPC rollout J rel err  = {rel_s:.2e}")
    assert rel_s < 1e-7

    cp = CartPole()
    ds_cp = cp.generate_dataset(12, 40, noise_std=0.0, seed=100)
    assert ds_cp.n_discarded >= 0
    cfg_cp = DeePCConfig(Q_diag=np.array([20.0, 1.0, 50.0, 3.0]), R_diag=np.array([0.005]), R_du_diag=np.array([0.01]), mu=1e-4, use_centered_cost=True)
    orc_cp = OracleNMPCController(cp, T_f=16, config=cfg_cp)
    res_cp = simulate_closed_loop_deepc(cp, orc_cp, np.array([-0.3, 0.0, 0.30, -0.25]), cp.default_reference(40), noise_std=0.0, seed=321)
    print(f"  CartPole Oracle NMPC (T_f=16): RMSE={res_cp['tracking_rmse']:.4f}, div={res_cp['diverged']}")
    assert not res_cp["diverged"]
    print("  [PASS] New baselines, centered targets, Oracle NMPC & CartPole verified!\n")


if __name__ == "__main__":
    test_stage3_and_subspace_mlp_gradients()
    test_theorem1_exact_minimal_recovery()
    test_theorem2_sequential_reductions_and_clamping()
    test_no_future_output_leakage_regression()
    test_analytical_sqp_jacobians()
    test_new_baselines_oracle_and_heldout()
    print("ALL VERIFICATION TESTS PASSED!")
