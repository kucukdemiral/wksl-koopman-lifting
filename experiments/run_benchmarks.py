"""Benchmark suite comparing WKSL against 16 Koopman, DeePC, SINDy, OFR, and Oracle NMPC
baselines across 7 primary benchmarks plus zero-shot held-out CartPole under strict
fold-independent validation, common test forecast origins, recursive multi-step rollouts,
and model-based centered steady-state input targets.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines import (
    CVPolynomialLifter,
    DeepKoopmanMLPLifter,
    DelayKoopmanLifter,
    KBDeePCLifter,
    KernelEDMDNystromLifter,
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
    causal_deepc_predict,
    extract_behavioral_windows,
)
from src.systems import (
    BilinearDCMotor,
    CartPole,
    ControlledLorenz,
    ExactFiniteKoopman,
    InvertedPendulum,
    PartialObsDuffing,
    RunawayArrheniusCSTR,
    TwoLinkManipulator,
)
from src.wksl import WKSLConfig, WKSLLifter


def common_test_t_start(T_ini: int, tau_d: int, extra_delays: int = 5) -> int:
    """Earliest forecast origin t valid for ALL competing history lengths."""
    t_base = T_ini + tau_d - 2
    t_rok = max(T_ini, tau_d) - 1
    t_delay = max(T_ini + tau_d - 1 + extra_delays, 6) - 1
    return max(t_base, t_rok, t_delay)


def evaluate_open_loop_nmse(
    win_tr,
    win_te_common,
    lifter,
    ds_train,
    ds_test,
    t_start_common: int,
) -> Tuple[float, float]:
    """Return (multi-step T_f NMSE, 1-step NMSE) on identical unseen test forecast origins
    using strict recursive multi-step rollout (never reading recorded future outputs).
    """
    Y_true = win_te_common.Y_f
    n_y = win_te_common.n_y

    if getattr(lifter, "is_sindy_mpc", False):
        Y_pred = lifter.predict_open_loop(win_te_common)
    elif getattr(lifter, "is_rokdeepc", False):
        win_te_rok = extract_behavioral_windows(
            ds_test, lifter.T_ini_, lifter.T_f_, 1, min_t_start=t_start_common
        )
        assert np.array_equal(win_te_rok.Y_f, Y_true)
        Y_pred = lifter.predict_open_loop(win_te_rok)
    elif getattr(lifter, "is_delay_koopman", False):
        win_tr_d = extract_behavioral_windows(ds_train, lifter.T_ini_eff_, win_tr.T_f, 1)
        win_te_d = extract_behavioral_windows(
            ds_test, lifter.T_ini_eff_, win_te_common.T_f, 1, min_t_start=t_start_common
        )
        assert np.array_equal(win_te_d.Y_f, Y_true)
        Y_pred = causal_deepc_predict(win_tr_d, win_te_d, mu=lifter.mu_)
    else:
        Y_pred = causal_deepc_predict(
            win_tr,
            win_te_common,
            mu=lifter.mu_,
            lift_fn=lifter.transform if lifter.p > 0 else None,
            bil_fn=getattr(lifter, "bil_fn", None),
            iterated_rollout=bool(getattr(lifter, "iterated_rollout_", False)),
        )

    denom_all = float(np.sum((Y_true - np.mean(Y_true, axis=1, keepdims=True)) ** 2)) + 1e-12
    nmse_all = float(np.sum((Y_true - Y_pred) ** 2)) / denom_all

    Y1_te = Y_true[:n_y]
    Y1_pr = Y_pred[:n_y]
    denom_1 = float(np.sum((Y1_te - np.mean(Y1_te, axis=1, keepdims=True)) ** 2)) + 1e-12
    nmse_1 = float(np.sum((Y1_te - Y1_pr) ** 2)) / denom_1
    return nmse_all, nmse_1


def build_benchmark_specs(include_heldout: bool = True) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        {
            "key": "ExactFiniteKoopman",
            "system": ExactFiniteKoopman(),
            "n_train": 16,
            "T_train": 45,
            "n_test": 10,
            "T_test": 45,
            "T_ini": 1,
            "T_f": 10,
            "tau_d": 1,
            "noise_std": 0.0,
            "cl_steps": 80,
            "x0": np.array([1.2, -0.8]),
            "Q_diag": np.array([0.0, 20.0]),
            "R_diag": np.array([0.05]),
            "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "is_heldout": False,
        },
        {
            "key": "InvertedPendulum",
            "system": InvertedPendulum(),
            "n_train": 20,
            "T_train": 50,
            "n_test": 10,
            "T_test": 50,
            "T_ini": 1,
            "T_f": 12,
            "tau_d": 1,
            "noise_std": 0.0,
            "cl_steps": 90,
            "x0": np.array([-1.4, 0.5]),
            "Q_diag": np.array([30.0, 2.0]),
            "R_diag": np.array([0.02]),
            "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "is_heldout": False,
        },
        {
            "key": "ControlledLorenz",
            "system": ControlledLorenz(),
            "n_train": 24,
            "T_train": 55,
            "n_test": 10,
            "T_test": 55,
            "T_ini": 1,
            "T_f": 12,
            "tau_d": 1,
            "noise_std": 0.01,
            "cl_steps": 90,
            "x0": np.array([1.1, 1.3, 0.6]),
            "Q_diag": np.array([30.0, 30.0, 5.0]),
            "R_diag": np.array([0.02, 0.02]),
            "R_du_diag": np.array([0.04, 0.04]),
            "lambda_sigma": 2e4,
            "is_heldout": False,
        },
        {
            "key": "BilinearDCMotor",
            "system": BilinearDCMotor(),
            "n_train": 18,
            "T_train": 50,
            "n_test": 10,
            "T_test": 50,
            "T_ini": 1,
            "T_f": 10,
            "tau_d": 1,
            "noise_std": 0.0,
            "cl_steps": 80,
            "x0": np.array([0.9, -0.7]),
            "Q_diag": np.array([0.0, 25.0]),
            "R_diag": np.array([0.05]),
            "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "is_heldout": False,
        },
        {
            "key": "ExothermicCSTR",
            "system": RunawayArrheniusCSTR(),
            "n_train": 22,
            "T_train": 50,
            "n_test": 10,
            "T_test": 50,
            "T_ini": 1,
            "T_f": 10,
            "tau_d": 1,
            "noise_std": 0.01,
            "cl_steps": 100,
            "x0": np.array([0.12, 0.80]),
            "Q_diag": np.array([0.0, 25.0]),
            "R_diag": np.array([0.05]),
            "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "is_heldout": False,
        },
        {
            "key": "PartialObsDuffing",
            "system": PartialObsDuffing(),
            "n_train": 20,
            "T_train": 55,
            "n_test": 10,
            "T_test": 55,
            "T_ini": 3,
            "T_f": 10,
            "tau_d": 3,
            "noise_std": 0.015,
            "cl_steps": 90,
            "x0": np.array([-1.0, 0.3]),
            "Q_diag": np.array([25.0]),
            "R_diag": np.array([0.08]),
            "R_du_diag": np.array([0.10]),
            "lambda_sigma": 1e4,
            "is_heldout": False,
        },
        {
            "key": "TwoLinkPendulum",
            "system": TwoLinkManipulator(),
            "n_train": 24,
            "T_train": 50,
            "n_test": 10,
            "T_test": 50,
            "T_ini": 1,
            "T_f": 12,
            "tau_d": 1,
            "noise_std": 0.02,
            "cl_steps": 90,
            "x0": np.array([-1.3, 1.1, 0.4, -0.4]),
            "Q_diag": np.array([30.0, 30.0, 2.0, 2.0]),
            "R_diag": np.array([0.02, 0.02]),
            "R_du_diag": np.array([0.05, 0.05]),
            "lambda_sigma": 2e4,
            "is_heldout": False,
        },
    ]
    if include_heldout:
        specs.append(
            {
                "key": "CartPole",
                "system": CartPole(),
                "n_train": 24,
                "T_train": 45,
                "n_test": 10,
                "T_test": 45,
                "T_ini": 1,
                "T_f": 16,
                "tau_d": 1,
                "noise_std": 0.01,
                "cl_steps": 100,
                "x0": np.array([-0.3, 0.0, 0.30, -0.25]),
                "Q_diag": np.array([20.0, 1.0, 50.0, 3.0]),
                "R_diag": np.array([0.005]),
                "R_du_diag": np.array([0.01]),
                "lambda_sigma": 2e4,
                "is_heldout": True,
            }
        )
    return specs


def build_controller_for_lifter(lifter, ds_train, win_tr, sys_obj, cfg_cl):
    if getattr(lifter, "is_sindy_mpc", False):
        return lifter.make_controller(u_min=sys_obj.u_min, u_max=sys_obj.u_max, config=cfg_cl)
    if getattr(lifter, "is_rokdeepc", False):
        return lifter.make_controller(u_min=sys_obj.u_min, u_max=sys_obj.u_max, config=cfg_cl)
    if getattr(lifter, "is_delay_koopman", False):
        win_tr_d = extract_behavioral_windows(ds_train, lifter.T_ini_eff_, win_tr.T_f, 1)
        return LiftedDeePCController(
            windows=win_tr_d,
            lift_fn=None,
            u_min=sys_obj.u_min,
            u_max=sys_obj.u_max,
            config=cfg_cl,
        )
    return LiftedDeePCController(
        windows=win_tr,
        lift_fn=lifter.transform if lifter.p > 0 else None,
        u_min=sys_obj.u_min,
        u_max=sys_obj.u_max,
        config=cfg_cl,
        bil_fn=getattr(lifter, "bil_fn", None),
        iterated_rollout=bool(getattr(lifter, "iterated_rollout_", False)),
    )


def compute_snr_db(ds_train, noise_std: float) -> Optional[float]:
    if noise_std <= 0.0 or ds_train.xs is None:
        return None
    clean_ys = np.vstack([y_clean for y_clean in ds_train.ys])  # noisy approx
    # Recompute exact clean signal variance via observations when available
    var_tot = float(np.var(clean_ys))
    sig_var = max(1e-12, var_tot - noise_std ** 2)
    return float(10.0 * np.log10(sig_var / (noise_std ** 2)))


def run_all_benchmarks() -> None:
    os.makedirs("results", exist_ok=True)
    specs = build_benchmark_specs(include_heldout=True)
    all_results: Dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "benchmarks": {},
        "sqp_vs_nmpc_gap": {},
        "summary_aggregates": {},
        "noise_sweep": {},
    }
    traj_store: Dict[str, np.ndarray] = {}

    print("=" * 124)
    print("  WKSL — FULL NONLINEAR DEEPC BENCHMARK SUITE (CENTERED COST, ORACLE NMPC, SINDy-MPC, OFR-Poly, HELD-OUT CartPole)")
    print("=" * 124)

    method_order = [
        "Linear DeePC",
        "Delay-Koopman",
        "RoKDeePC (2023)",
        "KB-DeePC (2025)",
        "Poly-deg2",
        "Poly-deg3",
        "CV-Poly (ad.)",
        "OFR-Poly (ad.)",
        "SINDy-MPC (ad.)",
        "RBF-TPS(10)",
        "RBF-TPS(50)",
        "RBF-Gauss(10)",
        "Kernel-EDMD(8)",
        "DeepKoopman-MLP(8)",
        "K-SPC-MLP(p*)",
        "WKSL (Stage 1-2)",
        "WKSL (Full)",
    ]

    for spec in specs:
        key = spec["key"]
        sys_obj = spec["system"]
        T_ini, T_f, tau_d = spec["T_ini"], spec["T_f"], spec["tau_d"]
        noise_std = spec["noise_std"]
        t_common = common_test_t_start(T_ini, tau_d, extra_delays=5)

        ds_train = sys_obj.generate_dataset(
            n_traj=spec["n_train"], T=spec["T_train"], noise_std=noise_std, seed=100
        )
        ds_test = sys_obj.generate_dataset(
            n_traj=spec["n_test"], T=spec["T_test"], noise_std=0.0, seed=999
        )
        ds_test_fresh = sys_obj.generate_dataset(
            n_traj=spec["n_test"], T=spec["T_test"], noise_std=0.0, seed=20261203
        )
        win_tr = extract_behavioral_windows(ds_train, T_ini, T_f, tau_d)
        win_te = extract_behavioral_windows(ds_test, T_ini, T_f, tau_d, min_t_start=t_common)
        win_te_fresh = extract_behavioral_windows(ds_test_fresh, T_ini, T_f, tau_d, min_t_start=t_common)
        ref_traj = sys_obj.default_reference(spec["cl_steps"])
        traj_store[f"{key}__ref"] = ref_traj

        # True steady-state input trajectory for fair centered cost evaluation & Oracle NMPC
        u_ref_cache: Dict[Tuple[float, ...], np.ndarray] = {}
        u_ref_true = np.zeros((spec["cl_steps"], sys_obj.m), dtype=np.float64)
        for t_s in range(spec["cl_steps"]):
            rk = tuple(np.round(ref_traj[t_s], 5))
            if rk not in u_ref_cache:
                u_ref_cache[rk] = compute_true_steady_state_input(
                    sys_obj, ref_traj[t_s], spec["Q_diag"], spec["R_diag"]
                )
            u_ref_true[t_s] = u_ref_cache[rk]

        # Base Hankel/regressor matrix diagnostics (Minor #13)
        W1_base = np.vstack([np.ones((1, win_tr.N)), win_tr.U_p, win_tr.Y_p, win_tr.U_f[: sys_obj.m]])
        svals_base = np.linalg.svd(W1_base, compute_uv=False)
        rank_base = int(np.sum(svals_base > 1e-10 * svals_base[0]))
        cond_base = float(svals_base[0] / max(svals_base[-1], 1e-15))
        snr_db = compute_snr_db(ds_train, noise_std)

        # True-plant Oracle NMPC lower bound
        cfg_oracle = DeePCConfig(
            Q_diag=spec["Q_diag"],
            R_diag=spec["R_diag"],
            R_du_diag=spec["R_du_diag"],
            lambda_sigma=spec["lambda_sigma"],
            mu=1e-4,
            use_centered_cost=True,
        )
        oracle_ctrl = OracleNMPCController(sys_obj, T_f=T_f, config=cfg_oracle, T_ini=T_ini, tau_d=tau_d)
        oracle_res = simulate_closed_loop_deepc(
            system=sys_obj,
            controller=oracle_ctrl,
            x0=spec["x0"],
            ref_traj=ref_traj,
            noise_std=noise_std,
            seed=321,
            u_ref_true=u_ref_true,
        )
        traj_store[f"{key}__Oracle_NMPC__ys"] = oracle_res["ys"]
        traj_store[f"{key}__Oracle_NMPC__us"] = oracle_res["us"]

        print(
            f"\n>>> Benchmark: {key} (n_y={sys_obj.n_y}, T_ini={T_ini}, T_f={T_f}, "
            f"tau_d={tau_d}, noise={noise_std}, SNR={f'{snr_db:.1f}dB' if snr_db else 'inf'}, "
            f"discarded={ds_train.n_discarded}, rank(W1)={rank_base}/{W1_base.shape[0]}, cond={cond_base:.1f})"
        )
        print(
            f"    [Oracle NMPC Lower Bound] CL RMSE={oracle_res['tracking_rmse']:.4f}, "
            f"SS RMSE={oracle_res['steady_state_rmse']:.4f}, Cost={oracle_res['closed_loop_cost']:.4f}"
        )

        bench_entry: Dict[str, Any] = {
            "meta": {
                "T_ini": T_ini,
                "T_f": T_f,
                "tau_d": tau_d,
                "noise_std": noise_std,
                "snr_db": snr_db,
                "is_heldout": bool(spec["is_heldout"]),
                "N_train_cols": int(win_tr.N),
                "N_test_cols": int(win_te.N),
                "t_start_common": int(t_common),
                "n_discarded_train": int(ds_train.n_discarded),
                "n_discarded_test": int(ds_test.n_discarded),
                "base_W1_rows": int(W1_base.shape[0]),
                "base_W1_rank": rank_base,
                "base_W1_cond": cond_base,
                "oracle_cl_rmse": float(oracle_res["tracking_rmse"]),
                "oracle_ss_rmse": float(oracle_res["steady_state_rmse"]),
                "oracle_cost": float(oracle_res["closed_loop_cost"]),
                "oracle_diverged": bool(oracle_res["diverged"]),
            },
            "methods": {},
        }

        # Fit WKSL first so K-SPC-MLP(p*) receives matched state dimension p*
        t0_s12 = time.perf_counter()
        wksl_s12 = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=False, seed=0)).fit(
            ds_train, T_ini=T_ini, T_f=T_f, tau_d=tau_d
        )
        fit_s12 = time.perf_counter() - t0_s12

        t0_full = time.perf_counter()
        wksl_full = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(
            ds_train, T_ini=T_ini, T_f=T_f, tau_d=tau_d
        )
        fit_full = time.perf_counter() - t0_full
        p_match = max(1, int(wksl_full.p))

        factories = {
            "Linear DeePC": lambda: LinearLifter(),
            "Delay-Koopman": lambda: DelayKoopmanLifter(extra_delays=5),
            "RoKDeePC (2023)": lambda: RoKDeePCLifter(),
            "KB-DeePC (2025)": lambda: KBDeePCLifter(degree=2),
            "Poly-deg2": lambda: PolynomialLifter(degree=2),
            "Poly-deg3": lambda: PolynomialLifter(degree=3),
            "CV-Poly (ad.)": lambda: CVPolynomialLifter(),
            "OFR-Poly (ad.)": lambda: OFRPolynomialLifter(p_max=10, include_trig=True),
            "SINDy-MPC (ad.)": lambda: SINDyMPCLifter(),
            "RBF-TPS(10)": lambda: RBFLifter(n_centers=10, kernel="thinplate", seed=0),
            "RBF-TPS(50)": lambda: RBFLifter(n_centers=50, kernel="thinplate", seed=0),
            "RBF-Gauss(10)": lambda: RBFLifter(n_centers=10, kernel="gaussian", seed=0),
            "Kernel-EDMD(8)": lambda: KernelEDMDNystromLifter(n_features=8, seed=0),
            "DeepKoopman-MLP(8)": lambda: DeepKoopmanMLPLifter(p_dim=8, hidden=32, horizon=5, max_iter=200, seed=0),
            "K-SPC-MLP(p*)": lambda pm=p_match: KoopmanSubspaceMLPLifter(p_dim=pm, hidden=32, max_iter=120, seed=0),
        }

        header = (
            f"  {'Method':19s} | {'p':>4s} | {'OL T_f NMSE':>11s} | {'CL RMSE':>7s} | {'SS RMSE':>7s} | "
            f"{'J/J_or':>6s} | {'Med(ms)':>7s} | {'Fit(s)':>6s} | Notes"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))

        fitted_lifters: Dict[str, Tuple[Any, float]] = {}
        for mname in method_order:
            if mname == "WKSL (Stage 1-2)":
                fitted_lifters[mname] = (wksl_s12, fit_s12)
            elif mname == "WKSL (Full)":
                fitted_lifters[mname] = (wksl_full, fit_full)
            else:
                t0 = time.perf_counter()
                lf_fit = factories[mname]().fit(ds_train, T_ini=T_ini, T_f=T_f, tau_d=tau_d)
                fitted_lifters[mname] = (lf_fit, time.perf_counter() - t0)

        def _make_cl_cfg(lf_obj: Any, bil_iters: int = 2) -> DeePCConfig:
            return DeePCConfig(
                Q_diag=spec["Q_diag"],
                R_diag=spec["R_diag"],
                R_du_diag=spec["R_du_diag"],
                lambda_sigma=spec["lambda_sigma"],
                mu=max(1e-6, float(lf_obj.mu_)),
                lambda_eq=1e5,
                bil_rti_iters=bil_iters,
                use_centered_cost=True,
            )

        # Alternating forward-and-reverse (ABCD...DCBA) closed-loop timing passes on the same host
        cl_fwd: Dict[str, Dict[str, Any]] = {}
        cl_rev: Dict[str, Dict[str, Any]] = {}
        ctrls_ref: Dict[str, Any] = {}
        for mname in method_order:
            lf_obj, _ = fitted_lifters[mname]
            ctrl_f = build_controller_for_lifter(lf_obj, ds_train, win_tr, sys_obj, _make_cl_cfg(lf_obj))
            ctrls_ref[mname] = ctrl_f
            cl_fwd[mname] = simulate_closed_loop_deepc(
                system=sys_obj, controller=ctrl_f, x0=spec["x0"],
                ref_traj=ref_traj, noise_std=noise_std, seed=321, u_ref_true=u_ref_true,
            )
        for mname in reversed(method_order):
            lf_obj, _ = fitted_lifters[mname]
            ctrl_r = build_controller_for_lifter(lf_obj, ds_train, win_tr, sys_obj, _make_cl_cfg(lf_obj))
            cl_rev[mname] = simulate_closed_loop_deepc(
                system=sys_obj, controller=ctrl_r, x0=spec["x0"],
                ref_traj=ref_traj, noise_std=noise_std, seed=321, u_ref_true=u_ref_true,
            )

        oracle_cost = max(1e-12, float(oracle_res["closed_loop_cost"]))
        for mname in method_order:
            lifter, fit_sec = fitted_lifters[mname]
            ctrl = ctrls_ref[mname]
            cl_res = cl_fwd[mname]
            cl_res_2 = cl_rev[mname]

            ol_nmse, ol_1step = evaluate_open_loop_nmse(
                win_tr, win_te, lifter, ds_train=ds_train, ds_test=ds_test, t_start_common=t_common
            )
            ol_nmse_fresh, _ = evaluate_open_loop_nmse(
                win_tr, win_te_fresh, lifter, ds_train=ds_train, ds_test=ds_test_fresh, t_start_common=t_common
            )

            ms_mean = 0.5 * (float(cl_res["solve_ms_mean"]) + float(cl_res_2["solve_ms_mean"]))
            ms_med = 0.5 * (float(cl_res["solve_ms_median"]) + float(cl_res_2["solve_ms_median"]))
            ms_p95 = 0.5 * (float(cl_res["solve_ms_p95"]) + float(cl_res_2["solve_ms_p95"]))
            ms_std = 0.5 * (float(cl_res["solve_ms_std"]) + float(cl_res_2["solve_ms_std"]))
            pv_extra = int(getattr(ctrl, "p_v_extra", 0))
            raw_evals = int(getattr(lifter, "n_raw_evals_", int(lifter.p) + pv_extra))
            cost_ratio = float(cl_res["closed_loop_cost"]) / oracle_cost

            notes = ""
            extra: Dict[str, Any] = {}
            if isinstance(lifter, WKSLLifter):
                cert = lifter.certificate_
                fam = lifter.selected_family_
                mode = lifter._mode
                bil_str = (
                    f", AUX({cert.channel_kind_selected}, p_v={cert.p_v_selected})"
                    if (cert and cert.recommend_bilinear)
                    else ""
                )
                it_str = ", IT1" if getattr(lifter, "iterated_rollout_", False) else ""
                notes = f"fam={fam}, {mode}{bil_str}{it_str}, rawD={raw_evals}"
                extra = {
                    "selected_family": fam,
                    "mode": mode,
                    "iterated_rollout": bool(getattr(lifter, "iterated_rollout_", False)),
                    "val_curve": {str(k): float(v[0]) for k, v in lifter.val_curve_.items()},
                    "family_scores": {k: {"p": int(v[0]), "nmse": float(v[1])} for k, v in lifter.family_scores_.items()},
                    "stage2_val_nmse": float(lifter.stage2_val_nmse_),
                    "stage3_val_nmse": float(lifter.stage3_val_nmse_),
                }
                if cert is not None:
                    extra["certificate"] = {
                        "linear_1step_nmse": float(cert.linear_1step_nmse),
                        "lifted_1step_nmse": float(cert.lifted_1step_nmse),
                        "state_captured": float(cert.state_captured_fraction),
                        "state_remaining": float(cert.state_remaining_fraction),
                        "input_nonlin": float(cert.input_nonlin_fraction),
                        "bilinear": float(cert.bilinear_fraction),
                        "noise_lag_floor": float(cert.noise_lag_floor_fraction),
                        "post_lift_aux_fraction": float(cert.post_lift_aux_fraction),
                        "recommend_bilinear": bool(cert.recommend_bilinear),
                        "p_bil_selected": int(cert.p_bil_selected),
                        "p_v_selected": int(cert.p_v_selected),
                        "channel_kind_selected": str(cert.channel_kind_selected),
                    }
            elif isinstance(lifter, CVPolynomialLifter):
                notes = f"deg={lifter.selected_degree_}, {lifter.selected_mode_}, p_v={pv_extra}"
                extra = {
                    "selected_degree": int(lifter.selected_degree_),
                    "selected_mode": str(lifter.selected_mode_),
                    "iterated_rollout": bool(lifter.iterated_rollout_),
                }
            elif isinstance(lifter, SINDyMPCLifter):
                notes = f"deg={lifter.poly_deg_}, trig={lifter.inc_trig_}, jnt={lifter.inc_joint_}, lam={lifter.lam_:.0e}"
                extra = {
                    "poly_deg": int(lifter.poly_deg_),
                    "inc_trig": bool(lifter.inc_trig_),
                    "inc_joint": bool(lifter.inc_joint_),
                    "lam": float(lifter.lam_),
                }
            elif isinstance(lifter, OFRPolynomialLifter):
                notes = f"OFR-ERR p={lifter.p}, rawD={raw_evals}"
            elif getattr(lifter, "is_rokdeepc", False):
                notes = f"support N={lifter.p}, GN-SQP"
            elif getattr(lifter, "is_delay_koopman", False):
                notes = f"T_ini_d={lifter.T_ini_eff_} (lags={lifter.p})"
            elif hasattr(lifter, "p_bil_"):
                notes = f"full BIL(p_b={lifter.p_bil_}, p_v={pv_extra})"
            elif mname == "K-SPC-MLP(p*)":
                notes = f"matched p*={lifter.p}, subspace-MLP"

            div_flag = " [DIV]" if cl_res["diverged"] else ""
            print(
                f"  {mname:19s} | {lifter.p:4d} | {ol_nmse:11.3e} | {cl_res['tracking_rmse']:7.4f} | "
                f"{cl_res['steady_state_rmse']:7.4f} | {cost_ratio:6.3f} | {ms_med:7.3f} | {fit_sec:6.2f} | {notes}{div_flag}"
            )

            bench_entry["methods"][mname] = {
                "p": int(lifter.p),
                "p_v_extra": pv_extra,
                "n_raw_evals": raw_evals,
                "mu": float(lifter.mu_),
                "ol_nmse": float(ol_nmse),
                "ol_nmse_fresh": float(ol_nmse_fresh),
                "ol_1step_nmse": float(ol_1step),
                "cl_rmse": float(cl_res["tracking_rmse"]),
                "steady_state_rmse": float(cl_res["steady_state_rmse"]),
                "closed_loop_cost": float(cl_res["closed_loop_cost"]),
                "oracle_cost_ratio": float(cost_ratio),
                "cl_mae": float(cl_res["tracking_mae"]),
                "control_energy": float(cl_res["control_energy"]),
                "solve_ms_mean": float(ms_mean),
                "solve_ms_median": float(ms_med),
                "solve_ms_p95": float(ms_p95),
                "solve_ms_std": float(ms_std),
                "sqp_pass2_frac": float(cl_res["sqp_pass2_frac"]),
                "sqp_backtrack_frac": float(cl_res["sqp_backtrack_frac"]),
                "y_final": [float(v) for v in cl_res["ys"][-1]],
                "u_final": [float(v) for v in cl_res["us"][-1]],
                "diverged": bool(cl_res["diverged"]),
                "fit_sec": float(fit_sec),
                **extra,
            }

            safe_m = (
                mname.replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("-", "_")
                .replace("*", "star")
                .replace(".", "")
            )
            traj_store[f"{key}__{safe_m}__ys"] = cl_res["ys"]
            traj_store[f"{key}__{safe_m}__us"] = cl_res["us"]
            traj_store[f"{key}__{safe_m}__xs"] = cl_res["xs"]

        # M1(c), M6, Q3: SQP 2-pass vs. converged NMPC (25 passes) gap on iterated plants
        gap_entry: Dict[str, Any] = {}
        for mcheck in ("WKSL (Full)", "SINDy-MPC (ad.)"):
            lf_c, _ = fitted_lifters[mcheck]
            is_it = bool(getattr(lf_c, "iterated_rollout_", False) or getattr(lf_c, "bil_fn", None) is not None or getattr(lf_c, "is_sindy_mpc", False))
            if not is_it:
                continue
            ctrl_25 = build_controller_for_lifter(lf_c, ds_train, win_tr, sys_obj, _make_cl_cfg(lf_c, bil_iters=25))
            res_25 = simulate_closed_loop_deepc(
                system=sys_obj, controller=ctrl_25, x0=spec["x0"],
                ref_traj=ref_traj, noise_std=noise_std, seed=321, u_ref_true=u_ref_true,
            )
            res_2 = cl_fwd[mcheck]
            c2 = float(res_2["closed_loop_cost"])
            c25 = float(res_25["closed_loop_cost"])
            rel_gap = 100.0 * (c2 - c25) / max(1e-12, abs(c25))
            gap_entry[mcheck] = {
                "cl_rmse_2pass": float(res_2["tracking_rmse"]),
                "cl_rmse_25pass": float(res_25["tracking_rmse"]),
                "ss_rmse_2pass": float(res_2["steady_state_rmse"]),
                "ss_rmse_25pass": float(res_25["steady_state_rmse"]),
                "cost_2pass": c2,
                "cost_25pass": c25,
                "rel_cost_gap_pct": float(rel_gap),
                "pass2_frac_2pass": float(res_2["sqp_pass2_frac"]),
                "backtrack_frac_2pass": float(res_2["sqp_backtrack_frac"]),
                "med_ms_2pass": float(res_2["solve_ms_median"]),
                "med_ms_25pass": float(res_25["solve_ms_median"]),
                "diverged_25pass": bool(res_25["diverged"]),
            }
            print(
                f"    [SQP 2-pass vs 25-pass NMPC | {mcheck}] RMSE: {res_2['tracking_rmse']:.4f} vs {res_25['tracking_rmse']:.4f} | "
                f"Cost gap: {rel_gap:+.3f}% | pass2={res_2['sqp_pass2_frac']*100:.1f}%, bt={res_2['sqp_backtrack_frac']*100:.1f}% | "
                f"med: {res_2['solve_ms_median']:.2f} vs {res_25['solve_ms_median']:.2f} ms"
            )
        if gap_entry:
            all_results["sqp_vs_nmpc_gap"][key] = gap_entry

        all_results["benchmarks"][key] = bench_entry

    # Compute M4 per-plant ranks, win counts, 6-plant geometric means, and leave-one-out sensitivity
    phys_6 = [
        "InvertedPendulum", "ControlledLorenz", "BilinearDCMotor",
        "ExothermicCSTR", "PartialObsDuffing", "TwoLinkPendulum",
    ]
    ranks_ol: Dict[str, List[int]] = {m: [] for m in method_order}
    wins_ol: Dict[str, int] = {m: 0 for m in method_order}
    for pk in phys_6:
        ordered = sorted(method_order, key=lambda m: all_results["benchmarks"][pk]["methods"][m]["ol_nmse"])
        wins_ol[ordered[0]] += 1
        for r_idx, m in enumerate(ordered, start=1):
            ranks_ol[m].append(r_idx)

    gmeans_6: Dict[str, float] = {}
    gmeans_6_fresh: Dict[str, float] = {}
    loo_gmeans: Dict[str, Dict[str, float]] = {}
    for m in method_order:
        vals = [all_results["benchmarks"][pk]["methods"][m]["ol_nmse"] for pk in phys_6]
        vals_f = [all_results["benchmarks"][pk]["methods"][m]["ol_nmse_fresh"] for pk in phys_6]
        gmeans_6[m] = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-20)))))
        gmeans_6_fresh[m] = float(np.exp(np.mean(np.log(np.maximum(vals_f, 1e-20)))))
    for drop_pk in phys_6:
        sub = [pk for pk in phys_6 if pk != drop_pk]
        loo_gmeans[drop_pk] = {
            m: float(np.exp(np.mean(np.log(np.maximum([all_results["benchmarks"][pk]["methods"][m]["ol_nmse"] for pk in sub], 1e-20)))))
            for m in ("WKSL (Full)", "WKSL (Stage 1-2)", "CV-Poly (ad.)", "OFR-Poly (ad.)", "SINDy-MPC (ad.)", "RBF-TPS(50)", "Delay-Koopman")
        }
    all_results["summary_aggregates"] = {
        "phys_6_keys": phys_6,
        "ol_gmean_6": gmeans_6,
        "ol_gmean_6_fresh": gmeans_6_fresh,
        "ol_ranks_per_plant": ranks_ol,
        "ol_mean_rank": {m: float(np.mean(ranks_ol[m])) for m in method_order},
        "ol_win_count_6": wins_ol,
        "leave_one_out_ol_gmean": loo_gmeans,
    }

    # Training Sensor-Noise Sweep on InvertedPendulum (holding latent trajectories fixed!)
    print("\n" + "=" * 124)
    print("  TRAINING MEASUREMENT-NOISE SWEEP: InvertedPendulum (latent trajectories fixed across sigma_v)")
    print("=" * 124)
    sys_pend = InvertedPendulum()
    t_pend_common = common_test_t_start(1, 1, extra_delays=5)
    ds_te_clean = sys_pend.generate_dataset(n_traj=10, T=50, noise_std=0.0, seed=999)
    win_te_clean = extract_behavioral_windows(ds_te_clean, T_ini=1, T_f=12, tau_d=1, min_t_start=t_pend_common)
    ref_pend = sys_pend.default_reference(90)
    u_ref_pend = np.stack([compute_true_steady_state_input(sys_pend, ref_pend[k], np.array([30.0, 2.0]), np.array([0.02])) for k in range(90)])
    ds_tr_base = sys_pend.generate_dataset(n_traj=20, T=50, noise_std=0.0, seed=100)

    for sigma_v in [0.0, 0.01, 0.03, 0.06]:
        ds_tr_n = sys_pend.generate_dataset(n_traj=20, T=50, noise_std=sigma_v, seed=100)
        assert np.array_equal(ds_tr_n.xs[0], ds_tr_base.xs[0]) and np.array_equal(ds_tr_n.us[0], ds_tr_base.us[0])
        win_tr_n = extract_behavioral_windows(ds_tr_n, T_ini=1, T_f=12, tau_d=1)

        wksl_n = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)
        pm_n = max(1, int(wksl_n.p))
        noise_methods = [
            ("Linear DeePC", LinearLifter().fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("Delay-Koopman", DelayKoopmanLifter(extra_delays=5).fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("RoKDeePC (2023)", RoKDeePCLifter().fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("KB-DeePC (2025)", KBDeePCLifter(degree=2).fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("CV-Poly (ad.)", CVPolynomialLifter().fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("OFR-Poly (ad.)", OFRPolynomialLifter(p_max=10, include_trig=True).fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("SINDy-MPC (ad.)", SINDyMPCLifter().fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("RBF-TPS(50)", RBFLifter(n_centers=50, kernel="thinplate", seed=0).fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("DeepKoopman-MLP(8)", DeepKoopmanMLPLifter(p_dim=8, hidden=32, horizon=5, max_iter=200, seed=0).fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("K-SPC-MLP(p*)", KoopmanSubspaceMLPLifter(p_dim=pm_n, hidden=32, max_iter=120, seed=0).fit(ds_tr_n, T_ini=1, T_f=12, tau_d=1)),
            ("WKSL (Full)", wksl_n),
        ]

        row_res: Dict[str, Any] = {}
        print(f"\n  training sigma_v = {sigma_v:.3f} (SNR={f'{compute_snr_db(ds_tr_n, sigma_v):.1f}dB' if sigma_v > 0 else 'inf'}):")
        for mname, lifter in noise_methods:
            ol_nmse, _ = evaluate_open_loop_nmse(
                win_tr_n, win_te_clean, lifter, ds_train=ds_tr_n, ds_test=ds_te_clean, t_start_common=t_pend_common
            )
            cfg_cl = DeePCConfig(
                Q_diag=np.array([30.0, 2.0]),
                R_diag=np.array([0.02]),
                R_du_diag=np.array([0.05]),
                lambda_sigma=2e4,
                mu=max(1e-6, float(lifter.mu_)),
                use_centered_cost=True,
            )
            ctrl = build_controller_for_lifter(lifter, ds_tr_n, win_tr_n, sys_pend, cfg_cl)
            cl = simulate_closed_loop_deepc(
                sys_pend, ctrl, np.array([-1.4, 0.5]), ref_pend, noise_std=sigma_v, seed=321, u_ref_true=u_ref_pend
            )
            row_res[mname] = {
                "p": int(lifter.p),
                "ol_nmse": float(ol_nmse),
                "cl_rmse": float(cl["tracking_rmse"]),
                "steady_state_rmse": float(cl["steady_state_rmse"]),
                "closed_loop_cost": float(cl["closed_loop_cost"]),
                "solve_ms_mean": float(cl["solve_ms_mean"]),
                "diverged": bool(cl["diverged"]),
            }
            print(
                f"    {mname:19s} | p={lifter.p:4d} | OL NMSE={ol_nmse:.3e} | "
                f"CL RMSE={cl['tracking_rmse']:.4f} | SS={cl['steady_state_rmse']:.4f}"
            )
        all_results["noise_sweep"][str(sigma_v)] = row_res

    with open("results/benchmark_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    np.savez_compressed("results/trajectories.npz", **traj_store)
    print("\nSaved results to results/benchmark_results.json and results/trajectories.npz")


if __name__ == "__main__":
    run_all_benchmarks()
