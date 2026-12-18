"""Closed-Loop Robustness Suite under Process Disturbances, Parametric Plant-Model
Mismatch (+/-15%), and Out-of-Support Operating Conditions (M5 & Q4):
  1. Bounded process disturbances (sustained step + uniform stochastic state disturbances)
     on InvertedPendulum, ExothermicCSTR, PartialObsDuffing, and TwoLinkPendulum.
  2. Parametric plant-model mismatch (+/-15% physical parameter shift between offline
     training data and closed-loop deployment plant) on all four systems.
  3. Out-of-support initial states & setpoints comparing finite soft-saturation
     envelope (B = 2.6/2.8) vs. unbounded (B = inf), CV-Poly, SINDy-MPC, and RBF-TPS(50).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Tuple
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines import (
    CVPolynomialLifter,
    DelayKoopmanLifter,
    KBDeePCLifter,
    LinearLifter,
    OFRPolynomialLifter,
    RBFLifter,
    SINDyMPCLifter,
)
from src.deepc import (
    DeePCConfig,
    OracleNMPCController,
    compute_true_steady_state_input,
    simulate_closed_loop_deepc,
)
from src.hankel import extract_behavioral_windows
from src.systems import (
    InvertedPendulum,
    PartialObsDuffing,
    RunawayArrheniusCSTR,
    TwoLinkManipulator,
)
from src.wksl import WKSLConfig, WKSLLifter
from experiments.run_benchmarks import build_controller_for_lifter


def _compute_u_ref_seq(sys_obj, ref_traj: np.ndarray, Q_diag: np.ndarray, R_diag: np.ndarray) -> np.ndarray:
    cache: Dict[Tuple[float, ...], np.ndarray] = {}
    u_ref = np.zeros((ref_traj.shape[0], sys_obj.m), dtype=np.float64)
    for k in range(ref_traj.shape[0]):
        rk = tuple(np.round(ref_traj[k], 5))
        if rk not in cache:
            cache[rk] = compute_true_steady_state_input(sys_obj, ref_traj[k], Q_diag, R_diag)
        u_ref[k] = cache[rk]
    return u_ref


def run_robustness_suite() -> None:
    t0 = time.perf_counter()
    os.makedirs("results", exist_ok=True)
    out: Dict[str, Any] = {
        "process_disturbances": {},
        "parametric_mismatch": {},
        "out_of_support": {},
    }

    print("=" * 112)
    print("  CLOSED-LOOP ROBUSTNESS SUITE: DISTURBANCES, +/-15% PARAMETRIC MISMATCH & OUT-OF-SUPPORT STRESS TESTS")
    print("=" * 112)

    # Plant specs and perturbed deployment plants
    plant_configs = [
        {
            "key": "InvertedPendulum",
            "train_sys": InvertedPendulum(),
            "mismatch_plus": InvertedPendulum(g_over_l=6.0 * 1.15, damping=0.25 * 0.85),
            "mismatch_minus": InvertedPendulum(g_over_l=6.0 * 0.85, damping=0.25 * 1.15),
            "n_tr": 20, "T_tr": 50, "T_ini": 1, "T_f": 12, "tau_d": 1, "noise_std": 0.0,
            "cl_steps": 90, "x0": np.array([-1.4, 0.5]),
            "Q_diag": np.array([30.0, 2.0]), "R_diag": np.array([0.02]), "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "dist_fn": lambda t, x, rng: np.array([0.0, rng.uniform(-0.08, 0.08) + (0.06 if 35 <= t < 55 else 0.0)]),
            "oos_x0": np.array([-2.6, 2.4]),
            "oos_ref_fn": lambda n, dt: np.column_stack([
                np.where(np.arange(n) * dt < 1.8, 1.85, np.where(np.arange(n) * dt < 3.6, -1.75, 0.0)),
                np.zeros(n),
            ]),
        },
        {
            "key": "ExothermicCSTR",
            "train_sys": RunawayArrheniusCSTR(),
            "mismatch_plus": RunawayArrheniusCSTR(Da=0.078 * 1.15, beta_c=0.35 * 0.85),
            "mismatch_minus": RunawayArrheniusCSTR(Da=0.078 * 0.85, beta_c=0.35 * 1.15),
            "n_tr": 22, "T_tr": 50, "T_ini": 1, "T_f": 10, "tau_d": 1, "noise_std": 0.01,
            "cl_steps": 100, "x0": np.array([0.12, 0.80]),
            "Q_diag": np.array([0.0, 25.0]), "R_diag": np.array([0.05]), "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "dist_fn": lambda t, x, rng: np.array([rng.uniform(-0.008, 0.008), rng.uniform(-0.04, 0.04) + (0.05 if 40 <= t < 60 else 0.0)]),
            "oos_x0": np.array([0.05, 5.10]),
            "oos_ref_fn": lambda n, dt: np.column_stack([
                np.zeros(n),
                np.where(np.arange(n) * dt < 2.4, 4.30, 2.35),
            ]),
        },
        {
            "key": "PartialObsDuffing",
            "train_sys": PartialObsDuffing(),
            "mismatch_plus": PartialObsDuffing(beta=1.15, delta=0.30 * 0.85),
            "mismatch_minus": PartialObsDuffing(beta=0.85, delta=0.30 * 1.15),
            "n_tr": 20, "T_tr": 55, "T_ini": 3, "T_f": 10, "tau_d": 3, "noise_std": 0.015,
            "cl_steps": 90, "x0": np.array([-1.0, 0.3]),
            "Q_diag": np.array([25.0]), "R_diag": np.array([0.08]), "R_du_diag": np.array([0.10]),
            "lambda_sigma": 1e4,
            "dist_fn": lambda t, x, rng: np.array([0.0, rng.uniform(-0.06, 0.06) + (0.05 if 30 <= t < 50 else 0.0)]),
            "oos_x0": np.array([-2.2, 1.8]),
            "oos_ref_fn": lambda n, dt: np.where(np.arange(n) * dt < 2.4, 1.65, np.where(np.arange(n) * dt < 4.8, -1.55, 0.0))[:, None],
        },
        {
            "key": "TwoLinkPendulum",
            "train_sys": TwoLinkManipulator(),
            "mismatch_plus": TwoLinkManipulator(g1=5.5 * 1.15, g2=4.5 * 1.15, kc=1.2 * 1.15),
            "mismatch_minus": TwoLinkManipulator(g1=5.5 * 0.85, g2=4.5 * 0.85, kc=1.2 * 0.85),
            "n_tr": 24, "T_tr": 50, "T_ini": 1, "T_f": 12, "tau_d": 1, "noise_std": 0.02,
            "cl_steps": 90, "x0": np.array([-1.3, 1.1, 0.4, -0.4]),
            "Q_diag": np.array([30.0, 30.0, 2.0, 2.0]), "R_diag": np.array([0.02, 0.02]), "R_du_diag": np.array([0.05, 0.05]),
            "lambda_sigma": 2e4,
            "dist_fn": lambda t, x, rng: np.array([0.0, 0.0, rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)]),
            "oos_x0": np.array([-2.3, 2.2, 1.8, -1.8]),
            "oos_ref_fn": lambda n, dt: np.column_stack([
                np.where(np.arange(n) * dt < 1.8, 1.65, -1.55),
                np.where(np.arange(n) * dt < 1.8, -1.55, 1.65),
                np.zeros(n),
                np.zeros(n),
            ]),
        },
    ]

    for pcfg in plant_configs:
        key = pcfg["key"]
        sys_tr = pcfg["train_sys"]
        T_ini, T_f, tau_d = pcfg["T_ini"], pcfg["T_f"], pcfg["tau_d"]
        ds_tr = sys_tr.generate_dataset(pcfg["n_tr"], pcfg["T_tr"], noise_std=pcfg["noise_std"], seed=100)
        win_tr = extract_behavioral_windows(ds_tr, T_ini, T_f, tau_d)
        ref_nom = sys_tr.default_reference(pcfg["cl_steps"])
        u_ref_nom = _compute_u_ref_seq(sys_tr, ref_nom, pcfg["Q_diag"], pcfg["R_diag"])

        # Fit models on nominal offline training data ONLY
        wksl_full = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=0)).fit(ds_tr, T_ini, T_f, tau_d)
        wksl_unb = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, soft_bound_override=0.0, seed=0)).fit(ds_tr, T_ini, T_f, tau_d)

        models: List[Tuple[str, Any]] = [
            ("Nominal Oracle NMPC", None),
            ("Linear DeePC", LinearLifter().fit(ds_tr, T_ini, T_f, tau_d)),
            ("Delay-Koopman", DelayKoopmanLifter(extra_delays=5).fit(ds_tr, T_ini, T_f, tau_d)),
            ("KB-DeePC (2025)", KBDeePCLifter(degree=2).fit(ds_tr, T_ini, T_f, tau_d)),
            ("CV-Poly (ad.)", CVPolynomialLifter().fit(ds_tr, T_ini, T_f, tau_d)),
            ("OFR-Poly (ad.)", OFRPolynomialLifter(p_max=10, include_trig=True).fit(ds_tr, T_ini, T_f, tau_d)),
            ("SINDy-MPC (ad.)", SINDyMPCLifter().fit(ds_tr, T_ini, T_f, tau_d)),
            ("RBF-TPS(50)", RBFLifter(50, "thinplate", seed=0).fit(ds_tr, T_ini, T_f, tau_d)),
            ("WKSL (B=inf)", wksl_unb),
            ("WKSL (Full)", wksl_full),
        ]

        print(f"\n>>> Robustness Stress Tests: {key}")

        def _eval_model(mname: str, lf: Any, deploy_sys, x0_v, ref_v, u_ref_v, dist_fn=None) -> Dict[str, Any]:
            cfg_cl = DeePCConfig(
                Q_diag=pcfg["Q_diag"], R_diag=pcfg["R_diag"], R_du_diag=pcfg["R_du_diag"],
                lambda_sigma=pcfg["lambda_sigma"], mu=max(1e-6, float(lf.mu_)) if lf is not None else 1e-4,
                bil_rti_iters=2, use_centered_cost=True,
            )
            if lf is None:
                ctrl = OracleNMPCController(sys_tr, T_f=T_f, config=cfg_cl, T_ini=T_ini, tau_d=tau_d)
            else:
                ctrl = build_controller_for_lifter(lf, ds_tr, win_tr, sys_tr, cfg_cl)
            # Average over 5 disturbance / noise seeds for robustness stability
            rmses, sss, costs, divs = [], [], [], 0
            n_rep = 5 if dist_fn is not None else 1
            for r_s in range(n_rep):
                res = simulate_closed_loop_deepc(
                    system=sys_tr, controller=ctrl, x0=x0_v, ref_traj=ref_v,
                    noise_std=pcfg["noise_std"], seed=500 + r_s,
                    deploy_system=deploy_sys, disturbance_fn=dist_fn, u_ref_true=u_ref_v,
                )
                rmses.append(float(res["tracking_rmse"]))
                sss.append(float(res["steady_state_rmse"]))
                costs.append(float(res["closed_loop_cost"]))
                if res["diverged"]:
                    divs += 1
            return {
                "cl_rmse": float(np.mean(rmses)),
                "cl_rmse_std": float(np.std(rmses, ddof=1)) if n_rep > 1 else 0.0,
                "ss_rmse": float(np.mean(sss)),
                "closed_loop_cost": float(np.mean(costs)),
                "n_diverged": int(divs),
                "n_runs": int(n_rep),
            }

        dist_entry, mis_entry, oos_entry = {}, {}, {}
        oos_ref = pcfg["oos_ref_fn"](pcfg["cl_steps"], sys_tr.dt)
        u_ref_oos = _compute_u_ref_seq(sys_tr, oos_ref, pcfg["Q_diag"], pcfg["R_diag"])

        print(f"  {'Method':20s} | {'Disturb RMSE (div)':18s} | {'+15% Mis RMSE':14s} | {'-15% Mis RMSE':14s} | {'Out-of-Supp RMSE':16s}")
        print("  " + "-" * 94)
        for mname, lf in models:
            r_dist = _eval_model(mname, lf, sys_tr, pcfg["x0"], ref_nom, u_ref_nom, dist_fn=pcfg["dist_fn"])
            r_mp = _eval_model(mname, lf, pcfg["mismatch_plus"], pcfg["x0"], ref_nom, u_ref_nom)
            r_mm = _eval_model(mname, lf, pcfg["mismatch_minus"], pcfg["x0"], ref_nom, u_ref_nom)
            r_oos = _eval_model(mname, lf, sys_tr, pcfg["oos_x0"], oos_ref, u_ref_oos)
            dist_entry[mname] = r_dist
            mis_entry[mname] = {"plus_15pct": r_mp, "minus_15pct": r_mm}
            oos_entry[mname] = r_oos

            d_s = f"{r_dist['cl_rmse']:.4f} ({r_dist['n_diverged']}/{r_dist['n_runs']})"
            mp_s = f"{r_mp['cl_rmse']:.4f}{'*' if r_mp['n_diverged'] else ''}"
            mm_s = f"{r_mm['cl_rmse']:.4f}{'*' if r_mm['n_diverged'] else ''}"
            oos_s = f"{r_oos['cl_rmse']:.4f}{'*' if r_oos['n_diverged'] else ''}"
            print(f"  {mname:20s} | {d_s:18s} | {mp_s:14s} | {mm_s:14s} | {oos_s:16s}")

        out["process_disturbances"][key] = dist_entry
        out["parametric_mismatch"][key] = mis_entry
        out["out_of_support"][key] = oos_entry

    with open("results/robustness_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved robustness results to results/robustness_results.json in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    run_robustness_suite()
