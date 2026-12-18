"""Paired 20-Seed Statistical Robustness Study across ALL SIX Physical Benchmarks
and THREE Diverse Closed-Loop Scenarios per Plant (M3 & M7):
  1. InvertedPendulum   (wide-angle trigonometric reversals)
  2. ControlledLorenz   (chaotic strange-attractor lobe switching)
  3. BilinearDCMotor    (multiplicative state-input bilinear dynamics)
  4. ExothermicCSTR     (Arrhenius exothermic reactor with jacket gain reversal)
  5. PartialObsDuffing  (partially observed noisy double-well oscillator)
  6. TwoLinkPendulum    (4-state, 2-input position-coupled double pendulum)

Pairs independent dataset seed (100 + 13*s), feature seed (s), and closed-loop
noise seed (321 + s) across s in {0..19} (20 seeds), reporting:
  - Open-loop multi-step NMSE (mean, SD, 95% t-CI, median, IQR, max)
  - Closed-loop tracking RMSE, steady-state RMSE, and Oracle-normalized cost across
    Scenario 1 (nominal) and averaged across Scenarios 1-3 (diverse x0 & references)
  - Separate divergence counts (n_div / 20)
  - Paired Wilcoxon signed-rank and paired t-test p-values (WKSL vs each baseline)
  - WKSL selection-frequency statistics (family, p*, p_v*, iterated mode) across 20 seeds
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

# Prevent BLAS thread oversubscription inside multiprocessing workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines import (
    CVPolynomialLifter,
    DelayKoopmanLifter,
    KBDeePCLifter,
    KoopmanSubspaceMLPLifter,
    LinearLifter,
    OFRPolynomialLifter,
    RBFLifter,
    RoKDeePCLifter,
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
    BilinearDCMotor,
    ControlledLorenz,
    InvertedPendulum,
    PartialObsDuffing,
    RunawayArrheniusCSTR,
    TwoLinkManipulator,
)
from src.wksl import WKSLConfig, WKSLLifter
from experiments.run_benchmarks import (
    build_controller_for_lifter,
    common_test_t_start,
    evaluate_open_loop_nmse,
)


def make_system_and_scenarios(key: str) -> Dict[str, Any]:
    """Return benchmark specification + 3 diverse (x0, ref_traj) closed-loop scenarios (M3(b))."""
    if key == "InvertedPendulum":
        sys_obj = InvertedPendulum()
        n_st = 90
        t = np.arange(n_st, dtype=np.float64) * sys_obj.dt
        ref1 = sys_obj.default_reference(n_st)
        ref2 = np.zeros((n_st, 2))
        ref2[:, 0] = np.where(t < 1.8, -1.1, np.where(t < 3.6, 0.9, 0.0))
        ref3 = np.zeros((n_st, 2))
        ref3[:, 0] = 1.0 * np.sin(1.2 * t)
        ref3[:, 1] = 1.2 * np.cos(1.2 * t)
        return {
            "key": key, "system": sys_obj,
            "n_tr": 20, "T_tr": 50, "T_ini": 1, "T_f": 12, "tau_d": 1, "noise_std": 0.0,
            "Q_diag": np.array([30.0, 2.0]), "R_diag": np.array([0.02]), "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "scenarios": [
                ("nominal", np.array([-1.4, 0.5]), ref1),
                ("reversed_steps", np.array([1.3, -0.6]), ref2),
                ("smooth_sine", np.array([0.4, 0.0]), ref3),
            ],
        }
    if key == "ControlledLorenz":
        sys_obj = ControlledLorenz()
        n_st = 90
        t = np.arange(n_st, dtype=np.float64) * sys_obj.dt
        w = np.sqrt(72.0) / 10.0
        ref1 = sys_obj.default_reference(n_st)
        ref2 = np.zeros((n_st, 3))
        ref2[:, 0] = np.where(t < 1.125, +w, -w)
        ref2[:, 1] = np.where(t < 1.125, +w, -w)
        ref2[:, 2] = 0.20
        ref3 = np.zeros((n_st, 3))
        ref3[:, 0] = np.where(t < 0.75, 0.0, np.where(t < 1.5, -w, +w))
        ref3[:, 1] = ref3[:, 0]
        ref3[:, 2] = np.where(t < 0.75, -0.5, 0.20)
        return {
            "key": key, "system": sys_obj,
            "n_tr": 24, "T_tr": 55, "T_ini": 1, "T_f": 12, "tau_d": 1, "noise_std": 0.01,
            "Q_diag": np.array([30.0, 30.0, 5.0]), "R_diag": np.array([0.02, 0.02]), "R_du_diag": np.array([0.04, 0.04]),
            "lambda_sigma": 2e4,
            "scenarios": [
                ("nominal", np.array([1.1, 1.3, 0.6]), ref1),
                ("opposite_lobe", np.array([-1.2, -1.0, 0.4]), ref2),
                ("three_stage", np.array([0.6, -0.9, -0.4]), ref3),
            ],
        }
    if key == "BilinearDCMotor":
        sys_obj = BilinearDCMotor()
        n_st = 80
        t = np.arange(n_st, dtype=np.float64) * sys_obj.dt
        ref1 = sys_obj.default_reference(n_st)
        ref2 = np.zeros((n_st, 2))
        ref2[:, 1] = np.where(t < 2.4, -0.75, 0.85)
        ref3 = np.zeros((n_st, 2))
        ref3[:, 1] = 0.7 * np.sin(1.1 * t)
        return {
            "key": key, "system": sys_obj,
            "n_tr": 18, "T_tr": 50, "T_ini": 1, "T_f": 10, "tau_d": 1, "noise_std": 0.0,
            "Q_diag": np.array([0.0, 25.0]), "R_diag": np.array([0.05]), "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "scenarios": [
                ("nominal", np.array([0.9, -0.7]), ref1),
                ("reversed_steps", np.array([-0.8, 0.6]), ref2),
                ("smooth_sine", np.array([0.3, -0.2]), ref3),
            ],
        }
    if key == "ExothermicCSTR":
        sys_obj = RunawayArrheniusCSTR()
        n_st = 100
        t = np.arange(n_st, dtype=np.float64) * sys_obj.dt
        ref1 = sys_obj.default_reference(n_st)
        ref2 = np.zeros((n_st, 2))
        ref2[:, 1] = np.where(t < 2.0, 3.30, np.where(t < 4.0, 2.35, 3.10))
        ref3 = np.zeros((n_st, 2))
        ref3[:, 1] = np.where(t < 2.5, 2.50, 3.45)
        return {
            "key": key, "system": sys_obj,
            "n_tr": 22, "T_tr": 50, "T_ini": 1, "T_f": 10, "tau_d": 1, "noise_std": 0.01,
            "Q_diag": np.array([0.0, 25.0]), "R_diag": np.array([0.05]), "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
            "scenarios": [
                ("nominal", np.array([0.12, 0.80]), ref1),
                ("hot_start_cycle", np.array([0.65, 3.40]), ref2),
                ("two_step_ramp", np.array([0.20, 1.20]), ref3),
            ],
        }
    if key == "PartialObsDuffing":
        sys_obj = PartialObsDuffing()
        n_st = 90
        t = np.arange(n_st, dtype=np.float64) * sys_obj.dt
        ref1 = sys_obj.default_reference(n_st)
        ref2 = np.where(t < 2.4, -1.0, np.where(t < 4.8, 1.0, 0.0))[:, None]
        ref3 = (0.9 * np.sin(0.95 * t))[:, None]
        return {
            "key": key, "system": sys_obj,
            "n_tr": 20, "T_tr": 55, "T_ini": 3, "T_f": 10, "tau_d": 3, "noise_std": 0.015,
            "Q_diag": np.array([25.0]), "R_diag": np.array([0.08]), "R_du_diag": np.array([0.10]),
            "lambda_sigma": 1e4,
            "scenarios": [
                ("nominal", np.array([-1.0, 0.3]), ref1),
                ("reversed_wells", np.array([1.1, -0.4]), ref2),
                ("smooth_sine", np.array([0.2, 0.5]), ref3),
            ],
        }
    if key == "TwoLinkPendulum":
        sys_obj = TwoLinkManipulator()
        n_st = 90
        t = np.arange(n_st, dtype=np.float64) * sys_obj.dt
        ref1 = sys_obj.default_reference(n_st)
        ref2 = np.zeros((n_st, 4))
        ref2[:, 0] = np.where(t < 1.8, -0.9, np.where(t < 3.6, 0.9, 0.0))
        ref2[:, 1] = np.where(t < 1.8, 0.9, np.where(t < 3.6, -0.8, 0.0))
        ref3 = np.zeros((n_st, 4))
        ref3[:, 0] = 0.85 * np.sin(1.1 * t)
        ref3[:, 1] = -0.85 * np.sin(1.1 * t)
        return {
            "key": key, "system": sys_obj,
            "n_tr": 24, "T_tr": 50, "T_ini": 1, "T_f": 12, "tau_d": 1, "noise_std": 0.02,
            "Q_diag": np.array([30.0, 30.0, 2.0, 2.0]), "R_diag": np.array([0.02, 0.02]), "R_du_diag": np.array([0.05, 0.05]),
            "lambda_sigma": 2e4,
            "scenarios": [
                ("nominal", np.array([-1.3, 1.1, 0.4, -0.4]), ref1),
                ("reversed_postures", np.array([1.1, -1.0, -0.3, 0.3]), ref2),
                ("opposing_sine", np.array([0.3, -0.3, 0.0, 0.0]), ref3),
            ],
        }
    raise ValueError(f"Unknown task key: {key}")


METHOD_NAMES = [
    "Linear DeePC",
    "Delay-Koopman",
    "RoKDeePC (2023)",
    "KB-DeePC (2025)",
    "CV-Poly (ad.)",
    "OFR-Poly (ad.)",
    "SINDy-MPC (ad.)",
    "RBF-TPS(50)",
    "K-SPC-MLP(p*)",
    "WKSL (Ours)",
]


def _run_single_seed(args: Tuple[str, int]) -> Dict[str, Any]:
    tkey, s = args
    task = make_system_and_scenarios(tkey)
    sys_obj = task["system"]
    T_ini, T_f, tau_d = task["T_ini"], task["T_f"], task["tau_d"]
    t_common = common_test_t_start(T_ini, tau_d, extra_delays=5)

    ds_tr = sys_obj.generate_dataset(task["n_tr"], task["T_tr"], noise_std=task["noise_std"], seed=100 + 13 * s)
    ds_te = sys_obj.generate_dataset(10, task["T_tr"], noise_std=0.0, seed=999)
    win_tr = extract_behavioral_windows(ds_tr, T_ini, T_f, tau_d)
    win_te = extract_behavioral_windows(ds_te, T_ini, T_f, tau_d, min_t_start=t_common)

    # Compute true steady-state inputs & Oracle NMPC across all 3 scenarios
    scen_u_refs = []
    oracle_scen = []
    cfg_orc = DeePCConfig(
        Q_diag=task["Q_diag"], R_diag=task["R_diag"], R_du_diag=task["R_du_diag"],
        lambda_sigma=task["lambda_sigma"], mu=1e-4, use_centered_cost=True,
    )
    for sc_name, x0_sc, ref_sc in task["scenarios"]:
        cache: Dict[Tuple[float, ...], np.ndarray] = {}
        u_ref = np.zeros((ref_sc.shape[0], sys_obj.m), dtype=np.float64)
        for k_t in range(ref_sc.shape[0]):
            rk = tuple(np.round(ref_sc[k_t], 5))
            if rk not in cache:
                cache[rk] = compute_true_steady_state_input(sys_obj, ref_sc[k_t], task["Q_diag"], task["R_diag"])
            u_ref[k_t] = cache[rk]
        scen_u_refs.append(u_ref)
        orc_c = OracleNMPCController(sys_obj, T_f=T_f, config=cfg_orc, T_ini=T_ini, tau_d=tau_d)
        r_orc = simulate_closed_loop_deepc(
            sys_obj, orc_c, x0_sc, ref_sc, noise_std=task["noise_std"], seed=321 + s, u_ref_true=u_ref
        )
        oracle_scen.append({
            "cl_rmse": float(r_orc["tracking_rmse"]),
            "ss_rmse": float(r_orc["steady_state_rmse"]),
            "cost": float(r_orc["closed_loop_cost"]),
            "diverged": bool(r_orc["diverged"]),
        })

    wksl = WKSLLifter(WKSLConfig(p_max=10, enable_stage3=True, seed=s)).fit(ds_tr, T_ini, T_f, tau_d)
    pm = max(1, int(wksl.p))
    cert = wksl.certificate_

    models = [
        ("Linear DeePC", LinearLifter().fit(ds_tr, T_ini, T_f, tau_d)),
        ("Delay-Koopman", DelayKoopmanLifter(extra_delays=5).fit(ds_tr, T_ini, T_f, tau_d)),
        ("RoKDeePC (2023)", RoKDeePCLifter().fit(ds_tr, T_ini, T_f, tau_d)),
        ("KB-DeePC (2025)", KBDeePCLifter(degree=2).fit(ds_tr, T_ini, T_f, tau_d)),
        ("CV-Poly (ad.)", CVPolynomialLifter().fit(ds_tr, T_ini, T_f, tau_d)),
        ("OFR-Poly (ad.)", OFRPolynomialLifter(p_max=10, include_trig=True).fit(ds_tr, T_ini, T_f, tau_d)),
        ("SINDy-MPC (ad.)", SINDyMPCLifter().fit(ds_tr, T_ini, T_f, tau_d)),
        ("RBF-TPS(50)", RBFLifter(50, "thinplate", seed=s).fit(ds_tr, T_ini, T_f, tau_d)),
        ("K-SPC-MLP(p*)", KoopmanSubspaceMLPLifter(pm, 32, 120, seed=s).fit(ds_tr, T_ini, T_f, tau_d)),
        ("WKSL (Ours)", wksl),
    ]

    seed_res: Dict[str, Any] = {
        "seed": s,
        "wksl_family": str(wksl.selected_family_),
        "wksl_mode": str(wksl._mode),
        "wksl_p": int(wksl.p),
        "wksl_p_bil": int(cert.p_bil_selected) if cert else 0,
        "wksl_p_v": int(cert.p_v_selected) if cert else 0,
        "wksl_channel_kind": str(cert.channel_kind_selected) if cert else "none",
        "wksl_iterated": bool(wksl.iterated_rollout_ or wksl.bil_fn is not None),
        "oracle_scenarios": oracle_scen,
        "methods": {},
    }

    for mname, lf in models:
        nmse, _ = evaluate_open_loop_nmse(win_tr, win_te, lf, ds_tr, ds_te, t_common)
        cfg_cl = DeePCConfig(
            Q_diag=task["Q_diag"], R_diag=task["R_diag"], R_du_diag=task["R_du_diag"],
            lambda_sigma=task["lambda_sigma"], mu=max(1e-6, float(lf.mu_)),
            bil_rti_iters=2, use_centered_cost=True,
        )
        sc_list = []
        for idx_sc, (sc_name, x0_sc, ref_sc) in enumerate(task["scenarios"]):
            ctrl = build_controller_for_lifter(lf, ds_tr, win_tr, sys_obj, cfg_cl)
            cl = simulate_closed_loop_deepc(
                sys_obj, ctrl, x0_sc, ref_sc, noise_std=task["noise_std"], seed=321 + s,
                u_ref_true=scen_u_refs[idx_sc],
            )
            orc_c_val = max(1e-12, oracle_scen[idx_sc]["cost"])
            sc_list.append({
                "name": sc_name,
                "cl_rmse": float(cl["tracking_rmse"]),
                "ss_rmse": float(cl["steady_state_rmse"]),
                "cost": float(cl["closed_loop_cost"]),
                "cost_ratio": float(cl["closed_loop_cost"] / orc_c_val),
                "diverged": bool(cl["diverged"]),
            })
        seed_res["methods"][mname] = {
            "p": int(lf.p),
            "ol_nmse": float(nmse),
            "scenarios": sc_list,
        }
    return seed_res


def summarize_metric(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n >= 2 else None
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * std / np.sqrt(n)) if (n >= 2 and std is not None) else None
    q25, q75 = (float(np.percentile(arr, 25)), float(np.percentile(arr, 75))) if n >= 2 else (mean, mean)
    return {
        "mean": mean,
        "std": std,
        "ci95_halfwidth": ci95,
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "max": float(np.max(arr)),
        "n": n,
        "vals": [float(v) for v in arr],
    }


def paired_tests(wksl_vals: List[float], base_vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(wksl_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    diff = a - b
    n = int(diff.size)
    if n < 2:
        return {"n": n, "mean_diff": float(np.mean(diff)) if n == 1 else None, "t_p": None, "wilcoxon_p": None}
    if np.all(np.abs(diff) < 1e-12):
        return {"n": n, "mean_diff": 0.0, "t_stat": 0.0, "t_p": 1.0, "wilcoxon_p": 1.0, "wksl_wins": 0, "ties": n}
    t_res = stats.ttest_rel(a, b)
    try:
        w_res = stats.wilcoxon(diff, zero_method="wilcox")
        w_p = float(w_res.pvalue)
    except ValueError:
        w_p = 1.0
    wins = int(np.sum(diff < -1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    return {
        "n": n,
        "mean_diff": float(np.mean(diff)),
        "t_stat": float(t_res.statistic),
        "t_p": float(t_res.pvalue),
        "wilcoxon_p": w_p,
        "wksl_wins": wins,
        "ties": ties,
    }


def main() -> None:
    t0_all = time.perf_counter()
    task_keys = [
        "InvertedPendulum",
        "ControlledLorenz",
        "BilinearDCMotor",
        "ExothermicCSTR",
        "PartialObsDuffing",
        "TwoLinkPendulum",
    ]
    seeds = list(range(20))
    n_workers = min(8, os.cpu_count() or 4)
    print("=" * 116)
    print(f"  20-SEED PAIRED ROBUSTNESS STUDY ACROSS ALL 6 PHYSICAL BENCHMARKS x 3 SCENARIOS (workers={n_workers})")
    print("=" * 116)

    full_summary: Dict[str, Any] = {"n_seeds": len(seeds), "tasks": {}}

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for tkey in task_keys:
            t_task = time.perf_counter()
            print(f"\n>>> Running 20 paired seeds x 3 scenarios on {tkey}...")
            seed_outputs = list(pool.map(_run_single_seed, [(tkey, s) for s in seeds]))
            seed_outputs.sort(key=lambda d: d["seed"])

            # Selection frequency diagnostics (M7)
            fam_counts: Dict[str, int] = {}
            p_vals, pv_vals, it_vals = [], [], []
            for so in seed_outputs:
                f = so["wksl_family"]
                fam_counts[f] = fam_counts.get(f, 0) + 1
                p_vals.append(so["wksl_p"])
                pv_vals.append(so["wksl_p_v"])
                it_vals.append(1 if so["wksl_iterated"] else 0)

            oracle_nom_rmse = [so["oracle_scenarios"][0]["cl_rmse"] for so in seed_outputs]
            oracle_3sc_rmse = [float(np.mean([sc["cl_rmse"] for sc in so["oracle_scenarios"]])) for so in seed_outputs]
            oracle_nom_cost = [so["oracle_scenarios"][0]["cost"] for so in seed_outputs]

            task_out: Dict[str, Any] = {
                "wksl_p_star": p_vals,
                "wksl_p_star_mean": float(np.mean(p_vals)),
                "wksl_p_star_std": float(np.std(p_vals, ddof=1)),
                "wksl_p_v_star": pv_vals,
                "wksl_p_v_active_frac": float(np.mean([1.0 if v > 0 else 0.0 for v in pv_vals])),
                "wksl_iterated_frac": float(np.mean(it_vals)),
                "wksl_family_counts": fam_counts,
                "oracle_nominal_rmse": summarize_metric(oracle_nom_rmse),
                "oracle_3scen_rmse": summarize_metric(oracle_3sc_rmse),
                "oracle_nominal_cost": summarize_metric(oracle_nom_cost),
                "methods": {},
                "paired_tests_vs_wksl": {},
            }

            wk_ol = [so["methods"]["WKSL (Ours)"]["ol_nmse"] for so in seed_outputs]
            wk_nom_cl = [so["methods"]["WKSL (Ours)"]["scenarios"][0]["cl_rmse"] for so in seed_outputs]
            wk_nom_div = [so["methods"]["WKSL (Ours)"]["scenarios"][0]["diverged"] for so in seed_outputs]
            wk_3sc_cl = [float(np.mean([sc["cl_rmse"] for sc in so["methods"]["WKSL (Ours)"]["scenarios"]])) for so in seed_outputs]
            wk_3sc_div = [any(sc["diverged"] for sc in so["methods"]["WKSL (Ours)"]["scenarios"]) for so in seed_outputs]
            wk_3sc_cr = [float(np.mean([sc["cost_ratio"] for sc in so["methods"]["WKSL (Ours)"]["scenarios"]])) for so in seed_outputs]

            print(
                f"  [{tkey}] finished in {time.perf_counter()-t_task:.1f}s | WKSL p*={np.mean(p_vals):.2f}+/-{np.std(p_vals,ddof=1):.2f}, "
                f"p_v>0: {int(sum(v>0 for v in pv_vals))}/20, fams={fam_counts}"
            )
            print(f"    {'Method':18s} | {'OL NMSE (mean+/-95CI)':23s} | {'Nom RMSE (non-div)':20s} | {'3-Scen RMSE (nd)':20s} | {'J/J_or':>6s} | {'Div(nom/all)':>12s} | {'Wilcox p(OL/3s)':>15s}")
            print("    " + "-" * 126)

            for mname in METHOD_NAMES:
                ol_v = [so["methods"][mname]["ol_nmse"] for so in seed_outputs]
                nom_cl = [so["methods"][mname]["scenarios"][0]["cl_rmse"] for so in seed_outputs]
                nom_ss = [so["methods"][mname]["scenarios"][0]["ss_rmse"] for so in seed_outputs]
                nom_div = [so["methods"][mname]["scenarios"][0]["diverged"] for so in seed_outputs]
                nom_nd = [v for v, d in zip(nom_cl, nom_div) if not d]
                nom_ss_nd = [v for v, d in zip(nom_ss, nom_div) if not d]

                sc3_cl = [float(np.mean([sc["cl_rmse"] for sc in so["methods"][mname]["scenarios"]])) for so in seed_outputs]
                sc3_cr = [float(np.mean([sc["cost_ratio"] for sc in so["methods"][mname]["scenarios"]])) for so in seed_outputs]
                sc3_ss = [float(np.mean([sc["ss_rmse"] for sc in so["methods"][mname]["scenarios"]])) for so in seed_outputs]
                sc3_div_runs = sum(1 for so in seed_outputs for sc in so["methods"][mname]["scenarios"] if sc["diverged"])
                sc3_any_div = [any(sc["diverged"] for sc in so["methods"][mname]["scenarios"]) for so in seed_outputs]
                sc3_nd = [v for v, d in zip(sc3_cl, sc3_any_div) if not d]
                sc3_cr_nd = [v for v, d in zip(sc3_cr, sc3_any_div) if not d]
                sc3_ss_nd = [v for v, d in zip(sc3_ss, sc3_any_div) if not d]

                ol_s = summarize_metric(ol_v)
                nom_s = summarize_metric(nom_nd) if nom_nd else None
                sc3_s = summarize_metric(sc3_nd) if sc3_nd else None
                cr_s = summarize_metric(sc3_cr_nd) if sc3_cr_nd else None
                ss_s = summarize_metric(sc3_ss_nd) if sc3_ss_nd else None

                task_out["methods"][mname] = {
                    "ol_nmse": ol_s,
                    "cl_rmse_all": summarize_metric(nom_cl),
                    "cl_rmse_nondiv": nom_s,
                    "ss_rmse_nondiv": summarize_metric(nom_ss_nd) if nom_ss_nd else None,
                    "n_diverged": int(sum(nom_div)),
                    "n_seeds": len(seeds),
                    "scen3_rmse_nondiv": sc3_s,
                    "scen3_ss_rmse_nondiv": ss_s,
                    "scen3_cost_ratio_nondiv": cr_s,
                    "scen3_total_diverged_runs": int(sc3_div_runs),
                    "scen3_total_runs": int(len(seeds) * 3),
                }

                # Paired tests on common non-diverging seeds (and all 20 seeds for OL NMSE)
                p_ol = paired_tests(wk_ol, ol_v)
                both_nom = [(w, b) for w, b, dw, db in zip(wk_nom_cl, nom_cl, wk_nom_div, nom_div) if (not dw and not db)]
                both_3sc = [(w, b) for w, b, dw, db in zip(wk_3sc_cl, sc3_cl, wk_3sc_div, sc3_any_div) if (not dw and not db)]
                both_cr = [(w, b) for w, b, dw, db in zip(wk_3sc_cr, sc3_cr, wk_3sc_div, sc3_any_div) if (not dw and not db)]
                p_nom = paired_tests([x[0] for x in both_nom], [x[1] for x in both_nom])
                p_3sc = paired_tests([x[0] for x in both_3sc], [x[1] for x in both_3sc])
                p_cr = paired_tests([x[0] for x in both_cr], [x[1] for x in both_cr])
                if mname != "WKSL (Ours)":
                    task_out["paired_tests_vs_wksl"][mname] = {
                        "ol_nmse": p_ol,
                        "nominal_cl_rmse": p_nom,
                        "scen3_cl_rmse": p_3sc,
                        "scen3_cost_ratio": p_cr,
                    }

                ol_str = f"{ol_s['mean']:.2e}+/-{ol_s['ci95_halfwidth']:.1e}"
                nom_str = f"{nom_s['mean']:.4f}+/-{nom_s['ci95_halfwidth']:.4f}" if (nom_s and nom_s['ci95_halfwidth'] is not None) else ("ALL_DIV" if not nom_s else f"{nom_s['mean']:.4f}")
                sc3_str = f"{sc3_s['mean']:.4f}+/-{sc3_s['ci95_halfwidth']:.4f}" if (sc3_s and sc3_s['ci95_halfwidth'] is not None) else ("ALL_DIV" if not sc3_s else f"{sc3_s['mean']:.4f}")
                cr_str = f"{cr_s['mean']:.3f}" if cr_s else "  DIV "
                div_str = f"{int(sum(nom_div)):2d}/20 ({sc3_div_runs:2d}/60)"
                wp_ol = f"{p_ol['wilcoxon_p']:.1e}" if p_ol.get("wilcoxon_p") is not None else "  --   "
                wp_3s = f"{p_3sc['wilcoxon_p']:.1e}" if p_3sc.get("wilcoxon_p") is not None else "  --   "
                print(f"    {mname:18s} | {ol_str:23s} | {nom_str:20s} | {sc3_str:20s} | {cr_str:>6s} | {div_str:>12s} | {wp_ol}/{wp_3s}")

            full_summary["tasks"][tkey] = task_out

    os.makedirs("results", exist_ok=True)
    with open("results/multiseed_results.json", "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\nSaved 20-seed results to results/multiseed_results.json in {time.perf_counter()-t0_all:.1f}s")


if __name__ == "__main__":
    main()
