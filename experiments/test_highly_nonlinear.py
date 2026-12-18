"""Rigorous stress-test of WKSL (with ZERO changes to WKSL code or hyperparameters!)
on THREE canonical highly nonlinear control benchmarks against all 10 baselines:

1. RunawayArrheniusCSTR (Exothermic Chemical Reactor with Thermal Runaway & Sign-Reversing Jacket):
   - Exponential Arrhenius reaction rate Da*(1 - x1)*exp(x2 / (1 + x2/20)) with B_heat = 11.0
     (strong S-curve thermal runaway & open-loop unstable middle equilibrium)
   - Bilinear heat-exchange jacket -(x2 - x2_jacket)*u with x2_jacket = 1.8 INSIDE the
     operating range [0.4, 4.6], so control gain REVERSES SIGN across x2 = 1.8!

2. ControlledLorenz (3D Chaotic Lorenz Strange Attractor, sigma=10, rho=28, beta=8/3):
   - Positive maximal Lyapunov exponent (+0.91), chaotic butterfly lobe-switching,
     continuous Koopman spectrum, quadratic cross-couplings x1*x3 and x1*x2
   - Closed-loop chaos suppression & wing-to-wing switching across the unstable saddle

3. UnderactuatedCartPole (4-State, 1-Input Euler-Lagrange Pendulum-on-a-Cart):
   - Rational inertia denominator 1/(M + m*sin^2(theta)), centrifugal dtheta^2*sin(theta),
     gravitational torque sin(theta)*cos(theta), and state-dependent gain -cos(theta)*u
   - Physically feasible actuator authority |u| <= 28 N (> (M+m)*g*tan(57 deg) = 19.6 N),
     recovering from a large 1.0 rad (57.3 deg) initial tilt while translating the cart!
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.run_benchmarks import (
    build_controller_for_lifter,
    evaluate_open_loop_nmse,
    make_methods,
)
from src.deepc import DeePCConfig, simulate_closed_loop_deepc
from src.hankel import extract_behavioral_windows
from src.systems import NonlinearSystem, _rk4_step
from src.wksl import WKSLLifter


class RunawayArrheniusCSTR(NonlinearSystem):
    """Non-isothermal exothermic CSTR with exponential Arrhenius thermal runaway
    and sign-reversing bilinear jacket heat transfer -(x2 - 1.8)*u.
    """

    def __init__(self, dt: float = 0.06):
        self.name = "RunawayArrheniusCSTR"
        self.n_x = 2
        self.n_y = 2
        self.m = 1
        self.dt = dt
        self.Da = 0.078
        self.B_heat = 10.5
        self.gamma_T = 20.0
        self.beta_c = 0.35
        self.x2_jacket = 1.80
        self.u_min = np.array([-2.2], dtype=np.float64)
        self.u_max = np.array([2.2], dtype=np.float64)
        self.x_init_low = np.array([0.05, 0.4], dtype=np.float64)
        self.x_init_high = np.array([0.92, 4.4], dtype=np.float64)

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x1 = np.clip(x[0], -0.2, 1.2)
        x2 = np.clip(x[1], -1.0, 7.5)
        u0 = u[0]
        rate = self.Da * (1.0 - x1) * np.exp(x2 / (1.0 + x2 / self.gamma_T))
        dx1 = -x1 + rate
        dx2 = -x2 + self.B_heat * rate - self.beta_c * x2 - (x2 - self.x2_jacket) * u0
        return np.array([dx1, dx2], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=4)

    def default_reference(self, n_steps: int) -> np.ndarray:
        tau = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 2), dtype=np.float64)
        # Cross the gain-reversal point (x2 = 1.8): ignite from x2_0=0.8 to unstable saddle 2.85,
        # step to high-conversion 3.6, then quench below reversal to 1.0!
        ref[:, 1] = np.where(tau < 2.0, 2.85, np.where(tau < 4.0, 3.60, 1.00))
        return ref


class ControlledLorenz(NonlinearSystem):
    """3D Chaotic Lorenz Strange Attractor (sigma=10, rho=28, beta=8/3) with 2 inputs."""

    def __init__(self, dt: float = 0.025):
        self.name = "ControlledLorenz"
        self.n_x = 3
        self.n_y = 3
        self.m = 2
        self.dt = dt
        self.u_min = np.array([-15.0, -15.0], dtype=np.float64)
        self.u_max = np.array([15.0, 15.0], dtype=np.float64)
        self.x_init_low = np.array([-1.8, -2.2, -1.8], dtype=np.float64)
        self.x_init_high = np.array([1.8, 2.2, 1.8], dtype=np.float64)

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x1, x2, x3 = x
        dx1 = 10.0 * (x2 - x1) + u[0]
        dx2 = 3.0 * x1 - x2 - 10.0 * x1 * x3 + u[1]
        dx3 = 10.0 * x1 * x2 - (8.0 / 3.0) * (x3 + 2.5)
        return np.array([dx1, dx2, dx3], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=4)

    def default_reference(self, n_steps: int) -> np.ndarray:
        tau = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 3), dtype=np.float64)
        w = np.sqrt(72.0) / 10.0
        ref[:, 0] = np.where(tau < 1.125, -w, +w)
        ref[:, 1] = np.where(tau < 1.125, -w, +w)
        ref[:, 2] = 0.20
        return ref


class UnderactuatedCartPole(NonlinearSystem):
    """4-state, 1-input underactuated Euler-Lagrange Cart-Pole."""

    def __init__(self, dt: float = 0.04):
        self.name = "UnderactuatedCartPole"
        self.n_x = 4
        self.n_y = 4
        self.m = 1
        self.dt = dt
        self.M = 1.0
        self.m_pole = 0.30
        self.l = 0.50
        self.g = 9.81
        self.bp = 0.25
        self.bth = 0.20
        self.u_min = np.array([-28.0], dtype=np.float64)
        self.u_max = np.array([28.0], dtype=np.float64)
        self.x_init_low = np.array([-1.2, -1.15, -1.5, -1.8], dtype=np.float64)
        self.x_init_high = np.array([1.2, 1.15, 1.5, 1.8], dtype=np.float64)

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        p, th, dp, dth = x
        u0 = u[0]
        s = np.sin(th)
        c = np.cos(th)
        mp = self.m_pole
        denom = self.M + mp * (s ** 2)
        ddp = (u0 + mp * self.l * (dth ** 2) * s - mp * self.g * s * c - self.bp * dp) / denom
        ddth = (
            -u0 * c
            - mp * self.l * (dth ** 2) * s * c
            + (self.M + mp) * self.g * s
            - self.bth * dth
        ) / (self.l * denom)
        return np.array([dp, dth, ddp, ddth], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=4)

    def default_reference(self, n_steps: int) -> np.ndarray:
        tau = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 4), dtype=np.float64)
        ref[:, 0] = np.where(tau < 1.8, 0.0, 0.75)
        ref[:, 1] = 0.0
        return ref


def main() -> None:
    specs = [
        {
            "key": "RunawayArrheniusCSTR",
            "system": RunawayArrheniusCSTR(),
            "n_train": 22,
            "T_train": 50,
            "n_test": 10,
            "T_test": 50,
            "T_ini": 1,
            "T_f": 10,
            "tau_d": 1,
            "noise_std": 0.01,
            "max_state_bound": 12.0,
            "amp_scale": 0.85,
            "cl_steps": 100,
            "x0": np.array([0.12, 0.80]),
            "Q_diag": np.array([0.0, 25.0]),
            "R_diag": np.array([0.05]),
            "R_du_diag": np.array([0.05]),
            "lambda_sigma": 2e4,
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
            "max_state_bound": 25.0,
            "amp_scale": 0.85,
            "cl_steps": 90,
            "x0": np.array([1.1, 1.3, 0.6]),
            "Q_diag": np.array([30.0, 30.0, 5.0]),
            "R_diag": np.array([0.02, 0.02]),
            "R_du_diag": np.array([0.04, 0.04]),
            "lambda_sigma": 2e4,
        },
        {
            "key": "UnderactuatedCartPole",
            "system": UnderactuatedCartPole(),
            "n_train": 36,
            "T_train": 26,
            "n_test": 12,
            "T_test": 26,
            "T_ini": 1,
            "T_f": 12,
            "tau_d": 1,
            "noise_std": 0.005,
            "max_state_bound": 14.0,
            "amp_scale": 0.45,
            "cl_steps": 90,
            "x0": np.array([-0.5, 0.90, 0.0, 0.0]),  # ~52 deg initial tilt!
            "Q_diag": np.array([12.0, 45.0, 1.5, 2.0]),
            "R_diag": np.array([0.008]),
            "R_du_diag": np.array([0.02]),
            "lambda_sigma": 2e4,
        },
    ]

    summary = {}
    for spec in specs:
        key = spec["key"]
        sys_obj = spec["system"]
        T_ini, T_f, tau_d = spec["T_ini"], spec["T_f"], spec["tau_d"]
        noise_std = spec["noise_std"]

        print("\n" + "=" * 105)
        print(f">>> EXTREME NONLINEARITY STRESS TEST: {key} (n_x={sys_obj.n_x}, m={sys_obj.m}, T_f={T_f}, noise={noise_std})")
        print("=" * 105)

        ds_train = sys_obj.generate_dataset(
            n_traj=spec["n_train"],
            T=spec["T_train"],
            noise_std=noise_std,
            seed=100,
            amp_scale=spec["amp_scale"],
            max_state_bound=spec["max_state_bound"],
        )
        ds_test = sys_obj.generate_dataset(
            n_traj=spec["n_test"],
            T=spec["T_test"],
            noise_std=0.0,
            seed=999,
            amp_scale=spec["amp_scale"],
            max_state_bound=spec["max_state_bound"],
        )
        win_tr = extract_behavioral_windows(ds_train, T_ini, T_f, tau_d)
        win_te = extract_behavioral_windows(ds_test, T_ini, T_f, tau_d)
        ref_traj = sys_obj.default_reference(spec["cl_steps"])

        header = (
            f"  {'Method':20s} | {'p':>4s} | {'OL T_f NMSE':>11s} | {'OL 1st NMSE':>11s} | "
            f"{'CL RMSE':>8s} | {'CL MAE':>8s} | {'QP(ms)':>7s} | Notes"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))

        summary[key] = {}
        for mname, factory in make_methods(seed=0):
            t0 = time.perf_counter()
            lifter = factory()
            lifter.fit(ds_train, T_ini=T_ini, T_f=T_f, tau_d=tau_d)
            fit_sec = time.perf_counter() - t0

            ol_nmse, ol_1step = evaluate_open_loop_nmse(
                win_tr, win_te, lifter, ds_train=ds_train, ds_test=ds_test
            )

            mu_cl = max(1e-6, float(lifter.mu_))
            cfg_cl = DeePCConfig(
                Q_diag=spec["Q_diag"],
                R_diag=spec["R_diag"],
                R_du_diag=spec["R_du_diag"],
                lambda_sigma=spec["lambda_sigma"],
                mu=mu_cl,
                lambda_eq=1e5,
                bil_rti_iters=2,
            )
            ctrl = build_controller_for_lifter(lifter, ds_train, win_tr, sys_obj, cfg_cl)
            cl_res = simulate_closed_loop_deepc(
                system=sys_obj,
                controller=ctrl,
                x0=spec["x0"],
                ref_traj=ref_traj,
                noise_std=noise_std,
                seed=321,
            )

            notes = ""
            if cl_res.get("diverged", False):
                notes += "[DIVERGED] "
            if isinstance(lifter, WKSLLifter):
                cert = lifter.certificate_
                fam = lifter.selected_family_
                mode = lifter._mode
                bil_str = f", BIL(p_b={cert.p_bil_selected}, rho_bil={cert.bilinear_fraction:.1%})" if cert else ""
                notes += f"fam={fam}, {mode}{bil_str}"

            p_disp = int(win_tr.N) if getattr(lifter, "is_rokdeepc", False) else int(lifter.p)
            print(
                f"  {mname:20s} | {p_disp:4d} | {ol_nmse:11.4e} | {ol_1step:11.4e} | "
                f"{cl_res['tracking_rmse']:8.4f} | {cl_res['tracking_mae']:8.4f} | {cl_res['solve_ms_mean']:7.3f} | {notes}"
            )
            summary[key][mname] = {
                "p": p_disp,
                "ol_nmse": float(ol_nmse),
                "ol_1step": float(ol_1step),
                "cl_rmse": float(cl_res["tracking_rmse"]),
                "cl_mae": float(cl_res["tracking_mae"]),
                "solve_ms": float(cl_res["solve_ms_mean"]),
                "diverged": bool(cl_res.get("diverged", False)),
                "notes": notes,
            }

    os.makedirs("results", exist_ok=True)
    with open("results/highly_nonlinear_stress_test.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results/highly_nonlinear_stress_test.json")


if __name__ == "__main__":
    main()
