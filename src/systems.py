"""Nonlinear dynamical system benchmarks for Koopman-DeePC automatic lifting.

Covers six distinct dynamical regimes:
1. ExactFiniteKoopman: Brunton-Williams-style controlled system with an exact
   finite-dimensional Koopman linear embedding (n* = 4, p* = 2). Used to verify
   Theorem 1 (exact minimal subspace recovery & zero-error termination).
2. ForcedDuffing: Bistable double-well forced Duffing oscillator (cubic
   nonlinearity, two stable equilibria + unstable saddle at origin).
3. VanDerPol: Controlled Van der Pol oscillator (self-sustained limit cycle,
   multiplicative nonlinear damping x_1^2 * x_2).
4. InvertedPendulum: Controlled damped pendulum (non-polynomial trigonometric
   nonlinearity sin(theta), large-angle operation with implicit cos(theta)*u
   higher-order Lie coupling).
5. BilinearDCMotor: Separately excited bilinear DC motor / bilinear CSTR-class
   control-affine system where control input enters multiplicatively with state
   (g(x) u), testing the 4-way nonlinearity certificate & Auto-Bilinear DeePC.
6. PartialObsDuffing: Partially observed noisy Duffing oscillator where ONLY
   position y_t = q_t + v_t is measured (velocity is hidden), testing
   delay-anchor behavioral lifting for output-feedback DeePC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import numpy as np


@dataclass
class TrajectoryDataset:
    """Collection of input-output trajectories from a dynamical system."""

    us: List[np.ndarray]  # each shape (T, m)
    ys: List[np.ndarray]  # each shape (T, n_y)
    xs: Optional[List[np.ndarray]] = None  # true states if available
    n_discarded: int = 0  # trajectories rejected by ||x_t||_inf >= max_state_bound


class NonlinearSystem:
    """Base class for discrete-time (or RK4-discretized) controlled systems."""

    name: str
    n_x: int
    n_y: int
    m: int
    dt: float
    u_min: np.ndarray
    u_max: np.ndarray
    x_init_low: np.ndarray
    x_init_high: np.ndarray

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def observe(self, x: np.ndarray) -> np.ndarray:
        return x.copy()

    def simulate(
        self,
        x0: np.ndarray,
        u_seq: np.ndarray,
        noise_std: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate system for T steps.

        u_seq has shape (T, m). Returns (xs, ys) of shapes (T + 1, n_x) and (T + 1, n_y).
        Notice: for convenience in building aligned (u_t, y_t) pairs of length T,
        generate_dataset stores u_t for t=0..T-1 and y_t for t=0..T-1 (or T+1).
        """
        T = u_seq.shape[0]
        xs = np.zeros((T + 1, self.n_x), dtype=np.float64)
        ys = np.zeros((T + 1, self.n_y), dtype=np.float64)
        xs[0] = np.asarray(x0, dtype=np.float64)
        ys[0] = self.observe(xs[0])
        for t in range(T):
            xs[t + 1] = self.step(xs[t], u_seq[t])
            ys[t + 1] = self.observe(xs[t + 1])
        if noise_std > 0.0:
            if rng is None:
                rng = np.random.default_rng(0)
            ys = ys + rng.normal(0.0, noise_std, size=ys.shape)
        return xs, ys

    def generate_prbs_multisine_input(
        self,
        T: int,
        rng: np.random.Generator,
        amp_scale: float = 0.85,
    ) -> np.ndarray:
        """Persistently exciting mixed multisine + piecewise-constant + white input."""
        u = np.zeros((T, self.m), dtype=np.float64)
        half_range = 0.5 * (self.u_max - self.u_min) * amp_scale
        mid = 0.5 * (self.u_max + self.u_min)
        t_grid = np.arange(T, dtype=np.float64)

        for j in range(self.m):
            mode = rng.integers(0, 3)
            if mode == 0:
                # Random multisine (rich frequency content)
                n_freqs = 12
                freqs = rng.uniform(0.02, 0.45, size=n_freqs)
                phases = rng.uniform(0, 2 * np.pi, size=n_freqs)
                amps = rng.uniform(0.3, 1.0, size=n_freqs)
                sig = sum(
                    a * np.sin(2 * np.pi * f * t_grid + ph)
                    for a, f, ph in zip(amps, freqs, phases)
                )
                sig = sig / (np.max(np.abs(sig)) + 1e-12)
                sig = 0.75 * sig + 0.25 * rng.uniform(-1.0, 1.0, size=T)
            elif mode == 1:
                # Piecewise-constant random steps + jitter (excites steady & transient)
                sig = np.zeros(T)
                idx = 0
                while idx < T:
                    hold = int(rng.integers(2, 10))
                    val = rng.uniform(-1.0, 1.0)
                    sig[idx : min(T, idx + hold)] = val
                    idx += hold
                sig = 0.8 * sig + 0.2 * rng.normal(0.0, 0.35, size=T)
            else:
                # Filtered random signal (sweeps amplitude smoothly)
                raw = rng.uniform(-1.0, 1.0, size=T)
                sig = np.zeros(T)
                alpha = rng.uniform(0.35, 0.8)
                for k in range(T):
                    sig[k] = raw[k] if k == 0 else alpha * sig[k - 1] + (1 - alpha) * raw[k]
                sig = sig / (np.max(np.abs(sig)) + 1e-12)
                sig = 0.7 * sig + 0.3 * rng.uniform(-1.0, 1.0, size=T)

            u[:, j] = np.clip(mid[j] + half_range[j] * sig, self.u_min[j], self.u_max[j])
        return u

    def generate_dataset(
        self,
        n_traj: int,
        T: int,
        noise_std: float = 0.0,
        seed: int = 0,
        amp_scale: float = 0.85,
        max_state_bound: float = 25.0,
    ) -> TrajectoryDataset:
        """Generate n_traj persistently exciting bounded trajectories.

        Uses decoupled RNG streams for latent dynamics (seed) and additive sensor
        noise (seed + 1_000_003) so latent trajectories (xs, us) remain identical
        when varying measurement noise_std across a sweep.
        """
        rng = np.random.default_rng(seed)
        rng_noise = np.random.default_rng(seed + 1_000_003)
        us, ys, xs = [], [], []
        attempts = 0
        while len(us) < n_traj:
            attempts += 1
            if attempts > n_traj * 25:
                raise RuntimeError(f"Too many diverging trajectories for {self.name}")
            x0 = rng.uniform(self.x_init_low, self.x_init_high)
            u_seq = self.generate_prbs_multisine_input(T, rng, amp_scale=amp_scale)
            x_seq, y_clean = self.simulate(x0, u_seq, noise_std=0.0)
            if np.all(np.isfinite(x_seq)) and np.max(np.abs(x_seq)) < max_state_bound:
                z_noise = rng_noise.normal(0.0, 1.0, size=y_clean.shape)
                y_seq = y_clean + noise_std * z_noise if noise_std > 0.0 else y_clean
                us.append(u_seq)
                ys.append(y_seq)
                xs.append(x_seq)
        return TrajectoryDataset(us=us, ys=ys, xs=xs, n_discarded=int(attempts - len(us)))

    def default_reference(self, n_steps: int) -> np.ndarray:
        """Default challenging closed-loop tracking reference of shape (n_steps, n_y)."""
        raise NotImplementedError


def _rk4_step(
    ode: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    u: np.ndarray,
    dt: float,
    substeps: int = 2,
) -> np.ndarray:
    h = dt / substeps
    xk = x.copy()
    for _ in range(substeps):
        k1 = ode(xk, u)
        k2 = ode(xk + 0.5 * h * k1, u)
        k3 = ode(xk + 0.5 * h * k2, u)
        k4 = ode(xk + h * k3, u)
        xk = xk + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return xk


class ExactFiniteKoopman(NonlinearSystem):
    """Controlled nonlinear system with an EXACT 4D Koopman linear embedding.

    Dynamics (true state x = [x1, x2]):
        x1_{t+1} = mu * x1_t
        x2_{t+1} = lam * x2_t + c2 * x1_t^2 + c3 * x1_t^3 + b * u_t

    With lifting z_t = [x1_t, x2_t, x1_t^2, x1_t^3]^T (exact minimal lifting
    dimension p* = 2, total Koopman order n* = 4):
        z_{t+1} = [[mu, 0, 0, 0],
                   [0, lam, c2, c3],
                   [0, 0, mu^2, 0],
                   [0, 0, 0, mu^3]] z_t + [0, b, 0, 0]^T u_t

    This system is nonlinear in x (quadratic + cubic coupling), yet admits an
    EXACT finite-dimensional Koopman linear representation with p* = 2.
    """

    def __init__(self, mu: float = 0.92, lam: float = 0.80, c2: float = -0.65, c3: float = 0.45, b: float = 0.5):
        self.name = "ExactFiniteKoopman"
        self.n_x = 2
        self.n_y = 2
        self.m = 1
        self.dt = 0.1
        self.mu = mu
        self.lam = lam
        self.c2 = c2
        self.c3 = c3
        self.b = b
        self.u_min = np.array([-3.0])
        self.u_max = np.array([3.0])
        self.x_init_low = np.array([-1.6, -1.5])
        self.x_init_high = np.array([1.6, 1.5])

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x1, x2 = x[0], x[1]
        x1_next = self.mu * x1
        x2_next = self.lam * x2 + self.c2 * (x1 ** 2) + self.c3 * (x1 ** 3) + self.b * u[0]
        return np.array([x1_next, x2_next], dtype=np.float64)

    def default_reference(self, n_steps: int) -> np.ndarray:
        t = np.arange(n_steps, dtype=np.float64)
        ref = np.zeros((n_steps, 2), dtype=np.float64)
        # x1 is autonomous; track x2 to a time-varying step/sine reference
        ref[:, 0] = 0.0
        ref[:, 1] = 0.8 * np.sign(np.sin(2 * np.pi * t / 40.0)) + 0.3 * np.sin(2 * np.pi * t / 25.0)
        return ref


class ForcedDuffing(NonlinearSystem):
    """Controlled double-well Duffing oscillator (bistable, cubic nonlinearity).

    Continuous dynamics:
        q_dot = v
        v_dot = -delta * v - alpha * q - beta * q^3 + u

    With alpha = -1.0, beta = 1.0, delta = 0.3: two stable wells at q = +/-1 and
    an unstable saddle equilibrium at q = 0. Linearization around 0 fails badly
    across the wells.
    """

    def __init__(self, dt: float = 0.08, delta: float = 0.3, alpha: float = -1.0, beta: float = 1.0):
        self.name = "ForcedDuffing"
        self.n_x = 2
        self.n_y = 2
        self.m = 1
        self.dt = dt
        self.delta = delta
        self.alpha = alpha
        self.beta = beta
        self.u_min = np.array([-4.0])
        self.u_max = np.array([4.0])
        self.x_init_low = np.array([-1.6, -1.6])
        self.x_init_high = np.array([1.6, 1.6])

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        q, v = x[0], x[1]
        return np.array([v, -self.delta * v - self.alpha * q - self.beta * (q ** 3) + u[0]], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        t = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 2), dtype=np.float64)
        # Transition between the two potential wells and stabilize at the unstable saddle!
        q_ref = np.where(t < 2.4, 1.0, np.where(t < 4.8, -1.0, 0.0))
        ref[:, 0] = q_ref
        ref[:, 1] = 0.0
        return ref


class VanDerPol(NonlinearSystem):
    """Controlled Van der Pol oscillator (self-sustained limit cycle).

    Continuous dynamics:
        x1_dot = x2
        x2_dot = mu * (1 - x1^2) * x2 - x1 + u

    Strong multiplicative state nonlinearity x1^2 * x2; unstable origin with a
    global limit cycle when uncontrolled.
    """

    def __init__(self, dt: float = 0.08, mu: float = 1.5):
        self.name = "VanDerPol"
        self.n_x = 2
        self.n_y = 2
        self.m = 1
        self.dt = dt
        self.mu = mu
        self.u_min = np.array([-4.0])
        self.u_max = np.array([4.0])
        self.x_init_low = np.array([-1.8, -1.8])
        self.x_init_high = np.array([1.8, 1.8])

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x1, x2 = x[0], x[1]
        return np.array([x2, self.mu * (1.0 - x1 ** 2) * x2 - x1 + u[0]], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        t = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 2), dtype=np.float64)
        # Stabilize to origin first, then track a smooth setpoint inside/outside limit cycle
        ref[:, 0] = np.where(t < 2.5, 0.0, 1.1 * np.sin(0.9 * (t - 2.5)))
        ref[:, 1] = np.where(t < 2.5, 0.0, 1.1 * 0.9 * np.cos(0.9 * (t - 2.5)))
        return ref


class InvertedPendulum(NonlinearSystem):
    """Controlled nonlinear damped pendulum (non-polynomial trigonometric).

    Continuous dynamics (theta = 0 is upright unstable equilibrium):
        theta_dot = omega
        omega_dot = (g / l) * sin(theta) - b * omega + u

    Operating across large angles theta in [-2.2, 2.2] rad where sin(theta)
    deviates drastically from theta (even reversing sign of slope beyond pi/2!).
    """

    def __init__(self, dt: float = 0.06, g_over_l: float = 6.0, damping: float = 0.25):
        self.name = "InvertedPendulum"
        self.n_x = 2
        self.n_y = 2
        self.m = 1
        self.dt = dt
        self.g_over_l = g_over_l
        self.damping = damping
        self.u_min = np.array([-8.0])
        self.u_max = np.array([8.0])
        self.x_init_low = np.array([-2.0, -2.0])
        self.x_init_high = np.array([2.0, 2.0])

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        th, om = x[0], x[1]
        return np.array([om, self.g_over_l * np.sin(th) - self.damping * om + u[0]], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        t = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 2), dtype=np.float64)
        # Swing & track large angles including upright unstable equilibrium (0) and 1.2 rad!
        ref[:, 0] = np.where(t < 1.8, 0.0, np.where(t < 3.6, 1.2, -1.0))
        ref[:, 1] = 0.0
        return ref


class BilinearDCMotor(NonlinearSystem):
    """Bilinear control-affine nonlinear system (DC motor / CSTR-class dynamics).

    Continuous dynamics (x1 = field/concentration-like state, x2 = speed/temp):
        x1_dot = -1.2 * x1 + 0.5 * x2 - 0.8 * x1 * u + 0.6 * u
        x2_dot = -0.9 * x2 - 0.5 * x1^2 + (1.0 + 0.9 * x1) * u

    Crucial feature: strong BILINEAR state-input coupling x1 * u (in BOTH states!)
    PLUS quadratic state nonlinearity x1^2. Pure state lifting CANNOT eliminate
    the x1 * u coupling; our 4-way nonlinearity certificate detects high rho_bil
    and automatically activates Bilinear Convex-QP Lifted DeePC!
    """

    def __init__(self, dt: float = 0.08):
        self.name = "BilinearDCMotor"
        self.n_x = 2
        self.n_y = 2
        self.m = 1
        self.dt = dt
        self.u_min = np.array([-2.5])
        self.u_max = np.array([2.5])
        self.x_init_low = np.array([-1.2, -1.2])
        self.x_init_high = np.array([1.2, 1.2])

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x1, x2 = x[0], x[1]
        u0 = u[0]
        dx1 = -1.2 * x1 + 0.5 * x2 - 0.8 * x1 * u0 + 0.6 * u0
        dx2 = -0.9 * x2 - 0.5 * (x1 ** 2) + (1.0 + 0.9 * x1) * u0
        return np.array([dx1, dx2], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        t = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 2), dtype=np.float64)
        # Track x2 across both positive and negative regimes where (1 + 0.9 x1) varies hugely
        ref[:, 0] = 0.0
        ref[:, 1] = np.where(t < 2.4, 0.9, -0.8)
        return ref


class PartialObsDuffing(ForcedDuffing):
    """Partially observed noisy Duffing oscillator: ONLY position y_t = q_t is measured!

    Velocity v_t is completely unmeasured. Tests delay-anchor behavioral lifting
    (tau_d = T_ini > 1) directly on input-output measurements!
    """

    def __init__(self, dt: float = 0.08, delta: float = 0.3, alpha: float = -1.0, beta: float = 1.0):
        super().__init__(dt=dt, delta=delta, alpha=alpha, beta=beta)
        self.name = "PartialObsDuffing"
        self.n_y = 1

    def observe(self, x: np.ndarray) -> np.ndarray:
        return np.array([x[0]], dtype=np.float64)

    def default_reference(self, n_steps: int) -> np.ndarray:
        full_ref = super().default_reference(n_steps)
        return full_ref[:, :1]


class TwoLinkManipulator(NonlinearSystem):
    """4-state, 2-input coupled vertical robotic manipulator (n_x = 4, n_y = 4, m = 2).

    State x = [q_1, q_2, dq_1, dq_2]^T:
      q_1, q_2   : shoulder and elbow joint angles from upright vertical (rad)
      dq_1, dq_2 : shoulder and elbow angular velocities (rad/s)

    MIMO Control u = [tau_1, tau_2]^T:
      tau_1, tau_2 : independent shoulder and elbow actuator torques (N*m)

    Continuous dynamics (q_1 = q_2 = 0 is the doubly-unstable upright equilibrium):
      q_1_dot  = dq_1
      q_2_dot  = dq_2
      dq_1_dot = g_1 * sin(q_1) - k_c * sin(q_1 - q_2) - b_1 * dq_1 + u_1
      dq_2_dot = g_2 * sin(q_2) + k_c * sin(q_1 - q_2) - b_2 * dq_2 + u_2

    Exhibits coupled multi-input multi-output (MIMO) non-polynomial gravity and
    inter-link reaction torques sin(q_1), sin(q_2), and sin(q_1 - q_2) across
    large swings [-2.2, +2.2] rad where sin(.) reverses slope beyond +/-pi/2.
    """

    def __init__(
        self,
        dt: float = 0.06,
        g1: float = 5.5,
        g2: float = 4.5,
        kc: float = 1.2,
        b1: float = 0.30,
        b2: float = 0.25,
    ):
        self.name = "TwoLinkManipulator"
        self.n_x = 4
        self.n_y = 4
        self.m = 2
        self.dt = dt
        self.g1 = g1
        self.g2 = g2
        self.kc = kc
        self.b1 = b1
        self.b2 = b2
        self.u_min = np.array([-7.0, -7.0], dtype=np.float64)
        self.u_max = np.array([7.0, 7.0], dtype=np.float64)
        self.x_init_low = np.array([-1.8, -1.8, -1.8, -1.8], dtype=np.float64)
        self.x_init_high = np.array([1.8, 1.8, 1.8, 1.8], dtype=np.float64)

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        q1, q2, dq1, dq2 = x
        coup = self.kc * np.sin(q1 - q2)
        ddq1 = self.g1 * np.sin(q1) - coup - self.b1 * dq1 + u[0]
        ddq2 = self.g2 * np.sin(q2) + coup - self.b2 * dq2 + u[1]
        return np.array([dq1, dq2, ddq1, ddq2], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        t = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 4), dtype=np.float64)
        # Multi-posture MIMO mission: upright stabilization -> opposing large-angle postures
        ref[:, 0] = np.where(t < 1.8, 0.0, np.where(t < 3.6, 1.1, -0.9))
        ref[:, 1] = np.where(t < 1.8, 0.0, np.where(t < 3.6, -1.0, 1.1))
        return ref


class ControlledLorenz(NonlinearSystem):
    """3-state, 2-input chaotic Lorenz strange attractor (sigma=10, rho=28, beta=8/3).

    Scaled coordinates x = [X/10, Y/10, (Z - 25)/10]^T so states remain O(1):
      dx_1/dt = 10 * (x_2 - x_1) + u_1
      dx_2/dt = 3 * x_1 - x_2 - 10 * x_1 * x_3 + u_2
      dx_3/dt = 10 * x_1 * x_2 - (8/3) * (x_3 + 2.5)

    Uncontrolled trajectories exhibit deterministic chaos (positive maximal Lyapunov
    exponent ~0.91, continuous Koopman spectrum) and switch erratically between
    unstable spiral lobe equilibria (+/-sqrt(72)/10, +/-sqrt(72)/10, 0.2).
    """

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
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        tau = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 3), dtype=np.float64)
        w = np.sqrt(72.0) / 10.0  # 0.848528
        ref[:, 0] = np.where(tau < 1.125, -w, +w)
        ref[:, 1] = np.where(tau < 1.125, -w, +w)
        ref[:, 2] = 0.20
        return ref


class RunawayArrheniusCSTR(NonlinearSystem):
    """Non-isothermal exothermic CSTR with exponential Arrhenius thermal runaway
    and sign-reversing bilinear jacket heat transfer -(x_2 - x_{2,j}) * u.

    Dimensionless state x = [x_1, x_2]^T (x_1: reactant conversion, x_2: temperature):
      r(x)    = Da * (1 - x_1) * exp(x_2 / (1 + x_2 / gamma_T))
      dx_1/dt = -x_1 + r(x)
      dx_2/dt = -(1 + beta_c) * x_2 + B_heat * r(x) - (x_2 - x_{2,j}) * u

    Exhibits severe exponential reaction-rate sensitivity (>45x across operating domain),
    an open-loop unstable thermal-runaway saddle equilibrium, and control-gain sign
    reversal across the jacket temperature x_{2,j} = 1.8.
    """

    def __init__(
        self,
        dt: float = 0.06,
        Da: float = 0.078,
        B_heat: float = 10.5,
        gamma_T: float = 20.0,
        beta_c: float = 0.35,
        x2_jacket: float = 1.80,
    ):
        self.name = "RunawayArrheniusCSTR"
        self.n_x = 2
        self.n_y = 2
        self.m = 1
        self.dt = dt
        self.Da = Da
        self.B_heat = B_heat
        self.gamma_T = gamma_T
        self.beta_c = beta_c
        self.x2_jacket = x2_jacket
        self.u_min = np.array([-2.2], dtype=np.float64)
        self.u_max = np.array([2.2], dtype=np.float64)
        self.x_init_low = np.array([0.05, 0.40], dtype=np.float64)
        self.x_init_high = np.array([0.92, 4.40], dtype=np.float64)

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x1 = np.clip(x[0], -0.2, 1.2)
        x2 = np.clip(x[1], -1.0, 7.5)
        u0 = u[0]
        rate = self.Da * (1.0 - x1) * np.exp(x2 / (1.0 + x2 / self.gamma_T))
        dx1 = -x1 + rate
        dx2 = -(1.0 + self.beta_c) * x2 + self.B_heat * rate - (x2 - self.x2_jacket) * u0
        return np.array([dx1, dx2], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        tau = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 2), dtype=np.float64)
        ref[:, 1] = np.where(tau < 2.0, 2.85, np.where(tau < 4.0, 3.60, 2.25))
        return ref


class CartPole(NonlinearSystem):
    """Held-out rigid-body Cart-Pole mechanical benchmark with configuration-dependent
    inertia M + m * sin^2(theta) and genuine centrifugal coupling m * l * omega^2 * sin(theta).

    State x = [p, v, theta, omega]^T (theta = 0 is upright unstable equilibrium):
      denom = M + m * sin^2(theta)
      ddp     = (u + m * l * omega^2 * sin(theta) - m * g * sin(theta) * cos(theta) - b_c * v) / denom
      ddtheta = ( (M + m) * g * sin(theta) - cos(theta) * (u + m * l * omega^2 * sin(theta) - b_c * v)
                  - b_p * omega * (M + m) / (m * l) ) / (l * denom)

    Never used during WKSL architecture or hyperparameter design (zero-shot held-out plant).
    """

    def __init__(
        self,
        dt: float = 0.04,
        M: float = 1.0,
        m_pole: float = 0.25,
        length: float = 0.5,
        g: float = 9.81,
        b_c: float = 0.15,
        b_p: float = 0.05,
    ):
        self.name = "CartPole"
        self.n_x = 4
        self.n_y = 4
        self.m = 1
        self.dt = dt
        self.M = M
        self.m_pole = m_pole
        self.length = length
        self.g = g
        self.b_c = b_c
        self.b_p = b_p
        self.u_min = np.array([-15.0], dtype=np.float64)
        self.u_max = np.array([15.0], dtype=np.float64)
        self.x_init_low = np.array([-0.8, -0.8, -0.45, -0.8], dtype=np.float64)
        self.x_init_high = np.array([0.8, 0.8, 0.45, 0.8], dtype=np.float64)

    def _ode(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        p, v, th, om = x
        s = np.sin(th)
        c = np.cos(th)
        u0 = float(u[0])
        M, mp, l, g = self.M, self.m_pole, self.length, self.g
        denom = M + mp * (s * s)
        f_eff = u0 + mp * l * (om * om) * s - self.b_c * v
        ddp = (f_eff - mp * g * s * c) / denom
        ddth = ((M + mp) * g * s - c * f_eff - (M + mp) * self.b_p * om / (mp * l)) / (l * denom)
        return np.array([v, ddp, om, ddth], dtype=np.float64)

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return _rk4_step(self._ode, x, u, self.dt, substeps=2)

    def default_reference(self, n_steps: int) -> np.ndarray:
        tau = np.arange(n_steps, dtype=np.float64) * self.dt
        ref = np.zeros((n_steps, 4), dtype=np.float64)
        # Track cart position steps while stabilizing pole upright (theta = 0)
        ref[:, 0] = np.where(tau < 1.2, 0.45, np.where(tau < 2.4, -0.45, 0.0))
        return ref
