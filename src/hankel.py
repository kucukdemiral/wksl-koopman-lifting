"""Leak-free trajectory mosaic-Hankel construction for strictly causal DeePC.

Convention (strictly proper system x_{t+1} = f(x_t, u_t), y_t = h(x_t)):
At decision time t, given past horizon T_ini >= 1 and future horizon T_f >= 1:
  - Past outputs (known, ending at y_t):      y_{t - T_ini + 1}, ..., y_t        (length T_ini)
  - Past inputs (known, strictly before u_t): u_{t - T_ini + 1}, ..., u_{t - 1}  (length T_ini - 1)
  - Future inputs (decision vars):            u_t, ..., u_{t + T_f - 1}          (length T_f)
  - Future outputs (predicted):               y_{t + 1}, ..., y_{t + T_f}        (length T_f)

Strict Causality:
  Future output y_{t + k} (for k = 1, ..., T_f) depends ONLY on
  (u_ini, z_ini, u_t, ..., u_{t + k - 1}), NEVER on u_{t + k}, ..., u_{t + T_f - 1}!

Delay-Anchor Lifting (for partial observation, tau_d >= 1):
  Each lifted coordinate z_t = [y_t; phi(s_t)] uses anchor
      s_t = col(y_{t - tau_d + 1}, ..., y_t) in R^{tau_d * n_y}.
  When tau_d = 1 (full-state default), s_t = y_t (instantaneous state lifting).
  When tau_d > 1 (partially observed systems), s_t automatically captures
  delayed states / finite-difference velocities without full-state sensors!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import numpy as np

from .systems import TrajectoryDataset


@dataclass
class BehavioralWindows:
    """Strictly causal mosaic-Hankel window arrays extracted from trajectories.

    All column indices j = 0..N-1 correspond to valid windows across trajectories.
    """

    U_p: np.ndarray        # ((T_ini - 1) * m, N)
    Y_p: np.ndarray        # (T_ini * n_y, N)
    U_f: np.ndarray        # (T_f * m, N)
    Y_f: np.ndarray        # (T_f * n_y, N)
    S_p: np.ndarray        # (T_ini, N, tau_d * n_y) anchors for every past step
    S_f: np.ndarray        # (T_f, N, tau_d * n_y)   anchors for every future step
    Y_anchor: np.ndarray   # (n_y, N) current output y_t (last step of Y_p)
    S_anchor: np.ndarray   # (tau_d * n_y, N) current anchor s_t (last step of S_p)
    U_curr: np.ndarray     # (m, N) current input u_t (first step of U_f)
    T_ini: int
    T_f: int
    tau_d: int
    m: int
    n_y: int

    @property
    def N(self) -> int:
        return self.Y_f.shape[1]


def build_delay_anchors(y_seq: np.ndarray, tau_d: int) -> np.ndarray:
    """Given y_seq of shape (T+1, n_y), return S of shape (T+1, tau_d * n_y).

    For t >= tau_d - 1: S[t] = concat(y[t - tau_d + 1], ..., y[t]).
    For t < tau_d - 1: padded with y[0] (never used in valid windows).
    """
    T1, n_y = y_seq.shape
    if tau_d == 1:
        return y_seq.copy()
    S = np.zeros((T1, tau_d * n_y), dtype=np.float64)
    for t in range(T1):
        chunks = []
        for d in range(tau_d - 1, -1, -1):
            idx = max(0, t - d)
            chunks.append(y_seq[idx])
        S[t] = np.concatenate(chunks, axis=0)
    return S


def extract_behavioral_windows(
    dataset: TrajectoryDataset,
    T_ini: int,
    T_f: int,
    tau_d: int = 1,
    stride: int = 1,
    min_t_start: Optional[int] = None,
) -> BehavioralWindows:
    """Extract all valid strictly-causal mosaic-Hankel windows from a dataset.

    When min_t_start is specified (>= T_ini + tau_d - 2), all methods extract
    windows anchored at the exact same forecast origins t >= min_t_start.
    """
    assert T_ini >= 1 and T_f >= 1 and tau_d >= 1
    m = dataset.us[0].shape[1]
    n_y = dataset.ys[0].shape[1]

    U_p_cols: List[np.ndarray] = []
    Y_p_cols: List[np.ndarray] = []
    U_f_cols: List[np.ndarray] = []
    Y_f_cols: List[np.ndarray] = []
    S_p_cols: List[np.ndarray] = []
    S_f_cols: List[np.ndarray] = []

    # Valid current time index t must satisfy:
    # - earliest anchor needed is at (t - T_ini + 1) - (tau_d - 1) >= 0  =>  t >= T_ini + tau_d - 2
    # - latest future output needed is y_{t + T_f} <= T  =>  t <= T - T_f
    t_start = T_ini + tau_d - 2
    if min_t_start is not None:
        if min_t_start < t_start:
            raise ValueError(f"min_t_start={min_t_start} < required t_start={t_start}")
        t_start = min_t_start

    for u_seq, y_seq in zip(dataset.us, dataset.ys):
        T = u_seq.shape[0]
        assert y_seq.shape[0] == T + 1, "Expected y_seq length T+1 for u_seq length T"
        S_seq = build_delay_anchors(y_seq, tau_d)
        t_end = T - T_f  # inclusive

        for t in range(t_start, t_end + 1, stride):
            if T_ini > 1:
                u_p = u_seq[t - T_ini + 1 : t].reshape(-1)
            else:
                u_p = np.zeros((0,), dtype=np.float64)
            y_p = y_seq[t - T_ini + 1 : t + 1].reshape(-1)
            u_f = u_seq[t : t + T_f].reshape(-1)
            y_f = y_seq[t + 1 : t + T_f + 1].reshape(-1)

            s_p = S_seq[t - T_ini + 1 : t + 1]  # (T_ini, tau_d * n_y)
            s_f = S_seq[t + 1 : t + T_f + 1]    # (T_f, tau_d * n_y)

            U_p_cols.append(u_p)
            Y_p_cols.append(y_p)
            U_f_cols.append(u_f)
            Y_f_cols.append(y_f)
            S_p_cols.append(s_p)
            S_f_cols.append(s_f)

    if not Y_f_cols:
        raise ValueError(
            f"No valid windows extracted (T_ini={T_ini}, T_f={T_f}, tau_d={tau_d})."
        )

    N = len(Y_f_cols)
    U_p = np.column_stack(U_p_cols) if T_ini > 1 else np.zeros((0, N), dtype=np.float64)
    Y_p = np.column_stack(Y_p_cols)
    U_f = np.column_stack(U_f_cols)
    Y_f = np.column_stack(Y_f_cols)
    S_p = np.stack(S_p_cols, axis=1)  # (T_ini, N, tau_d * n_y)
    S_f = np.stack(S_f_cols, axis=1)  # (T_f, N, tau_d * n_y)

    Y_anchor = Y_p[(T_ini - 1) * n_y : T_ini * n_y, :]
    S_anchor = S_p[-1].T  # (tau_d * n_y, N)
    U_curr = U_f[:m, :]

    return BehavioralWindows(
        U_p=U_p,
        Y_p=Y_p,
        U_f=U_f,
        Y_f=Y_f,
        S_p=S_p,
        S_f=S_f,
        Y_anchor=Y_anchor,
        S_anchor=S_anchor,
        U_curr=U_curr,
        T_ini=T_ini,
        T_f=T_f,
        tau_d=tau_d,
        m=m,
        n_y=n_y,
    )


def split_dataset_trajectories(
    dataset: TrajectoryDataset,
    val_fraction: float = 0.25,
    seed: int = 42,
    stratify: bool = True,
) -> Tuple[TrajectoryDataset, TrajectoryDataset]:
    """Leak-free trajectory-level train/val split (ZERO Hankel window overlap).

    When stratify=True and val_fraction == 0.5 (symmetric 2-fold CV), interleaves
    trajectories sorted by their initial state projection so both folds cover the
    full operating domain evenly (purely using offline data).
    """
    n_traj = len(dataset.us)
    if n_traj >= 2:
        if stratify and n_traj >= 4 and 0.15 <= val_fraction <= 0.55:
            # Sort trajectories by first principal score of mean output to balance coverage
            means = np.array([np.mean(y, axis=0) for y in dataset.ys])  # (n_traj, n_y)
            means_c = means - np.mean(means, axis=0, keepdims=True)
            _, _, Vt = np.linalg.svd(means_c, full_matrices=False)
            scores = means_c @ Vt[0]
            order = np.argsort(scores)
            stride_s = max(2, int(round(1.0 / max(val_fraction, 1e-6))))
            val_idx = order[1::stride_s]
            if len(val_idx) == 0:
                val_idx = order[-1:]
            val_set = set(int(i) for i in val_idx)
            tr_idx = np.array([i for i in order if int(i) not in val_set], dtype=int)
        else:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(n_traj)
            n_val = max(1, int(round(n_traj * val_fraction)))
            n_val = min(n_val, n_traj - 1)
            val_idx = idx[:n_val]
            tr_idx = idx[n_val:]
        tr = TrajectoryDataset(
            us=[dataset.us[i] for i in tr_idx],
            ys=[dataset.ys[i] for i in tr_idx],
            xs=[dataset.xs[i] for i in tr_idx] if dataset.xs is not None else None,
        )
        va = TrajectoryDataset(
            us=[dataset.us[i] for i in val_idx],
            ys=[dataset.ys[i] for i in val_idx],
            xs=[dataset.xs[i] for i in val_idx] if dataset.xs is not None else None,
        )
        return tr, va
    else:
        # Single long trajectory: split with clean temporal guard gap
        u0, y0 = dataset.us[0], dataset.ys[0]
        T = u0.shape[0]
        cut = int(round(T * (1.0 - val_fraction)))
        gap = min(20, max(5, T // 20))
        tr = TrajectoryDataset(us=[u0[: cut - gap]], ys=[y0[: cut - gap + 1]])
        va = TrajectoryDataset(us=[u0[cut:]], ys=[y0[cut:]])
        return tr, va


def build_past_lifted_block(
    windows: BehavioralWindows,
    lift_fn: Optional[Callable[[np.ndarray], np.ndarray]],
) -> np.ndarray:
    """Evaluate lift_fn strictly on past/current anchors S_p (up to step t).

    Never accesses future windows S_f or Y_f.
    Returns Z_p of shape (T_ini * (n_y + p), N).
    """
    N = windows.Y_p.shape[1]
    T_ini, n_y = windows.T_ini, windows.n_y
    if lift_fn is None:
        return windows.Y_p.copy()
    S_p_flat = windows.S_p.reshape(T_ini * N, -1)
    P_p_flat = lift_fn(S_p_flat)
    p = P_p_flat.shape[1]
    if p == 0:
        return windows.Y_p.copy()
    P_p_3d = P_p_flat.reshape(T_ini, N, p)
    Y_p_3d = windows.Y_p.reshape(T_ini, n_y, N).transpose(0, 2, 1)
    Z_p_3d = np.concatenate([Y_p_3d, P_p_3d], axis=2)
    return Z_p_3d.transpose(0, 2, 1).reshape(T_ini * (n_y + p), N)


def build_lifted_blocks(
    windows: BehavioralWindows,
    lift_fn: Optional[Callable[[np.ndarray], np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate lift_fn on offline training past & future windows.

    lift_fn takes S of shape (K, d_s) and returns Phi of shape (K, p).
    Returns:
      Z_p: (T_ini * (n_y + p), N) interleaved by time step [y_0; phi_0; y_1; phi_1; ...]
      Z_f: (T_f * (n_y + p), N)   interleaved by time step
      Phi_p: (T_ini * p, N)
      Phi_f: (T_f * p, N)
    """
    N = windows.N
    T_ini, T_f, n_y = windows.T_ini, windows.T_f, windows.n_y

    if lift_fn is None:
        return (
            windows.Y_p.copy(),
            windows.Y_f.copy(),
            np.zeros((0, N), dtype=np.float64),
            np.zeros((0, N), dtype=np.float64),
        )

    S_p_flat = windows.S_p.reshape(T_ini * N, -1)
    S_f_flat = windows.S_f.reshape(T_f * N, -1)
    P_p_flat = lift_fn(S_p_flat)
    P_f_flat = lift_fn(S_f_flat)
    p = P_p_flat.shape[1]

    if p == 0:
        return (
            windows.Y_p.copy(),
            windows.Y_f.copy(),
            np.zeros((0, N), dtype=np.float64),
            np.zeros((0, N), dtype=np.float64),
        )

    P_p_3d = P_p_flat.reshape(T_ini, N, p)
    P_f_3d = P_f_flat.reshape(T_f, N, p)

    Y_p_3d = windows.Y_p.reshape(T_ini, n_y, N).transpose(0, 2, 1)
    Y_f_3d = windows.Y_f.reshape(T_f, n_y, N).transpose(0, 2, 1)

    Z_p_3d = np.concatenate([Y_p_3d, P_p_3d], axis=2)
    Z_f_3d = np.concatenate([Y_f_3d, P_f_3d], axis=2)

    Z_p = Z_p_3d.transpose(0, 2, 1).reshape(T_ini * (n_y + p), N)
    Z_f = Z_f_3d.transpose(0, 2, 1).reshape(T_f * (n_y + p), N)
    Phi_p = P_p_3d.transpose(0, 2, 1).reshape(T_ini * p, N)
    Phi_f = P_f_3d.transpose(0, 2, 1).reshape(T_f * p, N)
    return Z_p, Z_f, Phi_p, Phi_f


def eval_bilinear_v_step(
    S_k: np.ndarray,
    U_k: np.ndarray,
    bil_fn: Optional[Callable[..., np.ndarray]],
) -> np.ndarray:
    """Evaluate lifted input channels for batch of K pairs: S_k (K, d_s), U_k (K, m) -> (K, m_eff)."""
    if bil_fn is None:
        return U_k
    if bool(getattr(bil_fn, "is_zoh_ulift", False)):
        ve = bil_fn(S_k, U_k)
        return np.concatenate([U_k, ve], axis=1)
    B = bil_fn(S_k)  # (K, p_bil)
    p_bil = B.shape[1]
    m = U_k.shape[1]
    prod = (B[:, :, None] * U_k[:, None, :]).reshape(S_k.shape[0], p_bil * m)
    return np.concatenate([U_k, prod], axis=1)


def eval_bilinear_v_step_and_jac(
    S_k: np.ndarray,
    U_k: np.ndarray,
    bil_fn: Optional[Callable[..., np.ndarray]],
    eps_fd: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate lifted input channels V_k and exact/FD Jacobians (dV_dS, dV_dU).

    Inputs:
      S_k: (K, d_s), U_k: (K, m)
    Returns:
      V_k:   (K, m_eff)
      dV_dS: (K, m_eff, d_s)
      dV_dU: (K, m_eff, m)
    """
    K, d_s = S_k.shape
    m = U_k.shape[1]

    if bil_fn is None:
        dU = np.zeros((K, m, m), dtype=np.float64)
        for j in range(m):
            dU[:, j, j] = 1.0
        return U_k.copy(), np.zeros((K, m, d_s), dtype=np.float64), dU

    if bool(getattr(bil_fn, "is_zoh_ulift", False)):
        vj_fn = getattr(bil_fn, "value_and_jac", None)
        if callable(vj_fn):
            ve, dve_dS, dve_dU = vj_fn(S_k, U_k)
        else:
            ve = bil_fn(S_k, U_k)
            p_ex = ve.shape[1]
            dve_dS = np.zeros((K, p_ex, d_s), dtype=np.float64)
            dve_dU = np.zeros((K, p_ex, m), dtype=np.float64)
            for j in range(d_s):
                sp_j = S_k.copy(); sp_j[:, j] += eps_fd
                sm_j = S_k.copy(); sm_j[:, j] -= eps_fd
                dve_dS[:, :, j] = (bil_fn(sp_j, U_k) - bil_fn(sm_j, U_k)) / (2.0 * eps_fd)
            for j in range(m):
                up_j = U_k.copy(); up_j[:, j] += eps_fd
                um_j = U_k.copy(); um_j[:, j] -= eps_fd
                dve_dU[:, :, j] = (bil_fn(S_k, up_j) - bil_fn(S_k, um_j)) / (2.0 * eps_fd)
        p_ex = ve.shape[1]
        m_eff = m + p_ex
        V_k = np.empty((K, m_eff), dtype=np.float64)
        V_k[:, :m] = U_k
        V_k[:, m:] = ve
        dV_dS = np.zeros((K, m_eff, d_s), dtype=np.float64)
        dV_dS[:, m:, :] = dve_dS
        dV_dU = np.zeros((K, m_eff, m), dtype=np.float64)
        for j in range(m):
            dV_dU[:, j, j] = 1.0
        dV_dU[:, m:, :] = dve_dU
        return V_k, dV_dS, dV_dU

    # Class A Kronecker channel: V_k = [U_k, (B(S_k) (x) U_k)]
    vj_fn = getattr(bil_fn, "value_and_jac", None)
    if callable(vj_fn):
        B, dB_dS = vj_fn(S_k)
    else:
        B = bil_fn(S_k)
        p_bil = B.shape[1]
        dB_dS = np.zeros((K, p_bil, d_s), dtype=np.float64)
        for j in range(d_s):
            sp_j = S_k.copy(); sp_j[:, j] += eps_fd
            sm_j = S_k.copy(); sm_j[:, j] -= eps_fd
            dB_dS[:, :, j] = (bil_fn(sp_j) - bil_fn(sm_j)) / (2.0 * eps_fd)

    p_bil = B.shape[1]
    m_eff = m + p_bil * m
    V_k = np.empty((K, m_eff), dtype=np.float64)
    V_k[:, :m] = U_k
    V_k[:, m:] = (B[:, :, None] * U_k[:, None, :]).reshape(K, p_bil * m)

    dV_dS = np.zeros((K, m_eff, d_s), dtype=np.float64)
    dV_dS[:, m:, :] = (dB_dS[:, :, None, :] * U_k[:, None, :, None]).reshape(K, p_bil * m, d_s)

    dV_dU = np.zeros((K, m_eff, m), dtype=np.float64)
    for j in range(m):
        dV_dU[:, j, j] = 1.0
    for r in range(p_bil):
        for j in range(m):
            dV_dU[:, m + r * m + j, j] = B[:, r]
    return V_k, dV_dS, dV_dU


def build_past_bilinear_inputs(
    windows: BehavioralWindows,
    bil_fn: Callable[..., np.ndarray],
) -> np.ndarray:
    """Construct past lifted input block V_p strictly from past states S_p[:T_ini-1] and U_p."""
    N = windows.Y_p.shape[1]
    T_ini, m = windows.T_ini, windows.m
    if T_ini <= 1:
        return np.zeros((0, N), dtype=np.float64)
    S_up = windows.S_p[: T_ini - 1].reshape((T_ini - 1) * N, -1)
    U_p_3d = windows.U_p.reshape(T_ini - 1, m, N).transpose(0, 2, 1)
    U_p_2d = U_p_3d.reshape((T_ini - 1) * N, m)
    V_p_2d = eval_bilinear_v_step(S_up, U_p_2d, bil_fn)
    m_eff = V_p_2d.shape[1]
    return V_p_2d.reshape(T_ini - 1, N, m_eff).transpose(0, 2, 1).reshape((T_ini - 1) * m_eff, N)


def build_offline_bilinear_inputs(
    windows: BehavioralWindows,
    bil_fn: Callable[..., np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct offline training past & future lifted input blocks (V_p, V_f) on recorded training data."""
    N = windows.N
    T_f, m = windows.T_f, windows.m
    V_p = build_past_bilinear_inputs(windows, bil_fn)
    S_uf = (
        np.concatenate([windows.S_p[-1:], windows.S_f[: T_f - 1]], axis=0)
        if T_f > 1
        else windows.S_p[-1:]
    ).reshape(T_f * N, -1)
    U_f_3d = windows.U_f.reshape(T_f, m, N).transpose(0, 2, 1)
    U_f_2d = U_f_3d.reshape(T_f * N, m)
    V_f_2d = eval_bilinear_v_step(S_uf, U_f_2d, bil_fn)
    m_eff = V_f_2d.shape[1]
    V_f = V_f_2d.reshape(T_f, N, m_eff).transpose(0, 2, 1).reshape(T_f * m_eff, N)
    return V_p, V_f


def causal_deepc_predict(
    win_tr: BehavioralWindows,
    win_eval: BehavioralWindows,
    Z_p_tr: Optional[np.ndarray] = None,
    Z_p_eval: Optional[np.ndarray] = None,
    mu: float = 1e-4,
    lift_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    bil_fn: Optional[Callable[..., np.ndarray]] = None,
    V_p_tr: Optional[np.ndarray] = None,
    V_f_tr: Optional[np.ndarray] = None,
    iterated_rollout: bool = False,
) -> np.ndarray:
    """Strictly-causal regularized behavioral DeePC multi-step predictor.

    Never accesses recorded future outputs (win_eval.Y_f or win_eval.S_f) on
    evaluation windows:
      - When bil_fn is None and iterated_rollout is False, predicts each step
        k = 1..T_f from measured past (U_p, Z_p) up to step t and U_{f, 1:k}.
      - When bil_fn is not None or iterated_rollout is True, rolls out step
        k = 1..T_f recursively via the causal 1-step operator P_1, composing
        lifted state/input maps solely from preceding predicted outputs.
    """
    N_tr = win_tr.N
    N_ev = win_eval.Y_p.shape[1]
    T_f = win_tr.T_f
    tau_d = win_eval.tau_d
    m = win_tr.m
    n_y = win_tr.n_y

    if Z_p_tr is None:
        Z_p_tr = build_past_lifted_block(win_tr, lift_fn)
    if Z_p_eval is None:
        Z_p_eval = build_past_lifted_block(win_eval, lift_fn)

    ones_tr = np.ones((1, N_tr), dtype=np.float64)
    ones_ev = np.ones((1, N_ev), dtype=np.float64)

    if bil_fn is None and not iterated_rollout:
        base_tr = np.vstack([ones_tr, win_tr.U_p, Z_p_tr])
        base_ev = np.vstack([ones_ev, win_eval.U_p, Z_p_eval])
        Y_pred = np.zeros((T_f * n_y, N_ev), dtype=np.float64)
        for k in range(1, T_f + 1):
            W_tr = np.vstack([base_tr, win_tr.U_f[: k * m]])
            W_ev = np.vstack([base_ev, win_eval.U_f[: k * m]])
            M = W_tr @ W_tr.T + mu * np.eye(W_tr.shape[0], dtype=np.float64)
            coeff = np.linalg.solve(M, W_ev)
            Y_k_tr = win_tr.Y_f[(k - 1) * n_y : k * n_y]
            Y_pred[(k - 1) * n_y : k * n_y] = (Y_k_tr @ W_tr.T) @ coeff
        return Y_pred

    # Iterated 1-step lifted Koopman rollout via causal 1-step ridge operator P_1
    if bil_fn is not None:
        if V_p_tr is None or V_f_tr is None:
            V_p_tr, V_f_tr = build_offline_bilinear_inputs(win_tr, bil_fn)
        V_p_cur = build_past_bilinear_inputs(win_eval, bil_fn)
    else:
        if V_p_tr is None:
            V_p_tr = win_tr.U_p
        if V_f_tr is None:
            V_f_tr = win_tr.U_f
        V_p_cur = win_eval.U_p.copy()
    Z_p_cur = Z_p_eval.copy()
    m_eff = V_f_tr.shape[0] // T_f
    T_ini = win_tr.T_ini
    n_z = Z_p_cur.shape[0] // T_ini

    W1_tr = np.vstack([ones_tr, V_p_tr, Z_p_tr, V_f_tr[:m_eff]])
    M1 = W1_tr @ W1_tr.T + mu * np.eye(W1_tr.shape[0], dtype=np.float64)
    P1 = np.linalg.solve(M1, W1_tr @ win_tr.Y_f[:n_y].T).T  # (n_y, q_1)

    S_cur = win_eval.S_anchor.T.copy()  # (N_ev, tau_d * n_y) measured up to step t
    Y_pred = np.zeros((T_f * n_y, N_ev), dtype=np.float64)

    for k in range(1, T_f + 1):
        U_k_ev = win_eval.U_f[(k - 1) * m : k * m].T  # (N_ev, m)
        V_k_ev = eval_bilinear_v_step(S_cur, U_k_ev, bil_fn).T  # (m_eff, N_ev)
        W1_ev = np.vstack([ones_ev, V_p_cur, Z_p_cur, V_k_ev])
        Y_hat_k = P1 @ W1_ev  # (n_y, N_ev)
        if not np.all(np.isfinite(Y_hat_k)) or np.max(np.abs(Y_hat_k)) > 1e6:
            Y_pred.fill(1e9)
            return Y_pred
        Y_pred[(k - 1) * n_y : k * n_y] = Y_hat_k

        if k < T_f:
            if tau_d == 1:
                S_cur = Y_hat_k.T
            else:
                S_cur = np.hstack([S_cur[:, n_y:], Y_hat_k.T])
            if lift_fn is not None:
                Phi_next = lift_fn(S_cur)
                Z_next = np.vstack([Y_hat_k, Phi_next.T]) if Phi_next.shape[1] > 0 else Y_hat_k
            else:
                Z_next = Y_hat_k
            Z_p_cur = Z_next if T_ini == 1 else np.vstack([Z_p_cur[n_z:], Z_next])
            if T_ini > 1:
                V_p_cur = V_k_ev if T_ini == 2 else np.vstack([V_p_cur[m_eff:], V_k_ev])

    return Y_pred
