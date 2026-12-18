"""Baseline Koopman and Data-Driven Predictive Control methods for benchmarking.

All baselines share the exact same stratified 2-fold trajectory validation split
(seed=17) as WKSL: inside each fold, all feature scalers, centers, eigenfunctions,
or neural weights are fitted strictly on the training fold before evaluating
recursive multi-step predictions on the untouched validation fold to select mu*,
followed by refitting the feature map on 100% of the offline training dataset.

Implemented comparators:
1. LinearLifter: Unlifted causal ridge DeePC (p = 0).
2. DelayKoopmanLifter: Extended input-output lag embedding (Shang et al. 2024; Sakib & Pan 2026).
3. RoKDeePCLifter: Causal Kernel-DeePC adapted from RoKDeePC (Huang, Lygeros & Dorfler 2024).
4. KBDeePCLifter: Fixed-dictionary Kronecker Bilinear DeePC adapted from KB-DeePC (Xiong et al. 2025).
5. PolynomialLifter: Schur-whitened degree-2 and degree-3 monomial dictionaries (Williams et al. 2015).
6. RBFLifter: Schur-whitened thin-plate-spline and Gaussian RBFs (Korda & Mezic 2018; Lazar 2024).
7. KernelEDMDNystromLifter: Nystrom Kernel-EDMD / VAMP eigenfunctions (Williams et al. 2015; Wu & Noe 2020).
8. DeepKoopmanMLPLifter: 2-layer tanh MLP trained on multi-step state-space rollout (Lusch et al. 2018; Yeung et al. 2019).
9. KoopmanSubspaceMLPLifter: 2-layer tanh MLP trained directly on multi-step causal Koopman subspace
   prediction error (adapted from de Jong, Breschi, Schoukens & Lazar, IEEE CDC 2024).
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Callable, List, Optional, Tuple
import numpy as np
import osqp
import scipy.sparse as sp
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from sklearn.cluster import KMeans

from .deepc import DeePCConfig, build_bilinear_inputs
from .hankel import (
    BehavioralWindows,
    build_past_lifted_block,
    causal_deepc_predict,
    extract_behavioral_windows,
    split_dataset_trajectories,
)
from .systems import TrajectoryDataset


SHARED_SPLIT_SEED = 17


def symmetric_tune_deepc_mu(
    win_A: BehavioralWindows,
    win_B: BehavioralWindows,
    lift_A: Optional[Callable[[np.ndarray], np.ndarray]],
    lift_B: Optional[Callable[[np.ndarray], np.ndarray]],
    mu_grid: Optional[np.ndarray] = None,
    bil_A: Optional[Callable[..., np.ndarray]] = None,
    bil_B: Optional[Callable[..., np.ndarray]] = None,
) -> Tuple[float, float]:
    """Select causal DeePC ridge mu via strictly fold-independent 2-fold recursive CV."""
    if mu_grid is None:
        mu_grid = np.logspace(-7, 2, 19)
    Zp_A_tr = build_past_lifted_block(win_A, lift_A)
    Zp_B_ev = build_past_lifted_block(win_B, lift_A)
    Zp_B_tr = build_past_lifted_block(win_B, lift_B)
    Zp_A_ev = build_past_lifted_block(win_A, lift_B)

    Vp_A, Vf_A = build_bilinear_inputs(win_A, bil_A) if bil_A is not None else (None, None)
    Vp_B, Vf_B = build_bilinear_inputs(win_B, bil_B) if bil_B is not None else (None, None)

    denom_B = float(np.sum((win_B.Y_f - np.mean(win_B.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12
    denom_A = float(np.sum((win_A.Y_f - np.mean(win_A.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12

    best_mu = float(mu_grid[0])
    best_nmse = np.inf
    for mu in mu_grid:
        pred_B = causal_deepc_predict(
            win_A, win_B, Zp_A_tr, Zp_B_ev, mu=float(mu),
            lift_fn=lift_A, bil_fn=bil_A, V_p_tr=Vp_A, V_f_tr=Vf_A,
        )
        pred_A = causal_deepc_predict(
            win_B, win_A, Zp_B_tr, Zp_A_ev, mu=float(mu),
            lift_fn=lift_B, bil_fn=bil_B, V_p_tr=Vp_B, V_f_tr=Vf_B,
        )
        nmse = 0.5 * (
            float(np.sum((win_B.Y_f - pred_B) ** 2)) / denom_B
            + float(np.sum((win_A.Y_f - pred_A) ** 2)) / denom_A
        )
        if np.isfinite(nmse) and nmse < best_nmse:
            best_nmse = nmse
            best_mu = float(mu)
    return best_mu, best_nmse


def _fit_standardizer(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(S, axis=0)
    std = np.std(S, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _fit_schur_whitener(
    Phi_raw: np.ndarray,   # (N, p)
    Y_anchor: np.ndarray,  # (N, n_y)
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Orthogonalize raw features against [1, Y_anchor] and whiten covariance to I."""
    N, p = Phi_raw.shape
    if p == 0:
        return np.zeros((Y_anchor.shape[1] + 1, 0)), np.zeros((0, 0))
    B = np.hstack([np.ones((N, 1), dtype=np.float64), Y_anchor])
    A_orth = np.linalg.solve(B.T @ B + 1e-10 * np.eye(B.shape[1]), B.T @ Phi_raw)
    F = Phi_raw - B @ A_orth
    C = (F.T @ F) / max(1, N) + eps * np.eye(p)
    eigvals, eigvecs = np.linalg.eigh(C)
    keep = eigvals > 1e-7 * max(float(np.max(eigvals)), 1.0)
    if not np.any(keep):
        return A_orth, np.zeros((p, 0))
    W_white = eigvecs[:, keep] / np.sqrt(eigvals[keep])[None, :]
    return A_orth, W_white


class BaseLifter:
    name: str = "Base"
    p: int = 0
    mu_: float = 1e-4
    bil_fn: Optional[Callable[..., np.ndarray]] = None

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "BaseLifter":
        raise NotImplementedError

    def transform(self, S: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, S: np.ndarray) -> np.ndarray:
        return self.transform(S)


class LinearLifter(BaseLifter):
    """Unlifted causal ridge DeePC baseline (p = 0)."""

    def __init__(self):
        self.name = "Linear DeePC"
        self.p = 0

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "LinearLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, None, None)
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        return np.zeros((S.shape[0], 0), dtype=np.float64)


class PolynomialLifter(BaseLifter):
    """Schur-whitened degree-d monomial dictionary (degrees 2..degree)."""

    def __init__(self, degree: int = 3):
        self.degree = degree
        self.name = f"Poly-deg{degree} DeePC"
        self.p = 0

    def _poly_features(self, S_std: np.ndarray) -> np.ndarray:
        K, d = S_std.shape
        feats = []
        if self.degree >= 2:
            for i in range(d):
                for j in range(i, d):
                    feats.append(S_std[:, i] * S_std[:, j])
        if self.degree >= 3:
            for i in range(d):
                for j in range(i, d):
                    for k in range(j, d):
                        feats.append(S_std[:, i] * S_std[:, j] * S_std[:, k])
        if not feats:
            return np.zeros((K, 0), dtype=np.float64)
        return np.column_stack(feats)

    def _poly_features_and_jac(self, S_std: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        K, d = S_std.shape
        feats = []
        jacs = []
        eye_d = np.eye(d, dtype=np.float64)
        if self.degree >= 2:
            for i in range(d):
                for j in range(i, d):
                    feats.append(S_std[:, i] * S_std[:, j])
                    jacs.append(S_std[:, j, None] * eye_d[i] + S_std[:, i, None] * eye_d[j])
        if self.degree >= 3:
            for i in range(d):
                for j in range(i, d):
                    for k in range(j, d):
                        feats.append(S_std[:, i] * S_std[:, j] * S_std[:, k])
                        jacs.append(
                            (S_std[:, j] * S_std[:, k])[:, None] * eye_d[i]
                            + (S_std[:, i] * S_std[:, k])[:, None] * eye_d[j]
                            + (S_std[:, i] * S_std[:, j])[:, None] * eye_d[k]
                        )
        if not feats:
            return np.zeros((K, 0), dtype=np.float64), np.zeros((K, 0, d), dtype=np.float64)
        return np.column_stack(feats), np.stack(jacs, axis=1)

    def _fit_map_on_windows(self, win: BehavioralWindows) -> Tuple[Callable[[np.ndarray], np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        S_tr = win.S_anchor.T
        mean, std = _fit_standardizer(S_tr)
        Phi_raw = self._poly_features((S_tr - mean) / std)
        A_orth, W_white = _fit_schur_whitener(Phi_raw, win.Y_anchor.T)
        p_eff = W_white.shape[1]
        n_y = win.n_y
        inv_std = 1.0 / std
        A_y_T = (A_orth[1:, :] @ W_white).T

        def _fn(S: np.ndarray) -> np.ndarray:
            if p_eff == 0:
                return np.zeros((S.shape[0], 0), dtype=np.float64)
            Phi_r = self._poly_features((S - mean) * inv_std)
            B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), S[:, -n_y:]])
            return (Phi_r - B @ A_orth) @ W_white

        def _fn_vj(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            K, d_s = S.shape
            if p_eff == 0:
                return np.zeros((K, 0), dtype=np.float64), np.zeros((K, 0, d_s), dtype=np.float64)
            Phi_r, J_r = self._poly_features_and_jac((S - mean) * inv_std)
            B = np.hstack([np.ones((K, 1), dtype=np.float64), S[:, -n_y:]])
            val = (Phi_r - B @ A_orth) @ W_white
            jac = np.einsum("mp,kmd->kpd", W_white, J_r) * inv_std[None, None, :]
            jac[:, :, -n_y:] -= A_y_T[None, :, :]
            return val, jac

        _fn.value_and_jac = _fn_vj  # type: ignore[attr-defined]
        return _fn, mean, std, A_orth, W_white, p_eff

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "PolynomialLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        fn_A, *_ = self._fit_map_on_windows(win_A)
        fn_B, *_ = self._fit_map_on_windows(win_B)
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, fn_A, fn_B)

        self._fn_full, self.mean_, self.std_, self.A_orth_, self.W_white_, self.p = self._fit_map_on_windows(win_all)
        self.n_y_ = win_all.n_y
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        return self._fn_full(S)

    def value_and_jac(self, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._fn_full.value_and_jac(S)  # type: ignore[attr-defined]


class CVPolynomialLifter(BaseLifter):
    """Rollout-Matched CV-Selected Polynomial DeePC comparator.

    Uses the shared 2-fold trajectory split (seed=17) to choose between degree {2, 3}
    and rollout architecture {'direct', 'recursive state', 'recursive joint'} over the
    19-value ridge grid, with exact analytical state and input Jacobians for SQP.
    """

    def __init__(self):
        self.name = "CV-Poly (ad.)"
        self.p = 0
        self.p_v_extra_: int = 0
        self.selected_degree_: int = 2
        self.selected_mode_: str = "direct"
        self.iterated_rollout_: bool = False
        self.bil_fn: Optional[Callable[..., np.ndarray]] = None

    @staticmethod
    def _fit_joint_monomials(win: BehavioralWindows, degree: int) -> Callable[..., np.ndarray]:
        states, inputs = win.S_anchor.T, win.U_curr.T
        d_s, m = states.shape[1], inputs.shape[1]
        d_tot = d_s + m
        raw = np.column_stack((states, inputs))
        mean = raw.mean(axis=0)
        scale = np.maximum(raw.std(axis=0), 1e-9)
        inv_scale = 1.0 / scale
        indices = [
            idx
            for order in range(2, degree + 1)
            for idx in combinations_with_replacement(range(d_tot), order)
            if idx[-1] >= d_s
        ]
        n_terms = len(indices)
        eye_tot = np.eye(d_tot, dtype=np.float64)

        def _eval_raw(S: np.ndarray, U: np.ndarray) -> np.ndarray:
            z = (np.column_stack((S, U)) - mean) * inv_scale
            return np.column_stack([np.prod(z[:, idx], axis=1) for idx in indices])

        terms0 = _eval_raw(states, inputs)
        t_mean = terms0.mean(axis=0)
        t_scale = np.maximum(terms0.std(axis=0), 1e-9)
        inv_t_scale = 1.0 / t_scale

        def _transform(S: np.ndarray, U: np.ndarray) -> np.ndarray:
            return (_eval_raw(S, U) - t_mean) * inv_t_scale

        def _value_and_jac(S: np.ndarray, U: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            K = S.shape[0]
            z = (np.column_stack((S, U)) - mean) * inv_scale
            vals = np.empty((K, n_terms), dtype=np.float64)
            dz = np.zeros((K, n_terms, d_tot), dtype=np.float64)
            for t_i, idx in enumerate(indices):
                if len(idx) == 2:
                    a, b = idx
                    vals[:, t_i] = z[:, a] * z[:, b]
                    dz[:, t_i, :] = z[:, b, None] * eye_tot[a] + z[:, a, None] * eye_tot[b]
                else:
                    a, b, c = idx
                    vals[:, t_i] = z[:, a] * z[:, b] * z[:, c]
                    dz[:, t_i, :] = (
                        (z[:, b] * z[:, c])[:, None] * eye_tot[a]
                        + (z[:, a] * z[:, c])[:, None] * eye_tot[b]
                        + (z[:, a] * z[:, b])[:, None] * eye_tot[c]
                    )
            out = (vals - t_mean) * inv_t_scale
            d_scaled = (dz * inv_t_scale[None, :, None]) * inv_scale[None, None, :]
            return out, d_scaled[:, :, :d_s], d_scaled[:, :, d_s:]

        _transform.is_zoh_ulift = True  # type: ignore[attr-defined]
        _transform.value_and_jac = _value_and_jac  # type: ignore[attr-defined]
        return _transform

    @classmethod
    def _fit_pair(cls, win: BehavioralWindows, degree: int, mode: str):
        st_map, *_ = PolynomialLifter(degree)._fit_map_on_windows(win)
        in_map = cls._fit_joint_monomials(win, degree) if mode == "recursive joint" else None
        return st_map, in_map

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "CVPolynomialLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        den_A = float(np.sum((win_A.Y_f - np.mean(win_A.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12
        den_B = float(np.sum((win_B.Y_f - np.mean(win_B.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12
        mu_grid = np.logspace(-7, 2, 19)

        best = (np.inf, 2, "direct", 1e-4)
        for deg in (2, 3):
            for mode in ("direct", "recursive state", "recursive joint"):
                stA, inA = self._fit_pair(win_A, deg, mode)
                stB, inB = self._fit_pair(win_B, deg, mode)
                zpA_tr = build_past_lifted_block(win_A, stA)
                zpB_ev = build_past_lifted_block(win_B, stA)
                zpB_tr = build_past_lifted_block(win_B, stB)
                zpA_ev = build_past_lifted_block(win_A, stB)
                vpA, vfA = build_bilinear_inputs(win_A, inA) if inA is not None else (None, None)
                vpB, vfB = build_bilinear_inputs(win_B, inB) if inB is not None else (None, None)
                is_iter = (mode != "direct")
                for mu in mu_grid:
                    pB = causal_deepc_predict(
                        win_A, win_B, zpA_tr, zpB_ev, mu=float(mu),
                        lift_fn=stA, bil_fn=inA, V_p_tr=vpA, V_f_tr=vfA, iterated_rollout=is_iter,
                    )
                    pA = causal_deepc_predict(
                        win_B, win_A, zpB_tr, zpA_ev, mu=float(mu),
                        lift_fn=stB, bil_fn=inB, V_p_tr=vpB, V_f_tr=vfB, iterated_rollout=is_iter,
                    )
                    cv = 0.5 * (
                        float(np.sum((win_B.Y_f - pB) ** 2)) / den_B
                        + float(np.sum((win_A.Y_f - pA) ** 2)) / den_A
                    )
                    if np.isfinite(cv) and cv < best[0]:
                        best = (cv, deg, mode, float(mu))

        _, self.selected_degree_, self.selected_mode_, self.mu_ = best
        self.iterated_rollout_ = (self.selected_mode_ != "direct")
        st_full, in_full = self._fit_pair(win_all, self.selected_degree_, self.selected_mode_)
        self._st_full = st_full
        self.bil_fn = in_full
        self.p = st_full(win_all.S_anchor[:, :1].T).shape[1]
        self.p_v_extra_ = (
            in_full(win_all.S_anchor[:, :1].T, win_all.U_curr[:, :1].T).shape[1]
            if in_full is not None else 0
        )
        self.n_raw_evals_ = int(self.p) + int(self.p_v_extra_)
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        return self._st_full(S)

    def value_and_jac(self, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._st_full.value_and_jac(S)  # type: ignore[attr-defined]


class RBFLifter(BaseLifter):
    """Thin-plate spline / Gaussian RBF lifting with k-means centers (Korda & Mezic 2018)."""

    def __init__(self, n_centers: int = 10, kernel: str = "thinplate", seed: int = 0):
        self.n_centers = n_centers
        self.kernel = kernel
        self.seed = seed
        self.name = f"RBF-{kernel[:3]}({n_centers}) DeePC"
        self.p = n_centers

    @staticmethod
    def _eval_rbf_static(S_std: np.ndarray, centers: np.ndarray, kernel: str, gamma: float) -> np.ndarray:
        diff = S_std[:, None, :] - centers[None, :, :]
        r2 = np.sum(diff ** 2, axis=2)
        if kernel == "thinplate":
            r = np.sqrt(r2 + 1e-12)
            return r2 * np.log(r + 1e-12)
        return np.exp(-r2 / (2.0 * gamma ** 2))

    def _fit_map_on_windows(self, win: BehavioralWindows):
        S_tr = win.S_anchor.T
        mean, std = _fit_standardizer(S_tr)
        S_std = (S_tr - mean) / std
        M = min(self.n_centers, max(2, S_std.shape[0] // 4))
        km = KMeans(n_clusters=M, n_init=10, random_state=self.seed)
        km.fit(S_std)
        centers = km.cluster_centers_
        dists = np.linalg.norm(S_std[: min(200, len(S_std)), None, :] - centers[None, :, :], axis=2)
        gamma = float(np.median(dists)) + 1e-6

        Phi_raw = self._eval_rbf_static(S_std, centers, self.kernel, gamma)
        A_orth, W_white = _fit_schur_whitener(Phi_raw, win.Y_anchor.T)
        p_eff = W_white.shape[1]
        n_y = win.n_y
        kern = self.kernel

        def _fn(S: np.ndarray) -> np.ndarray:
            if p_eff == 0:
                return np.zeros((S.shape[0], 0), dtype=np.float64)
            Phi_r = RBFLifter._eval_rbf_static((S - mean) / std, centers, kern, gamma)
            B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), S[:, -n_y:]])
            return (Phi_r - B @ A_orth) @ W_white

        return _fn, mean, std, centers, gamma, A_orth, W_white, p_eff

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "RBFLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        fn_A, *_ = self._fit_map_on_windows(win_A)
        fn_B, *_ = self._fit_map_on_windows(win_B)
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, fn_A, fn_B)

        (
            _, self.mean_, self.std_, self.centers_, self.gamma_,
            self.A_orth_, self.W_white_, self.p,
        ) = self._fit_map_on_windows(win_all)
        self.n_y_ = win_all.n_y
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        if self.p == 0:
            return np.zeros((S.shape[0], 0), dtype=np.float64)
        S_std = (S - self.mean_) / self.std_
        Phi_raw = self._eval_rbf_static(S_std, self.centers_, self.kernel, self.gamma_)
        Y_anc = S[:, -self.n_y_ :]
        B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), Y_anc])
        return (Phi_raw - B @ self.A_orth_) @ self.W_white_


class KernelEDMDNystromLifter(BaseLifter):
    """Nystrom Kernel-EDMD / VAMP spectral eigenfunction lifting (Williams et al. 2015)."""

    def __init__(self, n_features: int = 8, n_landmarks: int = 120, seed: int = 0):
        self.n_features = n_features
        self.n_landmarks = n_landmarks
        self.seed = seed
        self.name = f"Kernel-EDMD({n_features}) DeePC"
        self.p = n_features

    @staticmethod
    def _k_eval_static(A: np.ndarray, B: np.ndarray, sigma: float) -> np.ndarray:
        r2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
        return np.exp(-r2 / (2.0 * sigma ** 2))

    def _fit_map_on_windows(self, win: BehavioralWindows):
        S0 = win.S_anchor.T
        S1 = win.S_f[0]
        mean, std = _fit_standardizer(S0)
        S0_s = (S0 - mean) / std
        S1_s = (S1 - mean) / std

        rng = np.random.default_rng(self.seed)
        M = min(self.n_landmarks, S0_s.shape[0])
        idx = rng.choice(S0_s.shape[0], size=M, replace=False)
        landmarks = S0_s[idx]

        sub = S0_s[: min(200, len(S0_s))]
        dmat = np.linalg.norm(sub[:, None, :] - landmarks[None, :, :], axis=2)
        sigma = float(np.median(dmat)) + 1e-6

        K_mm = self._k_eval_static(landmarks, landmarks, sigma) + 1e-5 * np.eye(M)
        eig_m, V_m = np.linalg.eigh(K_mm)
        keep_m = eig_m > 1e-6 * np.max(eig_m)
        nystrom_proj = V_m[:, keep_m] / np.sqrt(eig_m[keep_m])[None, :]

        Psi0 = self._k_eval_static(S0_s, landmarks, sigma) @ nystrom_proj
        Psi1 = self._k_eval_static(S1_s, landmarks, sigma) @ nystrom_proj

        N = Psi0.shape[0]
        B = np.hstack([np.ones((N, 1)), win.Y_anchor.T])
        A_b = np.linalg.solve(B.T @ B + 1e-8 * np.eye(B.shape[1]), B.T @ Psi0)
        Psi0_c = Psi0 - B @ A_b
        Psi1_c = Psi1 - np.hstack([np.ones((N, 1)), win.Y_f[: win.n_y].T]) @ A_b

        r_dim = Psi0_c.shape[1]
        C00 = (Psi0_c.T @ Psi0_c) / N + 1e-3 * np.eye(r_dim)
        C11 = (Psi1_c.T @ Psi1_c) / N + 1e-3 * np.eye(r_dim)
        C01 = (Psi0_c.T @ Psi1_c) / N

        e0, V0 = np.linalg.eigh(C00)
        C00_inv_sqrt = V0 @ np.diag(1.0 / np.sqrt(np.maximum(e0, 1e-8))) @ V0.T
        e1, V1 = np.linalg.eigh(C11)
        C11_inv_sqrt = V1 @ np.diag(1.0 / np.sqrt(np.maximum(e1, 1e-8))) @ V1.T

        T_op = C00_inv_sqrt @ C01 @ C11_inv_sqrt
        U_t, _, _ = np.linalg.svd(T_op, full_matrices=False)
        k_sel = min(self.n_features, U_t.shape[1])
        W_edmd = C00_inv_sqrt @ U_t[:, :k_sel]

        Phi_raw = Psi0 @ W_edmd
        A_orth, W_white = _fit_schur_whitener(Phi_raw, win.Y_anchor.T)
        p_eff = W_white.shape[1]
        n_y = win.n_y

        def _fn(S: np.ndarray) -> np.ndarray:
            if p_eff == 0:
                return np.zeros((S.shape[0], 0), dtype=np.float64)
            Psi = KernelEDMDNystromLifter._k_eval_static((S - mean) / std, landmarks, sigma) @ nystrom_proj
            Phi_r = Psi @ W_edmd
            B_loc = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), S[:, -n_y:]])
            return (Phi_r - B_loc @ A_orth) @ W_white

        return _fn, mean, std, landmarks, sigma, nystrom_proj, W_edmd, A_orth, W_white, p_eff

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "KernelEDMDNystromLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        fn_A, *_ = self._fit_map_on_windows(win_A)
        fn_B, *_ = self._fit_map_on_windows(win_B)
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, fn_A, fn_B)

        (
            _, self.mean_, self.std_, self.landmarks_, self.sigma_,
            self.nystrom_proj_, self.W_edmd_, self.A_orth_, self.W_white_, self.p,
        ) = self._fit_map_on_windows(win_all)
        self.n_y_ = win_all.n_y
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        if self.p == 0:
            return np.zeros((S.shape[0], 0), dtype=np.float64)
        S_std = (S - self.mean_) / self.std_
        Psi = self._k_eval_static(S_std, self.landmarks_, self.sigma_) @ self.nystrom_proj_
        Phi_raw = Psi @ self.W_edmd_
        Y_anc = S[:, -self.n_y_ :]
        B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), Y_anc])
        return (Phi_raw - B @ self.A_orth_) @ self.W_white_


class DeepKoopmanMLPLifter(BaseLifter):
    """Deep Koopman / DeepDMD baseline (Lusch et al. 2018; Yeung et al. 2019).

    Learns a 2-layer tanh MLP phi_theta(s) in R^p jointly with explicit linear
    Koopman state-space matrices (A, B, c) minimizing multi-step rollout loss.
    """

    def __init__(
        self,
        p_dim: int = 8,
        hidden: int = 32,
        horizon: int = 5,
        max_iter: int = 200,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ):
        self.p_dim = p_dim
        self.hidden = hidden
        self.horizon = horizon
        self.max_iter = max_iter
        self.weight_decay = weight_decay
        self.seed = seed
        self.name = f"DeepKoopman-MLP({p_dim}) DeePC"
        self.p = p_dim

    def _unpack(self, theta: np.ndarray, d_s: int, n_z: int, m: int):
        h, p = self.hidden, self.p_dim
        idx = 0
        W1 = theta[idx : idx + d_s * h].reshape(d_s, h); idx += d_s * h
        b1 = theta[idx : idx + h]; idx += h
        W2 = theta[idx : idx + h * p].reshape(h, p); idx += h * p
        b2 = theta[idx : idx + p]; idx += p
        A = theta[idx : idx + n_z * n_z].reshape(n_z, n_z); idx += n_z * n_z
        B = theta[idx : idx + n_z * m].reshape(n_z, m); idx += n_z * m
        c = theta[idx : idx + n_z]
        return W1, b1, W2, b2, A, B, c

    @staticmethod
    def _mlp_fwd(X: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray):
        H_pre = X @ W1 + b1[None, :]
        H = np.tanh(H_pre)
        Out = H @ W2 + b2[None, :]
        return Out, H

    def _fit_mlp_on_windows(self, win_tr: BehavioralWindows, max_iter_override: Optional[int] = None):
        S0 = win_tr.S_anchor.T
        mean, std = _fit_standardizer(S0)
        d_s = S0.shape[1]
        n_y = win_tr.n_y
        m = win_tr.m
        p = self.p_dim
        n_z = n_y + p
        H_roll = min(self.horizon, win_tr.T_f)
        N = win_tr.N

        S_seq = np.zeros((H_roll + 1, N, d_s), dtype=np.float64)
        S_seq[0] = (win_tr.S_anchor.T - mean) / std
        for k in range(H_roll):
            S_seq[k + 1] = (win_tr.S_f[k] - mean) / std

        Y_seq = np.zeros((H_roll + 1, N, n_y), dtype=np.float64)
        Y_seq[0] = win_tr.Y_anchor.T
        for k in range(H_roll):
            Y_seq[k + 1] = win_tr.Y_f[k * n_y : (k + 1) * n_y].T

        U_seq = np.zeros((H_roll, N, m), dtype=np.float64)
        for k in range(H_roll):
            U_seq[k] = win_tr.U_f[k * m : (k + 1) * m].T

        rng = np.random.default_rng(self.seed)
        h = self.hidden
        W1_0 = rng.normal(0.0, np.sqrt(1.0 / d_s), size=(d_s, h))
        b1_0 = np.zeros(h)
        W2_0 = rng.normal(0.0, np.sqrt(1.0 / h) * 0.5, size=(h, p))
        b2_0 = np.zeros(p)
        A_0 = np.eye(n_z) * 0.9
        B_0 = np.zeros((n_z, m))
        c_0 = np.zeros(n_z)
        theta0 = np.concatenate([W1_0.ravel(), b1_0, W2_0.ravel(), b2_0, A_0.ravel(), B_0.ravel(), c_0])

        y_var = float(np.var(Y_seq)) + 1e-8
        wd = self.weight_decay

        def loss_and_grad(theta: np.ndarray):
            W1, b1, W2, b2, A, B, c = self._unpack(theta, d_s, n_z, m)
            Phi_true = np.zeros((H_roll + 1, N, p), dtype=np.float64)
            H_cache = np.zeros((H_roll + 1, N, h), dtype=np.float64)
            for k in range(H_roll + 1):
                Phi_true[k], H_cache[k] = self._mlp_fwd(S_seq[k], W1, b1, W2, b2)

            Z_true = np.concatenate([Y_seq, Phi_true], axis=2)
            Z_pred = np.zeros_like(Z_true)
            Z_pred[0] = Z_true[0]
            for k in range(H_roll):
                Z_pred[k + 1] = Z_pred[k] @ A.T + U_seq[k] @ B.T + c[None, :]

            w_z = np.concatenate([np.full(n_y, 1.0 / y_var), np.full(p, 0.15)])
            diff = Z_pred[1:] - Z_true[1:]
            loss = float(np.sum((diff ** 2) * w_z[None, None, :]) / (H_roll * N))
            loss += wd * float(np.sum(W1 ** 2) + np.sum(W2 ** 2) + np.sum(A ** 2) + np.sum(B ** 2))

            scale = 2.0 / (H_roll * N)
            dZ_pred = np.zeros_like(Z_pred)
            dZ_true = np.zeros_like(Z_true)
            for k in range(1, H_roll + 1):
                g = scale * diff[k - 1] * w_z[None, :]
                dZ_pred[k] += g
                dZ_true[k] -= g

            gA = np.zeros_like(A)
            gB = np.zeros_like(B)
            gc = np.zeros_like(c)
            for k in range(H_roll - 1, -1, -1):
                g_next = dZ_pred[k + 1]
                gA += g_next.T @ Z_pred[k]
                gB += g_next.T @ U_seq[k]
                gc += np.sum(g_next, axis=0)
                dZ_pred[k] += g_next @ A
            dZ_true[0] += dZ_pred[0]

            gW1 = np.zeros_like(W1)
            gb1 = np.zeros_like(b1)
            gW2 = np.zeros_like(W2)
            gb2 = np.zeros_like(b2)
            for k in range(H_roll + 1):
                dPhi = dZ_true[k, :, n_y:]
                Hk = H_cache[k]
                gW2 += Hk.T @ dPhi
                gb2 += np.sum(dPhi, axis=0)
                dH = (dPhi @ W2.T) * (1.0 - Hk ** 2)
                gW1 += S_seq[k].T @ dH
                gb1 += np.sum(dH, axis=0)

            gW1 += 2.0 * wd * W1
            gW2 += 2.0 * wd * W2
            gA += 2.0 * wd * A
            gB += 2.0 * wd * B

            grad = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gA.ravel(), gB.ravel(), gc])
            return loss, grad

        n_it = self.max_iter if max_iter_override is None else max_iter_override
        res = minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": n_it, "ftol": 1e-10},
        )
        W1, b1, W2, b2, _, _, _ = self._unpack(res.x, d_s, n_z, m)
        Phi_raw, _ = self._mlp_fwd((S0 - mean) / std, W1, b1, W2, b2)
        A_orth, W_white = _fit_schur_whitener(Phi_raw, win_tr.Y_anchor.T)
        p_eff = W_white.shape[1]

        def _fn(S: np.ndarray) -> np.ndarray:
            if p_eff == 0:
                return np.zeros((S.shape[0], 0), dtype=np.float64)
            Phi_r, _ = DeepKoopmanMLPLifter._mlp_fwd((S - mean) / std, W1, b1, W2, b2)
            B_loc = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), S[:, -n_y:]])
            return (Phi_r - B_loc @ A_orth) @ W_white

        return _fn, mean, std, W1, b1, W2, b2, A_orth, W_white, p_eff

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "DeepKoopmanMLPLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        fn_A, *_ = self._fit_mlp_on_windows(win_A, max_iter_override=min(120, self.max_iter))
        fn_B, *_ = self._fit_mlp_on_windows(win_B, max_iter_override=min(120, self.max_iter))
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, fn_A, fn_B)

        (
            _, self.mean_, self.std_, self.W1_, self.b1_, self.W2_, self.b2_,
            self.A_orth_, self.W_white_, self.p,
        ) = self._fit_mlp_on_windows(win_all, max_iter_override=self.max_iter)
        self.n_y_ = win_all.n_y
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        if self.p == 0:
            return np.zeros((S.shape[0], 0), dtype=np.float64)
        S_std = (S - self.mean_) / self.std_
        Phi_raw, _ = self._mlp_fwd(S_std, self.W1_, self.b1_, self.W2_, self.b2_)
        Y_anc = S[:, -self.n_y_ :]
        B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), Y_anc])
        return (Phi_raw - B @ self.A_orth_) @ self.W_white_


def koopman_subspace_mlp_fold_loss_and_grad(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    log_mu: float,
    cache: dict,
    eps_w: float = 1e-5,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact analytical reverse-mode pass for 2-layer tanh MLP observables trained
    directly on multi-step causal Koopman subspace output prediction error
    (adapted from de Jong, Breschi, Schoukens & Lazar, IEEE CDC 2024).
    """
    p = W2.shape[1]
    T_ini = cache["T_ini"]
    T_f = cache["T_f"]
    n_y = cache["n_y"]
    m = cache["m"]
    n_z = n_y + p
    N_tr = cache["N_tr"]
    N_va = cache["N_va"]

    def fwd_mlp(X: np.ndarray):
        H = np.tanh(X @ W1 + b1[None, :])
        F = H @ W2
        return F, H

    F0, H0 = fwd_mlp(cache["X0"])
    B0 = cache["B0"]
    QB = cache["QB"]
    A_orth = QB @ F0
    F_perp = F0 - B0 @ A_orth
    Sigma = (F_perp.T @ F_perp) / N_tr + eps_w * np.eye(p, dtype=np.float64)
    Sigma = 0.5 * (Sigma + Sigma.T)
    L = np.linalg.cholesky(Sigma)

    F_tr, H_tr = fwd_mlp(cache["X_tr_p"])
    D_tr = F_tr - cache["B_tr_p"] @ A_orth
    Phi_tr = solve_triangular(L, D_tr.T, lower=True).T

    F_va, H_va = fwd_mlp(cache["X_va_p"])
    D_va = F_va - cache["B_va_p"] @ A_orth
    Phi_va = solve_triangular(L, D_va.T, lower=True).T

    Phi_tr_3d = Phi_tr.reshape(T_ini, N_tr, p)
    Phi_va_3d = Phi_va.reshape(T_ini, N_va, p)
    Z_p_tr = np.concatenate([cache["Y_tr_p_3d"], Phi_tr_3d], axis=2).transpose(0, 2, 1).reshape(T_ini * n_z, N_tr)
    Z_p_va = np.concatenate([cache["Y_va_p_3d"], Phi_va_3d], axis=2).transpose(0, 2, 1).reshape(T_ini * n_z, N_va)

    mu = float(np.exp(log_mu))
    base_tr = np.vstack([cache["ones_tr"], cache["Up_tr"], Z_p_tr])
    base_va = np.vstack([cache["ones_va"], cache["Up_va"], Z_p_va])
    zp_start = 1 + cache["Up_tr"].shape[0]
    zp_end = zp_start + T_ini * n_z
    alpha_y = 1.0 / (cache["y_val_var_sum"] + 1e-12)

    loss = 0.0
    dZ_p_tr = np.zeros_like(Z_p_tr)
    dZ_p_va = np.zeros_like(Z_p_va)
    d_log_mu = 0.0

    Uf_tr = cache["Uf_tr"]
    Uf_va = cache["Uf_va"]
    Yf_tr = cache["Yf_tr"]
    Yf_va = cache["Yf_va"]

    for k in range(1, T_f + 1):
        W_tr = np.vstack([base_tr, Uf_tr[: k * m]])
        W_va = np.vstack([base_va, Uf_va[: k * m]])
        q_k = W_tr.shape[0]

        M = W_tr @ W_tr.T + mu * np.eye(q_k, dtype=np.float64)
        M = 0.5 * (M + M.T)
        Lm = np.linalg.cholesky(M)
        Xk = solve_triangular(Lm.T, solve_triangular(Lm, W_va, lower=True), lower=False)
        Gk = W_tr.T @ Xk

        Yk_tr = Yf_tr[(k - 1) * n_y : k * n_y]
        Yk_va = Yf_va[(k - 1) * n_y : k * n_y]
        Ey = Yk_tr @ Gk - Yk_va
        loss += alpha_y * float(np.sum(Ey ** 2))

        dEy = 2.0 * alpha_y * Ey
        dGk = Yk_tr.T @ dEy
        dXk = W_tr @ dGk
        dW_tr = Xk @ dGk.T
        Pk_sol = solve_triangular(Lm.T, solve_triangular(Lm, dXk, lower=True), lower=False)
        dW_va = Pk_sol
        dM = -Pk_sol @ Xk.T
        dW_tr = dW_tr + (dM + dM.T) @ W_tr
        d_log_mu += mu * float(np.trace(dM))

        dZ_p_tr += dW_tr[zp_start:zp_end]
        dZ_p_va += dW_va[zp_start:zp_end]

    dPhi_tr = dZ_p_tr.reshape(T_ini, n_z, N_tr)[:, n_y:, :].transpose(0, 2, 1).reshape(T_ini * N_tr, p)
    dPhi_va = dZ_p_va.reshape(T_ini, n_z, N_va)[:, n_y:, :].transpose(0, 2, 1).reshape(T_ini * N_va, p)

    gW1 = np.zeros_like(W1)
    gb1 = np.zeros_like(b1)
    gW2 = np.zeros_like(W2)

    def bwd_mlp(dF: np.ndarray, X: np.ndarray, H: np.ndarray):
        nonlocal gW1, gb1, gW2
        gW2 += H.T @ dF
        dH = (dF @ W2.T) * (1.0 - H ** 2)
        gW1 += X.T @ dH
        gb1 += np.sum(dH, axis=0)

    dD_tr = solve_triangular(L.T, dPhi_tr.T, lower=False).T
    dD_va = solve_triangular(L.T, dPhi_va.T, lower=False).T
    dA_orth = -(cache["B_tr_p"].T @ dD_tr + cache["B_va_p"].T @ dD_va)
    dL = -(dD_tr.T @ Phi_tr + dD_va.T @ Phi_va)

    bwd_mlp(dD_tr, cache["X_tr_p"], H_tr)
    bwd_mlp(dD_va, cache["X_va_p"], H_va)

    S_chol = L.T @ dL
    Phi_tril = np.tril(S_chol, -1) + 0.5 * np.diag(np.diag(S_chol))
    M_chol = 0.5 * (Phi_tril + Phi_tril.T)
    tmp = solve_triangular(L.T, M_chol, lower=False)
    dSigma = solve_triangular(L.T, tmp.T, lower=False).T

    dF_perp = (2.0 / N_tr) * (F_perp @ dSigma)
    dA_orth -= B0.T @ dF_perp
    dF0 = dF_perp + QB.T @ dA_orth
    bwd_mlp(dF0, cache["X0"], H0)

    return loss, gW1, gb1, gW2, d_log_mu


def build_subspace_mlp_cache(
    win_tr: BehavioralWindows,
    win_va: BehavioralWindows,
    mean: np.ndarray,
    std: np.ndarray,
) -> dict:
    N_tr, N_va = win_tr.N, win_va.N
    T_ini, T_f, n_y, m = win_tr.T_ini, win_tr.T_f, win_tr.n_y, win_tr.m
    X0 = (win_tr.S_anchor.T - mean) / std
    B0 = np.hstack([np.ones((N_tr, 1)), win_tr.Y_anchor.T])
    QB = np.linalg.solve(B0.T @ B0 + 1e-10 * np.eye(B0.shape[1]), B0.T)

    S_tr_p = win_tr.S_p.reshape(T_ini * N_tr, -1)
    S_va_p = win_va.S_p.reshape(T_ini * N_va, -1)
    return {
        "T_ini": T_ini,
        "T_f": T_f,
        "n_y": n_y,
        "m": m,
        "N_tr": N_tr,
        "N_va": N_va,
        "X0": X0,
        "B0": B0,
        "QB": QB,
        "X_tr_p": (S_tr_p - mean) / std,
        "B_tr_p": np.hstack([np.ones((T_ini * N_tr, 1)), S_tr_p[:, -n_y:]]),
        "X_va_p": (S_va_p - mean) / std,
        "B_va_p": np.hstack([np.ones((T_ini * N_va, 1)), S_va_p[:, -n_y:]]),
        "Y_tr_p_3d": win_tr.Y_p.reshape(T_ini, n_y, N_tr).transpose(0, 2, 1),
        "Y_va_p_3d": win_va.Y_p.reshape(T_ini, n_y, N_va).transpose(0, 2, 1),
        "ones_tr": np.ones((1, N_tr), dtype=np.float64),
        "ones_va": np.ones((1, N_va), dtype=np.float64),
        "Up_tr": win_tr.U_p,
        "Up_va": win_va.U_p,
        "Uf_tr": win_tr.U_f,
        "Uf_va": win_va.U_f,
        "Yf_tr": win_tr.Y_f,
        "Yf_va": win_va.Y_f,
        "y_val_var_sum": float(np.sum((win_va.Y_f - np.mean(win_va.Y_f, axis=1, keepdims=True)) ** 2)),
    }


class KoopmanSubspaceMLPLifter(BaseLifter):
    """Multi-Step Koopman Subspace Predictor MLP (adapted from de Jong, Breschi,
    Schoukens & Lazar, IEEE CDC 2024).

    Directly optimizes a 2-layer tanh MLP observable dictionary phi_theta(s) in R^p
    to minimize multi-step output prediction error of the causal Koopman subspace
    predictor over horizon k = 1..T_f via analytical reverse-mode gradients + L-BFGS-B.
    """

    def __init__(
        self,
        p_dim: int = 4,
        hidden: int = 32,
        max_iter: int = 120,
        weight_decay: float = 1e-3,
        seed: int = 0,
    ):
        self.p_dim = p_dim
        self.hidden = hidden
        self.max_iter = max_iter
        self.weight_decay = weight_decay
        self.seed = seed
        self.name = f"K-SPC-MLP({p_dim})"
        self.p = p_dim

    def _pack(self, W1, b1, W2, lm):
        return np.concatenate([W1.ravel(), b1, W2.ravel(), np.array([lm])])

    def _unpack(self, th: np.ndarray, d_s: int):
        h, p = self.hidden, self.p_dim
        idx = 0
        W1 = th[idx : idx + d_s * h].reshape(d_s, h); idx += d_s * h
        b1 = th[idx : idx + h]; idx += h
        W2 = th[idx : idx + h * p].reshape(h, p); idx += h * p
        lm = float(th[idx])
        return W1, b1, W2, lm

    def _fit_on_dataset_split(
        self,
        ds_parent: TrajectoryDataset,
        T_ini: int,
        T_f: int,
        tau_d: int,
        n_iter: int,
        split_seed: int,
    ):
        win_parent = extract_behavioral_windows(ds_parent, T_ini, T_f, tau_d)
        n_y = win_parent.n_y
        if self.p_dim == 0:
            zfn = lambda S: np.zeros((S.shape[0], 0), dtype=np.float64)
            return zfn, np.zeros(win_parent.S_anchor.shape[0]), np.ones(win_parent.S_anchor.shape[0]), None, None, None, None, None, 0

        ds_1, ds_2 = split_dataset_trajectories(ds_parent, val_fraction=0.5, seed=split_seed, stratify=True)
        win_1 = extract_behavioral_windows(ds_1, T_ini, T_f, tau_d)
        win_2 = extract_behavioral_windows(ds_2, T_ini, T_f, tau_d)

        S_p = win_parent.S_anchor.T
        mean, std = _fit_standardizer(S_p)
        m1, s1 = _fit_standardizer(win_1.S_anchor.T)
        m2, s2 = _fit_standardizer(win_2.S_anchor.T)
        c12 = build_subspace_mlp_cache(win_1, win_2, m1, s1)
        c21 = build_subspace_mlp_cache(win_2, win_1, m2, s2)

        d_s = S_p.shape[1]
        h, p = self.hidden, self.p_dim
        rng = np.random.default_rng(self.seed)
        W1_0 = rng.normal(0.0, np.sqrt(1.0 / d_s), size=(d_s, h))
        b1_0 = rng.uniform(-0.3, 0.3, size=(h,))
        W2_0 = rng.normal(0.0, np.sqrt(1.0 / h) * 0.5, size=(h, p))
        theta0 = self._pack(W1_0, b1_0, W2_0, -4.5)
        bounds = [(None, None)] * (theta0.size - 1) + [(-15.0, 4.0)]
        wd = self.weight_decay

        def obj_and_grad(th: np.ndarray):
            W1, b1, W2, lm = self._unpack(th, d_s)
            try:
                l1, gW1_1, gb1_1, gW2_1, glm_1 = koopman_subspace_mlp_fold_loss_and_grad(
                    W1, b1, W2, lm, c12, eps_w=1e-5
                )
                l2, gW1_2, gb1_2, gW2_2, glm_2 = koopman_subspace_mlp_fold_loss_and_grad(
                    W1, b1, W2, lm, c21, eps_w=1e-5
                )
            except np.linalg.LinAlgError:
                return 1e6, np.zeros_like(th)

            loss = 0.5 * (l1 + l2) + wd * float(np.sum(W1 ** 2) + np.sum(W2 ** 2))
            gW1 = 0.5 * (gW1_1 + gW1_2) + 2.0 * wd * W1
            gb1 = 0.5 * (gb1_1 + gb1_2)
            gW2 = 0.5 * (gW2_1 + gW2_2) + 2.0 * wd * W2
            glm = 0.5 * (glm_1 + glm_2)
            return loss, self._pack(gW1, gb1, gW2, glm)

        res = minimize(
            obj_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": n_iter, "ftol": 1e-10},
        )
        W1, b1, W2, _ = self._unpack(res.x, d_s)
        Phi_raw = np.tanh(((S_p - mean) / std) @ W1 + b1[None, :]) @ W2
        A_orth, W_white = _fit_schur_whitener(Phi_raw, win_parent.Y_anchor.T)
        p_eff = W_white.shape[1]

        def _fn(S: np.ndarray) -> np.ndarray:
            if p_eff == 0:
                return np.zeros((S.shape[0], 0), dtype=np.float64)
            Pr = np.tanh(((S - mean) / std) @ W1 + b1[None, :]) @ W2
            B_loc = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), S[:, -n_y:]])
            return (Pr - B_loc @ A_orth) @ W_white

        return _fn, mean, std, W1, b1, W2, A_orth, W_white, p_eff

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "KoopmanSubspaceMLPLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        self.n_y_ = win_A.n_y

        if self.p_dim == 0:
            self.p = 0
            self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, None, None)
            return self

        fn_A, *_ = self._fit_on_dataset_split(ds_A, T_ini, T_f, tau_d, min(80, self.max_iter), SHARED_SPLIT_SEED + 31)
        fn_B, *_ = self._fit_on_dataset_split(ds_B, T_ini, T_f, tau_d, min(80, self.max_iter), SHARED_SPLIT_SEED + 47)
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, fn_A, fn_B)

        (
            _, self.mean_, self.std_, self.W1_, self.b1_, self.W2_,
            self.A_orth_, self.W_white_, self.p,
        ) = self._fit_on_dataset_split(dataset, T_ini, T_f, tau_d, self.max_iter, SHARED_SPLIT_SEED)
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        if self.p == 0:
            return np.zeros((S.shape[0], 0), dtype=np.float64)
        S_std = (S - self.mean_) / self.std_
        Phi_raw = np.tanh(S_std @ self.W1_ + self.b1_[None, :]) @ self.W2_
        B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), S[:, -self.n_y_ :]])
        return (Phi_raw - B @ self.A_orth_) @ self.W_white_


class DelayKoopmanLifter(BaseLifter):
    """Extended Input-Output Delay-Coordinate DeePC (Shang et al. 2024; Sakib & Pan 2026)."""

    def __init__(self, extra_delays: int = 5):
        self.extra_delays = extra_delays
        self.name = "Delay-Koopman"
        self.p = 0
        self.T_ini_eff_: int = 6
        self.tau_d_eff_: int = 1
        self.is_delay_koopman: bool = True

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "DelayKoopmanLifter":
        base_lags = T_ini + tau_d - 1
        self.T_ini_eff_ = max(base_lags + self.extra_delays, 6)
        self.tau_d_eff_ = 1
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, self.T_ini_eff_, T_f, 1)
        win_B = extract_behavioral_windows(ds_B, self.T_ini_eff_, T_f, 1)
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, None, None)
        self.p = (self.T_ini_eff_ - T_ini) * (win_A.n_y + win_A.m)
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        return np.zeros((S.shape[0], 0), dtype=np.float64)


class KBDeePCLifter(BaseLifter):
    """Fixed-Dictionary Kronecker Bilinear DeePC (adapted from KB-DeePC, Xiong et al. 2025).

    Uses a Schur-whitened degree-2 monomial dictionary paired with full Kronecker
    products v_t = [u_t; z_t (x) u_t] inside the common causal ridge predictor and
    recursive validation / two-pass SQP framework.
    """

    def __init__(self, degree: int = 2):
        self.degree = degree
        self.name = "Fixed-KB-DeePC"
        self.p = 0
        self.p_bil_: int = 0

    def _poly_features(self, S_std: np.ndarray) -> np.ndarray:
        S_safe = 3.5 * np.tanh(S_std / 3.5)
        K, d = S_safe.shape
        feats = []
        for i in range(d):
            for j in range(i, d):
                feats.append(S_safe[:, i] * S_safe[:, j])
        if self.degree >= 3 and d <= 4:
            for i in range(d):
                for j in range(i, d):
                    for k in range(j, d):
                        feats.append(S_safe[:, i] * S_safe[:, j] * S_safe[:, k])
        return np.column_stack(feats) if feats else np.zeros((K, 0), dtype=np.float64)

    def _fit_kb_on_windows(self, win: BehavioralWindows):
        S_tr = win.S_anchor.T
        mean, std = _fit_standardizer(S_tr)
        Phi_raw = self._poly_features((S_tr - mean) / std)
        A_orth, W_white = _fit_schur_whitener(Phi_raw, win.Y_anchor.T)
        p_eff = W_white.shape[1]
        n_y = win.n_y
        d_s = S_tr.shape[1]
        inv_35_std = 1.0 / (3.5 * std)
        inv_std = 1.0 / std
        i2, j2 = np.triu_indices(d_s)
        eye_d = np.eye(d_s, dtype=np.float64)
        has_deg3 = (self.degree >= 3 and d_s <= 4)
        idx3 = [
            (i, j, k)
            for i in range(d_s)
            for j in range(i, d_s)
            for k in range(j, d_s)
        ] if has_deg3 else []
        A_y_T = (A_orth[1:, :] @ W_white).T

        def _features_and_derivs(S: np.ndarray):
            K = S.shape[0]
            th = np.tanh((S - mean) * inv_35_std)
            a = 3.5 * th
            da = (1.0 - th * th) * inv_std
            raw2 = a[:, i2] * a[:, j2]
            draw2 = (a[:, j2, None] * eye_d[i2] + a[:, i2, None] * eye_d[j2]) * da[:, None, :]
            if has_deg3:
                r3_cols, dr3_cols = [], []
                for (ii, jj, kk) in idx3:
                    r3_cols.append(a[:, ii] * a[:, jj] * a[:, kk])
                    dr3_cols.append(
                        ((a[:, jj] * a[:, kk])[:, None] * eye_d[ii]
                         + (a[:, ii] * a[:, kk])[:, None] * eye_d[jj]
                         + (a[:, ii] * a[:, jj])[:, None] * eye_d[kk]) * da
                    )
                raw = np.hstack([raw2, np.column_stack(r3_cols)])
                draw = np.concatenate([draw2, np.stack(dr3_cols, axis=1)], axis=1)
            else:
                raw, draw = raw2, draw2

            if p_eff == 0:
                return a, da, np.zeros((K, 0), dtype=np.float64), np.zeros((K, 0, d_s), dtype=np.float64)
            B_anc = np.column_stack((np.ones(K, dtype=np.float64), S[:, -n_y:]))
            lift = (raw - B_anc @ A_orth) @ W_white
            jac = np.einsum("mp,kmd->kpd", W_white, draw)
            jac[:, :, -n_y:] -= A_y_T[None, :, :]
            return a, da, lift, jac

        def _state_fn(S: np.ndarray) -> np.ndarray:
            if p_eff == 0:
                return np.zeros((S.shape[0], 0), dtype=np.float64)
            Pr = self._poly_features((S - mean) / std)
            B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), S[:, -n_y:]])
            return (Pr - B @ A_orth) @ W_white

        def _state_vj(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            _, _, lift, jac = _features_and_derivs(S)
            return lift, jac

        def _bil_fn(S: np.ndarray) -> np.ndarray:
            S_s = 3.5 * np.tanh((S - mean) * inv_35_std)
            return np.hstack([S_s, _state_fn(S)])

        def _bil_vj(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            a, da, lift, jac = _features_and_derivs(S)
            da_full = da[:, None, :] * eye_d[None, :, :]
            return np.hstack([a, lift]), np.concatenate([da_full, jac], axis=1)

        _state_fn.value_and_jac = _state_vj  # type: ignore[attr-defined]
        _bil_fn.value_and_jac = _bil_vj  # type: ignore[attr-defined]
        return _state_fn, _bil_fn, mean, std, A_orth, W_white, p_eff

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "KBDeePCLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        st_A, bil_A, *_ = self._fit_kb_on_windows(win_A)
        st_B, bil_B, *_ = self._fit_kb_on_windows(win_B)

        # Tune mu_ via strictly fold-independent recursive multi-step CV
        mu_grid = np.logspace(-6, 2, 17)
        self.mu_, _ = symmetric_tune_deepc_mu(win_A, win_B, st_A, st_B, mu_grid=mu_grid, bil_A=bil_A, bil_B=bil_B)

        self._st_full, self.bil_fn, self.mean_, self.std_, self.A_orth_, self.W_white_, self.p = self._fit_kb_on_windows(win_all)
        self.n_y_ = win_all.n_y
        self.p_bil_ = win_all.S_anchor.shape[0] + self.p
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        return self._st_full(S)

    def value_and_jac(self, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._st_full.value_and_jac(S)  # type: ignore[attr-defined]


class RoKDeePCController:
    """Two-pass Gauss-Newton SQP controller for Causal Kernel-DeePC (adapted from
    Huang, Lygeros & Dorfler, IEEE TCST 2024).

    Uses identical OSQP tolerances (eps_abs=eps_rel=1e-7, max_iter=4000) and
    unconstrained Newton check as LiftedDeePCController so timing comparisons
    are strictly symmetric.
    """

    def __init__(
        self,
        rok_lifter: "RoKDeePCLifter",
        u_min: np.ndarray,
        u_max: np.ndarray,
        config: DeePCConfig,
        sqp_iters: int = 2,
    ):
        self.rok = rok_lifter
        self.T_ini = rok_lifter.T_ini_
        self.T_f = rok_lifter.T_f_
        self.tau_d = rok_lifter.tau_d_
        self.m = rok_lifter.m_
        self.n_y = rok_lifter.n_y_
        self.config = config
        self.sqp_iters = sqp_iters
        self.u_min = np.asarray(u_min, dtype=np.float64).reshape(-1)
        self.u_max = np.asarray(u_max, dtype=np.float64).reshape(-1)
        self.n_uf = self.T_f * self.m

        self.Q_mat = np.tile(config.Q_diag, self.T_f)
        self.R_mat = np.tile(config.R_diag, self.T_f)
        self.R_du_diag = (
            np.zeros(self.m, dtype=np.float64)
            if config.R_du_diag is None
            else np.asarray(config.R_du_diag, dtype=np.float64)
        )
        D_u = np.eye(self.n_uf, dtype=np.float64)
        for k in range(1, self.T_f):
            D_u[k * self.m : (k + 1) * self.m, (k - 1) * self.m : k * self.m] = -np.eye(self.m)
        self.D_u = D_u
        self.R_du_full = np.tile(self.R_du_diag, self.T_f)
        self._P_u_reg = np.diag(self.R_mat)
        if np.any(self.R_du_diag > 0):
            self._P_u_reg = self._P_u_reg + (self.D_u.T * self.R_du_full[None, :]) @ self.D_u
        self._u_min_tile = np.tile(self.u_min, self.T_f)
        self._u_max_tile = np.tile(self.u_max, self.T_f)
        self._I_box = sp.eye(self.n_uf, format="csc")
        self._u_nom_prev: Optional[np.ndarray] = None

        r_idx, c_idx, ptr = [], [], [0]
        for j_col in range(self.n_uf):
            for i_row in range(j_col + 1):
                r_idx.append(i_row)
                c_idx.append(j_col)
            ptr.append(len(r_idx))
        self._triu_r = np.array(r_idx, dtype=np.intp)
        self._triu_c = np.array(c_idx, dtype=np.intp)
        self._csc_indices = np.array(r_idx, dtype=np.int32)
        self._csc_indptr = np.array(ptr, dtype=np.int32)

        w0_ini = self.rok.w_mean_[: self.rok.n_ini_]
        u0_nom = self.rok.w_mean_[self.rok.n_ini_ :]
        _, J0_init = self.rok.predict_and_jacobian_single(w0_ini, u0_nom)
        P0 = (J0_init.T * self.Q_mat[None, :]) @ J0_init + self._P_u_reg
        P0_sym = 0.5 * (P0 + P0.T) * 2.0 + 1e-9 * np.eye(self.n_uf)
        P0_csc = sp.csc_matrix(
            (P0_sym[self._triu_r, self._triu_c], self._csc_indices, self._csc_indptr),
            shape=(self.n_uf, self.n_uf),
        )
        solver0 = osqp.OSQP()
        solver0.setup(
            P=P0_csc,
            q=np.zeros(self.n_uf, dtype=np.float64),
            A=self._I_box,
            l=self._u_min_tile,
            u=self._u_max_tile,
            verbose=False,
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=4000,
            polish=False,
        )
        self._solver_sqp = solver0
        self._u_ss_cache: dict = {}
        self.last_sqp_passes: int = 0
        self.last_sqp_backtracks: int = 0
        self._y_tr_min = np.min(self.rok.w_mean_[self.rok.n_ini_ - self.n_y : self.rok.n_ini_])
        self._y_lo = self.rok.w_mean_[self.rok.n_ini_ - self.n_y : self.rok.n_ini_] - 2.5 * self.rok.w_std_[self.rok.n_ini_ - self.n_y : self.rok.n_ini_]
        self._y_hi = self.rok.w_mean_[self.rok.n_ini_ - self.n_y : self.rok.n_ini_] + 2.5 * self.rok.w_std_[self.rok.n_ini_ - self.n_y : self.rok.n_ini_]

    def compute_steady_state_input(self, r_vec: np.ndarray) -> np.ndarray:
        """Compute steady-state input target u_ref in [u_min, u_max] from the learned 1-step kernel map."""
        key = tuple(np.round(r_vec, 5))
        if key in self._u_ss_cache:
            return self._u_ss_cache[key]
        Q_d = np.asarray(self.config.Q_diag, dtype=np.float64)
        R_d = np.asarray(self.config.R_diag, dtype=np.float64)
        free_y = np.where(Q_d <= 0.0)[0]
        n_fy = free_y.size
        bounds = [(float(self._y_lo[i]), float(self._y_hi[i])) for i in free_y] + [
            (float(self.u_min[j]), float(self.u_max[j])) for j in range(self.m)
        ]
        y_base = r_vec.copy()
        y_mean_ref = self.rok.w_mean_[self.rok.n_ini_ - self.n_y : self.rok.n_ini_]

        def _obj(theta: np.ndarray) -> float:
            y_eq = y_base.copy()
            if n_fy > 0:
                y_eq[free_y] = theta[:n_fy]
            u_eq = theta[n_fy:]
            u_ini = np.tile(u_eq, self.T_ini - 1) if self.T_ini > 1 else np.zeros(0, dtype=np.float64)
            w_ini = np.concatenate([u_ini, np.tile(y_eq, self.T_ini)])
            u_f = np.tile(u_eq, self.T_f)
            y_pred_1 = self.rok.predict_single(w_ini, u_f)[: self.n_y]
            return float(np.sum((y_pred_1 - y_eq) ** 2) + 1e-5 * np.sum(R_d * (u_eq ** 2)))

        x0 = np.concatenate([y_mean_ref[free_y], np.zeros(self.m, dtype=np.float64)])
        res_opt = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 30, "ftol": 1e-10})
        u_ss = np.clip(res_opt.x[n_fy:], self.u_min, self.u_max) if np.all(np.isfinite(res_opt.x)) else np.zeros(self.m)
        self._u_ss_cache[key] = u_ss
        return u_ss

    def solve(
        self,
        y_hist: np.ndarray,
        u_hist: np.ndarray,
        y_ref: np.ndarray,
        u_prev: Optional[np.ndarray] = None,
        y_nom_prev: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_ini = y_hist[-self.T_ini :].reshape(-1)
        u_ini = u_hist[-(self.T_ini - 1) :].reshape(-1) if self.T_ini > 1 else np.zeros((0,), dtype=np.float64)
        w_ini = np.concatenate([u_ini, y_ini])
        y_ref_flat = y_ref.reshape(-1)
        if u_prev is None:
            u_prev = u_hist[-1] if u_hist.shape[0] > 0 else np.zeros(self.m, dtype=np.float64)

        q_du = np.zeros(self.n_uf, dtype=np.float64)
        if np.any(self.R_du_diag > 0):
            e_prev = np.zeros(self.n_uf, dtype=np.float64)
            e_prev[: self.m] = u_prev
            q_du = -2.0 * (self.D_u.T @ (self.R_du_full * e_prev))

        if self.config.use_centered_cost:
            u_ref_seq = np.stack([self.compute_steady_state_input(y_ref[k]) for k in range(self.T_f)], axis=0)
            q_u_center = -2.0 * (self.R_mat * u_ref_seq.reshape(-1))
        else:
            q_u_center = np.zeros(self.n_uf, dtype=np.float64)
        q_base = q_du + q_u_center

        if self._u_nom_prev is not None:
            u_nom = np.vstack([self._u_nom_prev[1:], self._u_nom_prev[-1:]]).reshape(-1)
        else:
            u_nom = np.clip(np.tile(u_prev, self.T_f), self._u_min_tile, self._u_max_tile)

        def _true_cost(u_vec: np.ndarray, y_pred: np.ndarray) -> float:
            err = y_pred - y_ref_flat
            return float(np.sum(self.Q_mat * (err ** 2)) + u_vec @ (self._P_u_reg @ u_vec) + q_base @ u_vec)

        y_cur, J_cur = self.rok.predict_and_jacobian_single(w_ini, u_nom)
        cur_cost = _true_cost(u_nom, y_cur)
        passes_run = 0
        backtracks_run = 0

        for it in range(max(1, self.sqp_iters)):
            passes_run += 1
            if it > 0:
                y_cur, J_cur = self.rok.predict_and_jacobian_single(w_ini, u_nom)
            y_lin_0 = y_cur - J_cur @ u_nom
            err_0 = y_lin_0 - y_ref_flat
            P = (J_cur.T * self.Q_mat[None, :]) @ J_cur + self._P_u_reg
            P_sym = 0.5 * (P + P.T) * 2.0 + 1e-9 * np.eye(self.n_uf)
            q = 2.0 * (J_cur.T @ (self.Q_mat * err_0)) + q_base

            u_unc = -np.linalg.solve(P_sym, q)
            if np.all(u_unc >= self._u_min_tile) and np.all(u_unc <= self._u_max_tile):
                u_cand = u_unc
            else:
                px_vals = P_sym[self._triu_r, self._triu_c]
                self._solver_sqp.update(Px=px_vals, q=q)
                self._solver_sqp.warm_start(x=u_nom)
                res = self._solver_sqp.solve()
                if res.x is None or res.info.status_val not in (1, 2) or res.info.iter > 600 or not np.all(np.isfinite(res.x)):
                    P_csc = sp.csc_matrix(
                        (px_vals, self._csc_indices, self._csc_indptr),
                        shape=(self.n_uf, self.n_uf),
                    )
                    solver = osqp.OSQP()
                    solver.setup(
                        P=P_csc,
                        q=q,
                        A=self._I_box,
                        l=self._u_min_tile,
                        u=self._u_max_tile,
                        verbose=False,
                        eps_abs=1e-7,
                        eps_rel=1e-7,
                        max_iter=4000,
                        polish=False,
                    )
                    res = solver.solve()
                    self._solver_sqp = solver
                u_cand = res.x if (res.x is not None and np.all(np.isfinite(res.x))) else u_unc
                u_cand = np.clip(u_cand, self._u_min_tile, self._u_max_tile)

            if np.max(np.abs(u_cand - u_nom)) <= 1e-6:
                u_nom = u_cand
                break

            accepted = False
            for alpha in (1.0, 0.5, 0.25):
                u_try = (1.0 - alpha) * u_nom + alpha * u_cand
                y_try = self.rok.predict_single(w_ini, u_try)
                c_try = _true_cost(u_try, y_try)
                if c_try <= cur_cost + 1e-9:
                    if alpha < 1.0:
                        backtracks_run += 1
                    u_nom, y_cur, cur_cost = u_try, y_try, c_try
                    accepted = True
                    break
            if not accepted:
                break

        self.last_sqp_passes = passes_run
        self.last_sqp_backtracks = backtracks_run
        u_f = u_nom.reshape(self.T_f, self.m)
        self._u_nom_prev = u_f.copy()
        return u_f[0].copy(), u_f, y_cur.reshape(self.T_f, self.n_y)


class RoKDeePCLifter(BaseLifter):
    """Causal Kernel-DeePC (adapted from RoKDeePC, Huang, Lygeros & Dorfler, IEEE TCST 2024).

    Applies a composite Linear + Gaussian RBF kernel to w_k = [u_ini; y_ini; u_{f, 1:k}]
    at each horizon step k = 1..T_f, tuning (beta_lin, ell_scale, lambda_K) via the
    shared 2-fold trajectory validation split.
    """

    def __init__(self):
        self.name = "Causal Kernel-DeePC"
        self.p = 0
        self.is_rokdeepc: bool = True

    @staticmethod
    def _kernel_eval(W_tr_s: np.ndarray, W_ev_s: np.ndarray, beta_lin: float, ell: float) -> np.ndarray:
        d = W_tr_s.shape[1]
        tr_norm2 = np.sum(W_tr_s ** 2, axis=1)[None, :]
        ev_norm2 = np.sum(W_ev_s ** 2, axis=1)[:, None]
        dot = W_ev_s @ W_tr_s.T
        r2 = np.maximum(0.0, ev_norm2 + tr_norm2 - 2.0 * dot)
        K_rbf = np.exp(-r2 / (2.0 * ell ** 2))
        return beta_lin * (dot / max(1, d)) + (1.0 - beta_lin) * K_rbf

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "RoKDeePCLifter":
        T_ini_eff = max(T_ini, tau_d)
        self.T_ini_ = T_ini_eff
        self.T_f_ = T_f
        self.tau_d_ = 1
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini_eff, T_f, 1)
        win_B = extract_behavioral_windows(ds_B, T_ini_eff, T_f, 1)
        win_all = extract_behavioral_windows(dataset, T_ini_eff, T_f, 1)

        self.m_ = win_all.m
        self.n_y_ = win_all.n_y
        self.p = win_all.N

        W_A = np.vstack([win_A.U_p, win_A.Y_p, win_A.U_f]).T
        W_B = np.vstack([win_B.U_p, win_B.Y_p, win_B.U_f]).T
        mA, sA = _fit_standardizer(W_A)
        mB, sB = _fit_standardizer(W_B)
        W_A_sA, W_B_sA = (W_A - mA) / sA, (W_B - mA) / sA
        W_B_sB, W_A_sB = (W_B - mB) / sB, (W_A - mB) / sB

        n_ini = win_A.U_p.shape[0] + win_A.Y_p.shape[0]
        ym_A = np.mean(win_A.Y_f, axis=1, keepdims=True)
        ym_B = np.mean(win_B.Y_f, axis=1, keepdims=True)

        best_cfg = (0.2, 1.5, 1e-2)
        best_nmse = np.inf
        k_probe = sorted(set([1, max(1, T_f // 2), T_f]))

        for beta_lin in (0.05, 0.30):
            for ell_sc in (1.0, 2.0):
                eigs_AB, K_AB, eigs_BA, K_BA = {}, {}, {}, {}
                for k in k_probe:
                    dk = n_ini + k * self.m_
                    ell = ell_sc * np.sqrt(dk)
                    K_aa = self._kernel_eval(W_A_sA[:, :dk], W_A_sA[:, :dk], beta_lin, ell)
                    eigs_AB[k] = np.linalg.eigh(0.5 * (K_aa + K_aa.T))
                    K_AB[k] = self._kernel_eval(W_A_sA[:, :dk], W_B_sA[:, :dk], beta_lin, ell)

                    K_bb = self._kernel_eval(W_B_sB[:, :dk], W_B_sB[:, :dk], beta_lin, ell)
                    eigs_BA[k] = np.linalg.eigh(0.5 * (K_bb + K_bb.T))
                    K_BA[k] = self._kernel_eval(W_B_sB[:, :dk], W_A_sB[:, :dk], beta_lin, ell)

                for lam_k in (1e-4, 1e-2, 1e-1, 1.0):
                    err_B = var_B = err_A = var_A = 0.0
                    for k in k_probe:
                        r0, r1 = (k - 1) * self.n_y_, k * self.n_y_
                        evA, VA = eigs_AB[k]
                        Ak_A = ((win_A.Y_f[r0:r1] - ym_A[r0:r1]) @ VA) @ (np.diag(1.0 / np.maximum(evA + lam_k, 1e-10)) @ VA.T)
                        Yp_B = ym_A[r0:r1] + Ak_A @ K_AB[k].T
                        YB_k = win_B.Y_f[r0:r1]
                        err_B += float(np.sum((YB_k - Yp_B) ** 2))
                        var_B += float(np.sum((YB_k - np.mean(YB_k, axis=1, keepdims=True)) ** 2))

                        evB, VB = eigs_BA[k]
                        Ak_B = ((win_B.Y_f[r0:r1] - ym_B[r0:r1]) @ VB) @ (np.diag(1.0 / np.maximum(evB + lam_k, 1e-10)) @ VB.T)
                        Yp_A = ym_B[r0:r1] + Ak_B @ K_BA[k].T
                        YA_k = win_A.Y_f[r0:r1]
                        err_A += float(np.sum((YA_k - Yp_A) ** 2))
                        var_A += float(np.sum((YA_k - np.mean(YA_k, axis=1, keepdims=True)) ** 2))

                    nmse = 0.5 * (err_B / (var_B + 1e-12) + err_A / (var_A + 1e-12))
                    if np.isfinite(nmse) and nmse < best_nmse:
                        best_nmse = nmse
                        best_cfg = (beta_lin, ell_sc, lam_k)

        self.beta_lin_, self.ell_sc_, self.mu_ = best_cfg

        W_all = np.vstack([win_all.U_p, win_all.Y_p, win_all.U_f]).T
        self.w_mean_, self.w_std_ = _fit_standardizer(W_all)
        self.W_all_s_ = (W_all - self.w_mean_) / self.w_std_
        self.n_ini_ = n_ini
        self.y_mean_all_ = np.mean(win_all.Y_f, axis=1)
        self.dual_A_: List[np.ndarray] = []
        self.ell_list_: List[float] = []

        for k in range(1, T_f + 1):
            dk = n_ini + k * self.m_
            ell = self.ell_sc_ * np.sqrt(dk)
            self.ell_list_.append(ell)
            K_tt = self._kernel_eval(self.W_all_s_[:, :dk], self.W_all_s_[:, :dk], self.beta_lin_, ell)
            K_reg = 0.5 * (K_tt + K_tt.T) + self.mu_ * np.eye(win_all.N, dtype=np.float64)
            r0, r1 = (k - 1) * self.n_y_, k * self.n_y_
            Yc = win_all.Y_f[r0:r1] - self.y_mean_all_[r0:r1, None]
            A_k = np.linalg.solve(K_reg, Yc.T).T
            self.dual_A_.append(A_k)
        return self

    def predict_open_loop(self, win_eval: BehavioralWindows) -> np.ndarray:
        """Predict multi-step outputs using only past history (U_p, Y_p) and prescribed U_f."""
        N_ev = win_eval.U_f.shape[1]
        W_ev = np.vstack([win_eval.U_p, win_eval.Y_p, win_eval.U_f]).T
        W_ev_s = (W_ev - self.w_mean_) / self.w_std_
        Y_pred = np.zeros((self.T_f_ * self.n_y_, N_ev), dtype=np.float64)
        for k in range(1, self.T_f_ + 1):
            dk = self.n_ini_ + k * self.m_
            K_ev = self._kernel_eval(self.W_all_s_[:, :dk], W_ev_s[:, :dk], self.beta_lin_, self.ell_list_[k - 1])
            r0, r1 = (k - 1) * self.n_y_, k * self.n_y_
            Y_pred[r0:r1] = self.y_mean_all_[r0:r1, None] + self.dual_A_[k - 1] @ K_ev.T
        return Y_pred

    def predict_single(self, w_ini: np.ndarray, u_f: np.ndarray) -> np.ndarray:
        w_full = np.concatenate([w_ini, u_f])
        w_s = (w_full - self.w_mean_) / self.w_std_
        y_out = self.y_mean_all_.copy()
        for k in range(1, self.T_f_ + 1):
            dk = self.n_ini_ + k * self.m_
            ell = self.ell_list_[k - 1]
            diff = self.W_all_s_[:, :dk] - w_s[None, :dk]
            r2 = np.sum(diff ** 2, axis=1)
            k_vec = self.beta_lin_ * ((self.W_all_s_[:, :dk] @ w_s[:dk]) / dk) + (1.0 - self.beta_lin_) * np.exp(-r2 / (2.0 * ell ** 2))
            r0, r1 = (k - 1) * self.n_y_, k * self.n_y_
            y_out[r0:r1] += self.dual_A_[k - 1] @ k_vec
        return y_out

    def predict_and_jacobian_single(self, w_ini: np.ndarray, u_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w_full = np.concatenate([w_ini, u_f])
        w_s = (w_full - self.w_mean_) / self.w_std_
        y_out = self.y_mean_all_.copy()
        J = np.zeros((self.T_f_ * self.n_y_, self.T_f_ * self.m_), dtype=np.float64)
        inv_u_std_all = 1.0 / self.w_std_[self.n_ini_ :]

        for k in range(1, self.T_f_ + 1):
            uk_len = k * self.m_
            dk = self.n_ini_ + uk_len
            ell = self.ell_list_[k - 1]
            W_sub = self.W_all_s_[:, :dk]
            w_sub = w_s[:dk]
            diff = w_sub[None, :] - W_sub
            r2 = np.sum(diff ** 2, axis=1)
            rbf = np.exp(-r2 / (2.0 * ell ** 2))
            k_vec = self.beta_lin_ * ((W_sub @ w_sub) / dk) + (1.0 - self.beta_lin_) * rbf

            r0, r1 = (k - 1) * self.n_y_, k * self.n_y_
            A_k = self.dual_A_[k - 1]
            y_out[r0:r1] += A_k @ k_vec

            Wu_sub = self.W_all_s_[:, self.n_ini_ : dk]
            diff_u = diff[:, self.n_ini_ :]
            dk_dwu = (self.beta_lin_ / dk) * Wu_sub - ((1.0 - self.beta_lin_) / (ell ** 2)) * (rbf[:, None] * diff_u)
            J[r0:r1, :uk_len] = (A_k @ dk_dwu) * inv_u_std_all[None, :uk_len]

        return y_out, J

    def make_controller(self, u_min: np.ndarray, u_max: np.ndarray, config: DeePCConfig) -> RoKDeePCController:
        return RoKDeePCController(self, u_min=u_min, u_max=u_max, config=config)


def _eval_sindy_library_and_jac(
    S: np.ndarray,
    U: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    u_mean: np.ndarray,
    u_std: np.ndarray,
    poly_degree: int,
    include_trig: bool,
    include_joint: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate standardized discrete-time SINDy library Theta(s, u) and exact analytical Jacobians
    (dTheta/dS, dTheta/dU) of shapes (K, D), (K, D, d_s), (K, D, m).
    """
    K, d_s = S.shape
    m = U.shape[1]
    inv_s = 1.0 / s_std
    inv_u = 1.0 / u_std
    Sn = (S - s_mean[None, :]) * inv_s[None, :]
    Un = (U - u_mean[None, :]) * inv_u[None, :]

    cols: List[np.ndarray] = [np.ones((K, 1), dtype=np.float64)]
    dS_cols: List[np.ndarray] = [np.zeros((K, 1, d_s), dtype=np.float64)]
    dU_cols: List[np.ndarray] = [np.zeros((K, 1, m), dtype=np.float64)]

    # Linear state Sn and linear input Un
    cols.append(Sn)
    jS_lin = np.zeros((K, d_s, d_s), dtype=np.float64)
    for i in range(d_s):
        jS_lin[:, i, i] = inv_s[i]
    dS_cols.append(jS_lin)
    dU_cols.append(np.zeros((K, d_s, m), dtype=np.float64))

    cols.append(Un)
    dS_cols.append(np.zeros((K, m, d_s), dtype=np.float64))
    jU_lin = np.zeros((K, m, m), dtype=np.float64)
    for j in range(m):
        jU_lin[:, j, j] = inv_u[j]
    dU_cols.append(jU_lin)

    # Polynomial state terms (deg 2..poly_degree)
    deg_cap = min(poly_degree, 2 if d_s > 4 else poly_degree)
    for deg in range(2, deg_cap + 1):
        combos = list(combinations_with_replacement(range(d_s), deg))
        nc = len(combos)
        F = np.ones((K, nc), dtype=np.float64)
        JS = np.zeros((K, nc, d_s), dtype=np.float64)
        for ci, idx in enumerate(combos):
            for a in idx:
                F[:, ci] *= Sn[:, a]
            counts: dict = {}
            for a in idx:
                counts[a] = counts.get(a, 0) + 1
            for a, cnt in counts.items():
                prod = np.full(K, float(cnt) * inv_s[a], dtype=np.float64)
                for b, cnt_b in counts.items():
                    pw = cnt_b - 1 if b == a else cnt_b
                    if pw > 0:
                        prod *= Sn[:, b] ** pw
                JS[:, ci, a] = prod
        cols.append(F)
        dS_cols.append(JS)
        dU_cols.append(np.zeros((K, nc, m), dtype=np.float64))

    if include_trig:
        # sin(S) and cos(S) on raw S (matching physical angles) plus sin(Sn), cos(Sn)
        sin_S = np.sin(S)
        cos_S = np.cos(S)
        cols.extend([sin_S, cos_S])
        JS_sin = np.zeros((K, d_s, d_s), dtype=np.float64)
        JS_cos = np.zeros((K, d_s, d_s), dtype=np.float64)
        for i in range(d_s):
            JS_sin[:, i, i] = cos_S[:, i]
            JS_cos[:, i, i] = -sin_S[:, i]
        dS_cols.extend([JS_sin, JS_cos])
        dU_cols.extend([np.zeros((K, d_s, m), dtype=np.float64), np.zeros((K, d_s, m), dtype=np.float64)])

    if include_joint:
        # Bilinear state-input Sn_i * Un_j and quadratic input Un_i * Un_j
        nc_bil = d_s * m
        F_bil = np.empty((K, nc_bil), dtype=np.float64)
        JS_bil = np.zeros((K, nc_bil, d_s), dtype=np.float64)
        JU_bil = np.zeros((K, nc_bil, m), dtype=np.float64)
        ci = 0
        for i in range(d_s):
            for j in range(m):
                F_bil[:, ci] = Sn[:, i] * Un[:, j]
                JS_bil[:, ci, i] = inv_s[i] * Un[:, j]
                JU_bil[:, ci, j] = Sn[:, i] * inv_u[j]
                ci += 1
        cols.append(F_bil)
        dS_cols.append(JS_bil)
        dU_cols.append(JU_bil)

        u2_combos = list(combinations_with_replacement(range(m), 2))
        nc_u2 = len(u2_combos)
        F_u2 = np.empty((K, nc_u2), dtype=np.float64)
        JU_u2 = np.zeros((K, nc_u2, m), dtype=np.float64)
        for ci, (a, b) in enumerate(u2_combos):
            F_u2[:, ci] = Un[:, a] * Un[:, b]
            if a == b:
                JU_u2[:, ci, a] = 2.0 * Un[:, a] * inv_u[a]
            else:
                JU_u2[:, ci, a] = Un[:, b] * inv_u[a]
                JU_u2[:, ci, b] = Un[:, a] * inv_u[b]
        cols.append(F_u2)
        dS_cols.append(np.zeros((K, nc_u2, d_s), dtype=np.float64))
        dU_cols.append(JU_u2)

    Theta = np.hstack(cols)
    dTheta_dS = np.concatenate(dS_cols, axis=1)
    dTheta_dU = np.concatenate(dU_cols, axis=1)
    return Theta, dTheta_dS, dTheta_dU


def _stlsq_fit(Theta: np.ndarray, Y_next: np.ndarray, lam: float, ridge: float = 1e-6, n_iters: int = 8) -> np.ndarray:
    """Sequentially Thresholded Least Squares (STLSQ, Brunton et al. 2016; Kaiser et al. 2018)."""
    D = Theta.shape[1]
    n_y = Y_next.shape[1]
    col_norms = np.linalg.norm(Theta, axis=0) / np.sqrt(max(1, Theta.shape[0]))
    col_norms = np.where(col_norms < 1e-12, 1.0, col_norms)
    Th_n = Theta / col_norms[None, :]
    G = Th_n.T @ Th_n + ridge * np.eye(D, dtype=np.float64)
    Xi = np.linalg.solve(G, Th_n.T @ Y_next)  # (D, n_y)

    if lam > 0.0:
        for _ in range(n_iters):
            small = np.abs(Xi) < lam
            Xi[small] = 0.0
            for j in range(n_y):
                big = ~small[:, j]
                if not np.any(big):
                    big[0] = True
                Th_b = Th_n[:, big]
                G_b = Th_b.T @ Th_b + ridge * np.eye(int(np.sum(big)), dtype=np.float64)
                Xi[big, j] = np.linalg.solve(G_b, Th_b.T @ Y_next[:, j])
    return Xi / col_norms[:, None]


class SINDyMPCController:
    """Analytical-Jacobian SQP / Converged NMPC controller for discrete-time SINDy-MPC."""

    def __init__(
        self,
        sindy: "SINDyMPCLifter",
        u_min: np.ndarray,
        u_max: np.ndarray,
        config: DeePCConfig,
    ):
        self.sindy = sindy
        self.T_ini = sindy.T_ini_
        self.T_f = sindy.T_f_
        self.tau_d = sindy.tau_d_
        self.m = sindy.m_
        self.n_y = sindy.n_y_
        self.config = config
        self.u_min = np.asarray(u_min, dtype=np.float64).reshape(-1)
        self.u_max = np.asarray(u_max, dtype=np.float64).reshape(-1)
        self.Q_mat = np.tile(config.Q_diag, self.T_f)
        self.R_mat = np.tile(config.R_diag, self.T_f)
        self.R_du_diag = (
            np.zeros(self.m, dtype=np.float64)
            if config.R_du_diag is None
            else np.asarray(config.R_du_diag, dtype=np.float64)
        )
        self.n_uf = self.T_f * self.m
        D_u = np.eye(self.n_uf, dtype=np.float64)
        for k in range(1, self.T_f):
            D_u[k * self.m : (k + 1) * self.m, (k - 1) * self.m : k * self.m] = -np.eye(self.m)
        self.D_u = D_u
        self.R_du_full = np.tile(self.R_du_diag, self.T_f)
        self._P_u_reg = np.diag(self.R_mat)
        if np.any(self.R_du_diag > 0):
            self._P_u_reg = self._P_u_reg + (self.D_u.T * self.R_du_full[None, :]) @ self.D_u
        self._u_min_tile = np.tile(self.u_min, self.T_f)
        self._u_max_tile = np.tile(self.u_max, self.T_f)
        self._I_box = sp.eye(self.n_uf, format="csc")
        self._u_nom_prev: Optional[np.ndarray] = None
        self._u_ss_cache: dict = {}
        self.last_sqp_passes: int = 0
        self.last_sqp_backtracks: int = 0
        self.p_v_extra = 0

        r_idx, c_idx, ptr = [], [], [0]
        for j_col in range(self.n_uf):
            for i_row in range(j_col + 1):
                r_idx.append(i_row)
                c_idx.append(j_col)
            ptr.append(len(r_idx))
        self._triu_r = np.array(r_idx, dtype=np.intp)
        self._triu_c = np.array(c_idx, dtype=np.intp)
        self._csc_indices = np.array(r_idx, dtype=np.int32)
        self._csc_indptr = np.array(ptr, dtype=np.int32)

        s0 = self.sindy.s_mean_[None, :]
        u0 = np.zeros(self.n_uf, dtype=np.float64)
        _, J0 = self.sindy.rollout_and_jac_single(s0, u0)
        P0 = (J0.T * self.Q_mat[None, :]) @ J0 + self._P_u_reg
        P0_sym = 0.5 * (P0 + P0.T) * 2.0 + 1e-9 * np.eye(self.n_uf)
        solver0 = osqp.OSQP()
        solver0.setup(
            P=sp.csc_matrix((P0_sym[self._triu_r, self._triu_c], self._csc_indices, self._csc_indptr), shape=(self.n_uf, self.n_uf)),
            q=np.zeros(self.n_uf, dtype=np.float64),
            A=self._I_box,
            l=self._u_min_tile,
            u=self._u_max_tile,
            verbose=False,
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=4000,
            polish=False,
        )
        self._solver_sqp = solver0

    def compute_steady_state_input(self, r_vec: np.ndarray) -> np.ndarray:
        key = tuple(np.round(r_vec, 5))
        if key in self._u_ss_cache:
            return self._u_ss_cache[key]
        Q_d = np.asarray(self.config.Q_diag, dtype=np.float64)
        R_d = np.asarray(self.config.R_diag, dtype=np.float64)
        free_y = np.where(Q_d <= 0.0)[0]
        n_fy = free_y.size
        bounds = [(float(self.sindy.y_tr_min_[i]), float(self.sindy.y_tr_max_[i])) for i in free_y] + [
            (float(self.u_min[j]), float(self.u_max[j])) for j in range(self.m)
        ]
        y_base = r_vec.copy()

        def _obj(theta: np.ndarray) -> float:
            y_eq = y_base.copy()
            if n_fy > 0:
                y_eq[free_y] = theta[:n_fy]
            u_eq = theta[n_fy:]
            s_eq = np.tile(y_eq, self.tau_d)[None, :]
            y_nxt = self.sindy.predict_1step(s_eq, u_eq[None, :])[0]
            return float(np.sum((y_nxt - y_eq) ** 2) + 1e-5 * np.sum(R_d * (u_eq ** 2)))

        x0 = np.concatenate([self.sindy.y_tr_mean_[free_y], np.zeros(self.m, dtype=np.float64)])
        res_opt = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40, "ftol": 1e-11})
        u_ss = np.clip(res_opt.x[n_fy:], self.u_min, self.u_max) if np.all(np.isfinite(res_opt.x)) else np.zeros(self.m)
        self._u_ss_cache[key] = u_ss
        return u_ss

    def solve(
        self,
        y_hist: np.ndarray,
        u_hist: np.ndarray,
        y_ref: np.ndarray,
        u_prev: Optional[np.ndarray] = None,
        y_nom_prev: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_t = y_hist[-self.tau_d :].reshape(1, -1)
        y_ref_flat = y_ref.reshape(-1)
        if u_prev is None:
            u_prev = u_hist[-1] if u_hist.shape[0] > 0 else np.zeros(self.m, dtype=np.float64)

        q_du = np.zeros(self.n_uf, dtype=np.float64)
        if np.any(self.R_du_diag > 0):
            e_prev = np.zeros(self.n_uf, dtype=np.float64)
            e_prev[: self.m] = u_prev
            q_du = -2.0 * (self.D_u.T @ (self.R_du_full * e_prev))
        if self.config.use_centered_cost:
            u_ref_seq = np.stack([self.compute_steady_state_input(y_ref[k]) for k in range(self.T_f)], axis=0)
            q_u_center = -2.0 * (self.R_mat * u_ref_seq.reshape(-1))
        else:
            q_u_center = np.zeros(self.n_uf, dtype=np.float64)
        q_base = q_du + q_u_center

        if self._u_nom_prev is not None:
            u_nom = np.vstack([self._u_nom_prev[1:], self._u_nom_prev[-1:]]).reshape(-1)
        else:
            u_nom = np.clip(np.tile(u_prev, self.T_f), self._u_min_tile, self._u_max_tile)

        def _true_cost(u_vec: np.ndarray, y_r: np.ndarray) -> float:
            err = y_r.reshape(-1) - y_ref_flat
            return float(np.sum(self.Q_mat * (err ** 2)) + u_vec @ (self._P_u_reg @ u_vec) + q_base @ u_vec)

        n_iters = max(1, self.config.bil_rti_iters)
        y_roll, J_sqp = self.sindy.rollout_and_jac_single(s_t, u_nom)
        cur_cost = _true_cost(u_nom, y_roll)
        passes_run = 0
        backtracks_run = 0

        for it in range(n_iters):
            passes_run += 1
            y_lin_0 = y_roll.reshape(-1) - J_sqp @ u_nom
            err_0 = y_lin_0 - y_ref_flat
            P = (J_sqp.T * self.Q_mat[None, :]) @ J_sqp + self._P_u_reg
            P_sym = 0.5 * (P + P.T) * 2.0 + 1e-9 * np.eye(self.n_uf)
            q = 2.0 * (J_sqp.T @ (self.Q_mat * err_0)) + q_base

            u_unc = -np.linalg.solve(P_sym, q)
            if np.all(u_unc >= self._u_min_tile) and np.all(u_unc <= self._u_max_tile):
                u_cand = u_unc
            else:
                px_vals = P_sym[self._triu_r, self._triu_c]
                self._solver_sqp.update(Px=px_vals, q=q)
                self._solver_sqp.warm_start(x=u_nom)
                res = self._solver_sqp.solve()
                if res.x is None or res.info.status_val not in (1, 2) or res.info.iter > 600 or not np.all(np.isfinite(res.x)):
                    solver_b = osqp.OSQP()
                    solver_b.setup(
                        P=sp.csc_matrix((px_vals, self._csc_indices, self._csc_indptr), shape=(self.n_uf, self.n_uf)),
                        q=q,
                        A=self._I_box,
                        l=self._u_min_tile,
                        u=self._u_max_tile,
                        verbose=False,
                        eps_abs=1e-7,
                        eps_rel=1e-7,
                        max_iter=4000,
                        polish=False,
                    )
                    res = solver_b.solve()
                    self._solver_sqp = solver_b
                u_cand = res.x if (res.x is not None and np.all(np.isfinite(res.x))) else u_unc
                u_cand = np.clip(u_cand, self._u_min_tile, self._u_max_tile)

            if np.max(np.abs(u_cand - u_nom)) <= 1e-6:
                u_nom = u_cand
                break

            accepted = False
            need_next_jac = (it + 1 < n_iters)
            for alpha in (1.0, 0.5, 0.25):
                u_try = (1.0 - alpha) * u_nom + alpha * u_cand
                if need_next_jac and alpha == 1.0:
                    y_try, J_try = self.sindy.rollout_and_jac_single(s_t, u_try)
                else:
                    y_try = self.sindy.rollout_only_single(s_t, u_try)
                    J_try = None
                c_try = _true_cost(u_try, y_try)
                if c_try <= cur_cost + 1e-9:
                    if alpha < 1.0:
                        backtracks_run += 1
                    u_nom, y_roll, cur_cost = u_try, y_try, c_try
                    if need_next_jac:
                        J_sqp = J_try if J_try is not None else self.sindy.rollout_and_jac_single(s_t, u_nom)[1]
                    accepted = True
                    break
            if not accepted:
                break

        self.last_sqp_passes = passes_run
        self.last_sqp_backtracks = backtracks_run
        u_f = u_nom.reshape(self.T_f, self.m)
        self._u_nom_prev = u_f.copy()
        return u_f[0].copy(), u_f, y_roll


class SINDyMPCLifter(BaseLifter):
    """Discrete-time SINDy-MPC baseline (Kaiser, Kutz & Brunton, Proc. R. Soc. A 2018).

    Selects candidate library (polynomial vs. polynomial+trig, with/without joint state-input
    terms) and STLSQ sparsity threshold via strictly fold-independent 2-fold recursive multi-step CV.
    """

    def __init__(self):
        self.name = "SINDy-MPC (ad.)"
        self.p = 0
        self.is_sindy_mpc: bool = True
        self.iterated_rollout_: bool = True
        self.p_v_extra_: int = 0
        self.n_raw_evals_: int = 0

    def _rollout_windows(
        self,
        win_ev: BehavioralWindows,
        Xi: np.ndarray,
        s_mean: np.ndarray,
        s_std: np.ndarray,
        u_mean: np.ndarray,
        u_std: np.ndarray,
        poly_deg: int,
        inc_trig: bool,
        inc_joint: bool,
    ) -> np.ndarray:
        N_ev = win_ev.N
        T_f, n_y, m, tau_d = win_ev.T_f, win_ev.n_y, win_ev.m, win_ev.tau_d
        S_cur = win_ev.S_anchor.T.copy()  # (N_ev, d_s)
        Y_pred = np.zeros((T_f * n_y, N_ev), dtype=np.float64)
        for k in range(T_f):
            Uk = win_ev.U_f[k * m : (k + 1) * m].T
            Th, _, _ = _eval_sindy_library_and_jac(
                S_cur, Uk, s_mean, s_std, u_mean, u_std, poly_deg, inc_trig, inc_joint
            )
            Yk = np.clip(np.nan_to_num(Th @ Xi, nan=1e4, posinf=1e4, neginf=-1e4), -1e4, 1e4)
            Y_pred[k * n_y : (k + 1) * n_y] = Yk.T
            if k < T_f - 1:
                S_cur = Yk if tau_d == 1 else np.hstack([S_cur[:, n_y:], Yk])
        return Y_pred

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "SINDyMPCLifter":
        self.T_ini_ = T_ini
        self.T_f_ = T_f
        self.tau_d_ = tau_d
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        self.m_ = win_all.m
        self.n_y_ = win_all.n_y
        self.y_tr_min_ = np.min(win_all.Y_anchor, axis=1)
        self.y_tr_max_ = np.max(win_all.Y_anchor, axis=1)
        self.y_tr_mean_ = np.mean(win_all.Y_anchor, axis=1)

        SA, UA, YA1 = win_A.S_anchor.T, win_A.U_f[: self.m_].T, win_A.Y_f[: self.n_y_].T
        SB, UB, YB1 = win_B.S_anchor.T, win_B.U_f[: self.m_].T, win_B.Y_f[: self.n_y_].T
        smA, ssA = _fit_standardizer(SA)
        umA, usA = _fit_standardizer(UA)
        smB, ssB = _fit_standardizer(SB)
        umB, usB = _fit_standardizer(UB)
        den_B = float(np.sum((win_B.Y_f - np.mean(win_B.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12
        den_A = float(np.sum((win_A.Y_f - np.mean(win_A.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12

        best_score = np.inf
        best_cfg = (3, True, True, 1e-3, 1e-5)
        for poly_deg, inc_trig, inc_joint in [
            (2, False, False),
            (3, False, False),
            (3, False, True),
            (2, True, False),
            (2, True, True),
            (3, True, True),
        ]:
            ThA, _, _ = _eval_sindy_library_and_jac(SA, UA, smA, ssA, umA, usA, poly_deg, inc_trig, inc_joint)
            ThB, _, _ = _eval_sindy_library_and_jac(SB, UB, smB, ssB, umB, usB, poly_deg, inc_trig, inc_joint)
            for lam in (0.0, 5e-4, 2e-3, 1e-2, 4e-2, 1e-1):
                for ridge in (1e-6, 1e-3, 1e-1):
                    Xi_A = _stlsq_fit(ThA, YA1, lam=lam, ridge=ridge)
                    Xi_B = _stlsq_fit(ThB, YB1, lam=lam, ridge=ridge)
                    Yp_B = self._rollout_windows(win_B, Xi_A, smA, ssA, umA, usA, poly_deg, inc_trig, inc_joint)
                    Yp_A = self._rollout_windows(win_A, Xi_B, smB, ssB, umB, usB, poly_deg, inc_trig, inc_joint)
                    nmse = 0.5 * (
                        float(np.sum((win_B.Y_f - Yp_B) ** 2)) / den_B
                        + float(np.sum((win_A.Y_f - Yp_A) ** 2)) / den_A
                    )
                    if np.isfinite(nmse) and nmse < best_score:
                        best_score = nmse
                        best_cfg = (poly_deg, inc_trig, inc_joint, lam, ridge)

        self.poly_deg_, self.inc_trig_, self.inc_joint_, self.lam_, self.mu_ = best_cfg
        S_all = win_all.S_anchor.T
        U_all = win_all.U_f[: self.m_].T
        Y_all = win_all.Y_f[: self.n_y_].T
        self.s_mean_, self.s_std_ = _fit_standardizer(S_all)
        self.u_mean_, self.u_std_ = _fit_standardizer(U_all)
        Th_all, _, _ = _eval_sindy_library_and_jac(
            S_all, U_all, self.s_mean_, self.s_std_, self.u_mean_, self.u_std_,
            self.poly_deg_, self.inc_trig_, self.inc_joint_,
        )
        self.Xi_ = _stlsq_fit(Th_all, Y_all, lam=self.lam_, ridge=self.mu_)
        active_mask = np.any(np.abs(self.Xi_) > 0.0, axis=1)
        self.p = int(np.sum(active_mask))
        self.n_raw_evals_ = int(Th_all.shape[1])
        self.p_v_extra_ = 0
        return self

    def predict_1step(self, S: np.ndarray, U: np.ndarray) -> np.ndarray:
        Th, _, _ = _eval_sindy_library_and_jac(
            S, U, self.s_mean_, self.s_std_, self.u_mean_, self.u_std_,
            self.poly_deg_, self.inc_trig_, self.inc_joint_,
        )
        return np.clip(np.nan_to_num(Th @ self.Xi_, nan=1e4, posinf=1e4, neginf=-1e4), -1e4, 1e4)

    def predict_open_loop(self, win_eval: BehavioralWindows) -> np.ndarray:
        return self._rollout_windows(
            win_eval, self.Xi_, self.s_mean_, self.s_std_, self.u_mean_, self.u_std_,
            self.poly_deg_, self.inc_trig_, self.inc_joint_,
        )

    def rollout_only_single(self, s_t: np.ndarray, u_vec: np.ndarray) -> np.ndarray:
        u_seq = u_vec.reshape(self.T_f_, self.m_)
        S_cur = s_t.copy()
        y_roll = np.zeros((self.T_f_, self.n_y_), dtype=np.float64)
        for k in range(self.T_f_):
            Yk = self.predict_1step(S_cur, u_seq[k : k + 1, :])
            y_roll[k] = Yk[0]
            if k < self.T_f_ - 1:
                S_cur = Yk if self.tau_d_ == 1 else np.hstack([S_cur[:, self.n_y_ :], Yk])
        return y_roll

    def rollout_and_jac_single(self, s_t: np.ndarray, u_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u_seq = u_vec.reshape(self.T_f_, self.m_)
        d_s = s_t.shape[1]
        n_uf = self.T_f_ * self.m_
        S_cur = s_t.copy()
        D_S = np.zeros((d_s, n_uf), dtype=np.float64)
        y_roll = np.zeros((self.T_f_, self.n_y_), dtype=np.float64)
        J_sqp = np.zeros((self.T_f_ * self.n_y_, n_uf), dtype=np.float64)
        Xi_T = self.Xi_.T  # (n_y, D)

        for k in range(self.T_f_):
            Th, dTh_dS, dTh_dU = _eval_sindy_library_and_jac(
                S_cur, u_seq[k : k + 1, :], self.s_mean_, self.s_std_, self.u_mean_, self.u_std_,
                self.poly_deg_, self.inc_trig_, self.inc_joint_,
            )
            Y_raw = (Th @ self.Xi_)[0]
            dY_dS = Xi_T @ dTh_dS[0]
            dY_dU = Xi_T @ dTh_dU[0]
            D_Y = dY_dS @ D_S
            D_Y[:, k * self.m_ : (k + 1) * self.m_] += dY_dU
            if not np.all(np.isfinite(Y_raw)) or np.any(np.abs(Y_raw) > 1e4):
                active = np.isfinite(Y_raw) & (np.abs(Y_raw) <= 1e4)
                Y_nxt = np.clip(np.nan_to_num(Y_raw, nan=1e4, posinf=1e4, neginf=-1e4), -1e4, 1e4)
                D_Y = D_Y * active[:, None]
            else:
                Y_nxt = Y_raw
            y_roll[k] = Y_nxt
            J_sqp[k * self.n_y_ : (k + 1) * self.n_y_, :] = D_Y
            if k < self.T_f_ - 1:
                if self.tau_d_ == 1:
                    S_cur = Y_nxt[None, :]
                    D_S = D_Y
                else:
                    S_cur = np.hstack([S_cur[:, self.n_y_ :], Y_nxt[None, :]])
                    D_S = np.vstack([D_S[self.n_y_ :], D_Y])
        return y_roll, J_sqp

    def make_controller(self, u_min: np.ndarray, u_max: np.ndarray, config: DeePCConfig) -> SINDyMPCController:
        return SINDyMPCController(self, u_min=u_min, u_max=u_max, config=config)


class OFRPolynomialLifter(BaseLifter):
    """Orthogonal Forward Regression (OFR / Error Reduction Ratio, Chen, Billings & Luo 1989).

    Selects up to p_max nonlinear state observables sequentially via modified Gram-Schmidt
    Error Reduction Ratio (ERR) over standardized degree-2/3 polynomial + trigonometric candidates,
    tuning dictionary order p and ridge mu on the shared 2-fold outer split.
    """

    def __init__(self, p_max: int = 10, include_trig: bool = True):
        self.p_max = p_max
        self.include_trig = include_trig
        self.name = "OFR-Poly (ad.)"
        self.p = 0
        self.p_v_extra_ = 0
        self.n_raw_evals_ = 0
        self.iterated_rollout_ = False

    @staticmethod
    def _build_candidates_and_jac(
        S: np.ndarray, mean: np.ndarray, std: np.ndarray, include_trig: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        K, d_s = S.shape
        inv_s = 1.0 / std
        Sn = (S - mean[None, :]) * inv_s[None, :]
        cols: List[np.ndarray] = []
        jacs: List[np.ndarray] = []
        max_deg = 3 if d_s <= 4 else 2
        for deg in range(2, max_deg + 1):
            combos = list(combinations_with_replacement(range(d_s), deg))
            nc = len(combos)
            F = np.ones((K, nc), dtype=np.float64)
            J = np.zeros((K, nc, d_s), dtype=np.float64)
            for ci, idx in enumerate(combos):
                for a in idx:
                    F[:, ci] *= Sn[:, a]
                counts: dict = {}
                for a in idx:
                    counts[a] = counts.get(a, 0) + 1
                for a, cnt in counts.items():
                    prod = np.full(K, float(cnt) * inv_s[a], dtype=np.float64)
                    for b, cnt_b in counts.items():
                        pw = cnt_b - 1 if b == a else cnt_b
                        if pw > 0:
                            prod *= Sn[:, b] ** pw
                    J[:, ci, a] = prod
            cols.append(F)
            jacs.append(J)
        if include_trig:
            sin_S, cos_S = np.sin(S), np.cos(S)
            cols.extend([sin_S, cos_S])
            Js = np.zeros((K, d_s, d_s), dtype=np.float64)
            Jc = np.zeros((K, d_s, d_s), dtype=np.float64)
            for i in range(d_s):
                Js[:, i, i] = cos_S[:, i]
                Jc[:, i, i] = -sin_S[:, i]
            jacs.extend([Js, Jc])
        return np.hstack(cols), np.concatenate(jacs, axis=1)

    @staticmethod
    def _ofr_select_indices(Phi_cand: np.ndarray, Y_anchor: np.ndarray, Y_target: np.ndarray, p_max: int) -> List[int]:
        """Classic Gram-Schmidt ERR forward selection orthogonalized against [1, Y_anchor]."""
        N, D = Phi_cand.shape
        B = np.hstack([np.ones((N, 1), dtype=np.float64), Y_anchor])
        Q_b, _ = np.linalg.qr(B)
        R_y = Y_target - Q_b @ (Q_b.T @ Y_target)
        F_rem = Phi_cand - Q_b @ (Q_b.T @ Phi_cand)
        selected: List[int] = []
        used = np.zeros(D, dtype=bool)
        for _ in range(min(p_max, D)):
            norms2 = np.sum(F_rem ** 2, axis=0)
            proj = F_rem.T @ R_y  # (D, n_tgt)
            err_red = np.sum(proj ** 2, axis=1) / np.maximum(norms2, 1e-12)
            err_red[used | (norms2 < 1e-10)] = -1.0
            best_j = int(np.argmax(err_red))
            if err_red[best_j] <= 1e-12:
                break
            selected.append(best_j)
            used[best_j] = True
            q = F_rem[:, best_j] / np.sqrt(norms2[best_j])
            R_y = R_y - np.outer(q, q @ R_y)
            F_rem = F_rem - np.outer(q, q @ F_rem)
        return selected

    def _fit_fold_model(self, win: BehavioralWindows, p_keep: int, sel_idx: List[int]) -> Callable[[np.ndarray], np.ndarray]:
        S = win.S_anchor.T
        mean, std = _fit_standardizer(S)
        idx = sel_idx[:p_keep]
        if len(idx) == 0:
            return lambda X: np.zeros((X.shape[0], 0), dtype=np.float64)
        Phi_all, _ = self._build_candidates_and_jac(S, mean, std, self.include_trig)
        A_orth, W_white = _fit_schur_whitener(Phi_all[:, idx], win.Y_anchor.T)
        n_y = win.n_y

        def _fn(X: np.ndarray) -> np.ndarray:
            Pc, _ = self._build_candidates_and_jac(X, mean, std, self.include_trig)
            y_cur = X[:, -n_y:]
            B = np.hstack([np.ones((X.shape[0], 1), dtype=np.float64), y_cur])
            return (Pc[:, idx] - B @ A_orth) @ W_white

        return _fn

    def fit(self, dataset: TrajectoryDataset, T_ini: int, T_f: int, tau_d: int = 1) -> "OFRPolynomialLifter":
        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=SHARED_SPLIT_SEED, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        mA, sA = _fit_standardizer(win_A.S_anchor.T)
        mB, sB = _fit_standardizer(win_B.S_anchor.T)
        PA_all, _ = self._build_candidates_and_jac(win_A.S_anchor.T, mA, sA, self.include_trig)
        PB_all, _ = self._build_candidates_and_jac(win_B.S_anchor.T, mB, sB, self.include_trig)
        sel_A = self._ofr_select_indices(PA_all, win_A.Y_anchor.T, win_A.Y_f[: win_A.n_y].T, self.p_max)
        sel_B = self._ofr_select_indices(PB_all, win_B.Y_anchor.T, win_B.Y_f[: win_B.n_y].T, self.p_max)

        best_p, best_mu, best_nmse = 0, 1e-4, np.inf
        max_p_try = min(self.p_max, len(sel_A), len(sel_B))
        for p_try in range(0, max_p_try + 1):
            lf_A = self._fit_fold_model(win_A, p_try, sel_A) if p_try > 0 else None
            lf_B = self._fit_fold_model(win_B, p_try, sel_B) if p_try > 0 else None
            mu_p, nmse_p = symmetric_tune_deepc_mu(win_A, win_B, lf_A, lf_B)
            if np.isfinite(nmse_p) and nmse_p < best_nmse:
                best_nmse, best_p, best_mu = nmse_p, p_try, mu_p

        self.mu_ = best_mu
        self.mean_, self.std_ = _fit_standardizer(win_all.S_anchor.T)
        self.n_y_ = win_all.n_y
        P_all, _ = self._build_candidates_and_jac(win_all.S_anchor.T, self.mean_, self.std_, self.include_trig)
        sel_all = self._ofr_select_indices(P_all, win_all.Y_anchor.T, win_all.Y_f[: win_all.n_y].T, best_p)
        self.sel_idx_ = sel_all[:best_p]
        if len(self.sel_idx_) > 0:
            self.A_orth_, self.W_white_ = _fit_schur_whitener(P_all[:, self.sel_idx_], win_all.Y_anchor.T)
            self.p = int(self.W_white_.shape[1])
        else:
            self.A_orth_ = np.zeros((self.n_y_ + 1, 0))
            self.W_white_ = np.zeros((0, 0))
            self.p = 0
        self.n_raw_evals_ = len(self.sel_idx_)
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        if self.p == 0:
            return np.zeros((S.shape[0], 0), dtype=np.float64)
        Pc, _ = self._build_candidates_and_jac(S, self.mean_, self.std_, self.include_trig)
        y_cur = S[:, -self.n_y_ :]
        B = np.hstack([np.ones((S.shape[0], 1), dtype=np.float64), y_cur])
        return (Pc[:, self.sel_idx_] - B @ self.A_orth_) @ self.W_white_

    def value_and_jac(self, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        K, d_s = S.shape
        if self.p == 0:
            return np.zeros((K, 0), dtype=np.float64), np.zeros((K, 0, d_s), dtype=np.float64)
        Pc, Jc = self._build_candidates_and_jac(S, self.mean_, self.std_, self.include_trig)
        y_cur = S[:, -self.n_y_ :]
        B = np.hstack([np.ones((K, 1), dtype=np.float64), y_cur])
        Phi = (Pc[:, self.sel_idx_] - B @ self.A_orth_) @ self.W_white_
        J_raw = Jc[:, self.sel_idx_, :].copy()
        A_y = self.A_orth_[1:, :]  # (n_y, len(sel))
        J_raw[:, :, d_s - self.n_y_ :] -= A_y.T[None, :, :]
        J_phi = np.einsum("krd,rp->kpd", J_raw, self.W_white_)
        return Phi, J_phi
