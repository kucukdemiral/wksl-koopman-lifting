"""Willems-Krylov Spectral Lifting (WKSL): Learning Compact Observable
Dictionaries for Data-Enabled Predictive Control.

Core 3-Stage Architecture (Strictly Fold-Independent & Recursive):
  Stage 1 — Multi-Library Causal FWL Residual Search:
            Evaluates a hierarchy of 5 candidate basis libraries:
              (1) Polynomial library (degree 2 and 3 monomials),
              (2) Smooth random-cosine spectral library,
              (3) Functional-ANOVA coupled-wave library,
              (4) Hybrid polynomial + smooth-cosine library,
              (5) Multiscale polynomial + cosine library.
            All candidate scalers, regularized PCA delay conditioners, FWL ridge
            penalties (selected via an inner trajectory split), supervised
            directions, and Schur-Cholesky whiteners are fitted strictly inside
            each outer training fold before scoring on the untouched outer fold.

  Diagnostic — Sequential One-Step Validation-Error Reductions & Gated Channels:
            Evaluates clamped sequential one-step validation-error reductions
            using maps fitted strictly without the evaluation trajectories, and
            activates low-rank Kronecker or ZOH quadratic-input channels only
            when recursive multi-step cross-validation error decreases.

  Stage 2 — Parsimonious Order (p*) & Library Selection:
            Selects the library, compact lifting order p*, and causal ridge mu*
            via complexity-penalized out-of-fold recursive multi-step CV, then
            refits the selected pipeline on 100% of the offline training dataset.

  Stage 3 — Low-Dimensional Subspace & Bandwidth Tuning:
            Tunes subspace mixing weights, coordinate log-bandwidths, and log(mu)
            inside each outer training fold via L-BFGS-B with analytical Cholesky
            adjoints, retaining the tuned map only if out-of-fold recursive CV
            improves by at least 2%.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from .deepc import build_bilinear_inputs
from .hankel import (
    BehavioralWindows,
    build_lifted_blocks,
    build_offline_bilinear_inputs,
    build_past_bilinear_inputs,
    build_past_lifted_block,
    causal_deepc_predict,
    eval_bilinear_v_step,
    extract_behavioral_windows,
    split_dataset_trajectories,
)
from .systems import TrajectoryDataset


_POLY_SPEC_CACHE: Dict[Tuple[int, int], dict] = {}


def _get_poly_spec(d: int, max_deg: int) -> dict:
    key = (d, max_deg)
    spec = _POLY_SPEC_CACHE.get(key)
    if spec is not None:
        return spec
    if max_deg < 2 or d == 0:
        spec = {"D_poly": 0}
        _POLY_SPEC_CACHE[key] = spec
        return spec

    tups2 = [(i, j) for i in range(d) for j in range(i, d)]
    tups3 = (
        [(i, j, k) for i in range(d) for j in range(i, d) for k in range(j, d)]
        if (max_deg >= 3 and d <= 6)
        else []
    )
    n2 = len(tups2)
    n3 = len(tups3)
    ia2 = np.array([t[0] for t in tups2], dtype=np.intp)
    ib2 = np.array([t[1] for t in tups2], dtype=np.intp)
    ia3 = np.array([t[0] for t in tups3], dtype=np.intp)
    ib3 = np.array([t[1] for t in tups3], dtype=np.intp)
    ic3 = np.array([t[2] for t in tups3], dtype=np.intp)

    jac2 = []
    jac3 = []
    for v in range(d):
        c2, m2, o2 = [], [], []
        for col_idx, t in enumerate(tups2):
            cnt = (1 if t[0] == v else 0) + (1 if t[1] == v else 0)
            if cnt > 0:
                c2.append(col_idx)
                m2.append(float(cnt))
                o2.append(t[1] if t[0] == v else t[0])
        jac2.append((
            np.array(c2, dtype=np.intp),
            np.array(m2, dtype=np.float64)[None, :],
            np.array(o2, dtype=np.intp),
        ))

        c3, m3, oa3, ob3 = [], [], [], []
        for idx3, t in enumerate(tups3):
            cnt = (1 if t[0] == v else 0) + (1 if t[1] == v else 0) + (1 if t[2] == v else 0)
            if cnt > 0:
                rem = list(t)
                rem.remove(v)
                c3.append(n2 + idx3)
                m3.append(float(cnt))
                oa3.append(rem[0])
                ob3.append(rem[1])
        jac3.append((
            np.array(c3, dtype=np.intp),
            np.array(m3, dtype=np.float64)[None, :],
            np.array(oa3, dtype=np.intp),
            np.array(ob3, dtype=np.intp),
        ))

    spec = {
        "D_poly": n2 + n3,
        "n2": n2,
        "n3": n3,
        "ia2": ia2,
        "ib2": ib2,
        "ia3": ia3,
        "ib3": ib3,
        "ic3": ic3,
        "jac2": jac2,
        "jac3": jac3,
    }
    _POLY_SPEC_CACHE[key] = spec
    return spec


def _poly_basis(S_std: np.ndarray, max_deg: int = 3) -> np.ndarray:
    """Degree 2 (and degree 3 for moderate dimension) monomial basis on standardized S."""
    K, d = S_std.shape
    spec = _get_poly_spec(d, max_deg)
    D_poly = spec["D_poly"]
    if D_poly == 0:
        return np.zeros((K, 0), dtype=np.float64)
    n2, n3 = spec["n2"], spec["n3"]
    P = np.empty((K, D_poly), dtype=np.float64)
    P[:, :n2] = S_std[:, spec["ia2"]] * S_std[:, spec["ib2"]]
    if n3 > 0:
        P[:, n2:] = S_std[:, spec["ia3"]] * S_std[:, spec["ib3"]] * S_std[:, spec["ic3"]]
    return P


def _poly_basis_and_jac(S_std: np.ndarray, max_deg: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Return (P, dP_dS_std) of shapes (K, D_poly) and (K, D_poly, d)."""
    K, d = S_std.shape
    spec = _get_poly_spec(d, max_deg)
    D_poly = spec["D_poly"]
    if D_poly == 0:
        return np.zeros((K, 0), dtype=np.float64), np.zeros((K, 0, d), dtype=np.float64)
    n2, n3 = spec["n2"], spec["n3"]
    P = np.empty((K, D_poly), dtype=np.float64)
    P[:, :n2] = S_std[:, spec["ia2"]] * S_std[:, spec["ib2"]]
    if n3 > 0:
        P[:, n2:] = S_std[:, spec["ia3"]] * S_std[:, spec["ib3"]] * S_std[:, spec["ic3"]]
    J = np.zeros((K, D_poly, d), dtype=np.float64)
    for v in range(d):
        c2, m2, o2 = spec["jac2"][v]
        if c2.size > 0:
            J[:, c2, v] = S_std[:, o2] * m2
        if n3 > 0:
            c3, m3, oa3, ob3 = spec["jac3"][v]
            if c3.size > 0:
                J[:, c3, v] = (S_std[:, oa3] * S_std[:, ob3]) * m3
    return P, J


def _cv_ridge_fit(
    X_tr: np.ndarray,   # (D, N_tr)
    R_tr: np.ndarray,   # (q, N_tr)
    X_va: Optional[np.ndarray] = None,  # (D, N_va)
    R_va: Optional[np.ndarray] = None,  # (q, N_va)
    alpha_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """SVD-accelerated ridge regression R approx C @ X.

    When (X_va, R_va) are provided (from an inner trajectory split), selects
    alpha by held-out inner validation MSE. Otherwise uses analytical GCV.
    Returns (C, R_hat_tr, alpha_best, val_rel_err).
    """
    if alpha_grid is None:
        alpha_grid = np.logspace(-10, 2, 25)
    D, N = X_tr.shape
    U, s, Vt = np.linalg.svd(X_tr, full_matrices=False)
    keep = s > 1e-12 * max(float(s[0]), 1.0) if len(s) > 0 else np.zeros(0, dtype=bool)
    U, s, Vt = U[:, keep], s[keep], Vt[keep, :]
    s2 = s ** 2

    Q = R_tr @ Vt.T  # (q, r)
    if X_va is not None and R_va is not None and X_va.shape[1] > 0:
        UX_va = U.T @ X_va
        r_va_norm2 = float(np.sum(R_va ** 2)) + 1e-15
        best_err = np.inf
        best_alpha = float(alpha_grid[len(alpha_grid) // 2])
        for alpha in alpha_grid:
            w = s / (s2 + alpha)
            R_pred_va = (Q * w[None, :]) @ UX_va
            err = float(np.sum((R_va - R_pred_va) ** 2)) / r_va_norm2
            if np.isfinite(err) and err < best_err:
                best_err = err
                best_alpha = float(alpha)
        val_rel = best_err
    else:
        q_norm2 = np.sum(Q ** 2, axis=0)
        r_tot2 = float(np.sum(R_tr ** 2)) + 1e-15
        r_orth2 = max(0.0, r_tot2 - float(np.sum(q_norm2)))
        best_gcv = np.inf
        best_alpha = float(alpha_grid[len(alpha_grid) // 2])
        for alpha in alpha_grid:
            f = s2 / (s2 + alpha)
            dof = float(np.sum(f))
            if dof >= 0.95 * N:
                continue
            rss = r_orth2 + float(np.sum(((1.0 - f) ** 2) * q_norm2))
            gcv = rss / max(1e-12, (1.0 - dof / N) ** 2)
            if gcv < best_gcv:
                best_gcv = gcv
                best_alpha = float(alpha)
        val_rel = best_gcv / r_tot2

    f_best = s2 / (s2 + best_alpha)
    C = (Q * (s / (s2 + best_alpha))[None, :]) @ U.T
    R_hat_tr = (Q * f_best[None, :]) @ Vt
    return C, R_hat_tr, best_alpha, val_rel


def _ridge_fit_fixed_alpha(
    X_tr: np.ndarray,
    R_tr: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Solve R_tr approx C @ X_tr for a fixed ridge penalty alpha > 0 via thin SVD."""
    U, s, Vt = np.linalg.svd(X_tr, full_matrices=False)
    keep = s > 1e-12 * max(float(s[0]), 1.0) if len(s) > 0 else np.zeros(0, dtype=bool)
    if not np.any(keep):
        return np.zeros((R_tr.shape[0], X_tr.shape[0]), dtype=np.float64)
    U, s, Vt = U[:, keep], s[keep], Vt[keep, :]
    Q = R_tr @ Vt.T
    return (Q * (s / (s ** 2 + alpha))[None, :]) @ U.T


def _schur_whiten_fit(
    F_raw: np.ndarray,   # (N, p)
    Y_anc: np.ndarray,   # (N, n_y)
    eps_w: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Schur-orthogonalization + Cholesky whitening strictly on training anchors:
        F_perp = F_raw - [1, Y_anc] @ A_orth
        Sigma = (1/N) F_perp^T F_perp + eps_w I = L L^T
        Phi = F_perp @ L^{-T}.
    """
    N, p = F_raw.shape
    B = np.hstack([np.ones((N, 1), dtype=np.float64), Y_anc])
    if p == 0:
        return np.zeros((B.shape[1], 0)), np.zeros((0, 0)), np.zeros((N, 0))
    A_orth = np.linalg.solve(B.T @ B + 1e-10 * np.eye(B.shape[1]), B.T @ F_raw)
    F_perp = F_raw - B @ A_orth
    Sigma = (F_perp.T @ F_perp) / max(1, N) + eps_w * np.eye(p, dtype=np.float64)
    Sigma = 0.5 * (Sigma + Sigma.T)
    L = np.linalg.cholesky(Sigma)
    Phi = solve_triangular(L, F_perp.T, lower=True).T
    return A_orth, L, Phi


def _schur_whiten_apply(
    F_raw: np.ndarray,   # (K, p)
    Y_anc: np.ndarray,   # (K, n_y)
    A_orth: np.ndarray,  # (1 + n_y, p)
    L: np.ndarray,       # (p, p)
) -> np.ndarray:
    if L.shape[0] == 0:
        return np.zeros((F_raw.shape[0], 0), dtype=np.float64)
    B = np.hstack([np.ones((F_raw.shape[0], 1), dtype=np.float64), Y_anc])
    F_perp = F_raw - B @ A_orth
    return solve_triangular(L, F_perp.T, lower=True).T


@dataclass
class NonlinearityCertificate:
    """Clamped sequential one-step validation-error reductions."""

    linear_1step_nmse: float
    lifted_1step_nmse: float
    state_captured_fraction: float
    state_remaining_fraction: float
    input_nonlin_fraction: float
    bilinear_fraction: float
    noise_lag_floor_fraction: float
    recommend_bilinear: bool
    selected_kernel_family: str = "unknown"
    p_bil_selected: int = 0
    p_v_selected: int = 0
    channel_kind_selected: str = "none"
    post_lift_aux_fraction: float = 0.0
    bilinear_lifted_val_nmse: Optional[float] = None


@dataclass
class WKSLConfig:
    """Universal, problem-agnostic configuration for WKSL."""

    p_max: int = 10
    n_rff_per_scale: int = 50
    poly_max_deg: int = 3
    horizon_decay: float = 0.85
    closure_weight_s1: float = 0.35
    dim_penalty: float = 0.015       # complexity penalty per lifted coordinate
    parsimony_tol: float = 0.010
    enable_stage3: bool = True
    stage3_n_spec: int = 24
    stage3_lambda_inv: float = 0.08
    stage3_reg: float = 2e-3
    stage3_max_iter: int = 60
    eps_white: float = 1e-6
    enable_auto_bilinear: bool = True
    bilinear_threshold: float = 0.04
    p_bil_max: int = 3
    p_zoh_max: int = 6
    enable_fwl: bool = True          # ablation flag for two-sided vs one-sided FWL
    wiener_pca_override: Optional[bool] = None
    wiener_reg_rel: float = 2e-3
    soft_bound_override: Optional[float] = None
    outer_split_seed: int = 17
    seed: int = 0


class AmbientRKHS:
    """Candidate polynomial/trigonometric basis library with optional
    regularized PCA delay conditioning for partially observed systems (tau_d > 1).
    """

    def __init__(
        self,
        d_s: int,
        family: str,
        scales: Tuple[float, ...],
        n_rff_per_scale: int,
        poly_max_deg: int,
        seed: int = 0,
        use_wiener_pca: bool = False,
        wiener_reg_rel: float = 2e-3,
        soft_bound: float = 0.0,
        anova_mode: bool = False,
    ):
        self.d_s = d_s
        self.family = family
        self.scales = scales
        self.n_rff_per_scale = n_rff_per_scale
        self.poly_max_deg = poly_max_deg
        self.seed = seed
        self.use_wiener_pca = use_wiener_pca
        self.wiener_reg_rel = wiener_reg_rel
        self.soft_bound = soft_bound
        self.anova_mode = anova_mode
        rng = np.random.default_rng(seed)

        if anova_mode and d_s >= 2:
            om_rows: List[np.ndarray] = []
            b_rows: List[float] = []
            w_rows: List[float] = []

            def _add_wave(vec: np.ndarray, weight_scale: float = 1.0) -> None:
                freq2 = float(np.sum(vec ** 2))
                sw = weight_scale / np.sqrt(1.0 + 0.45 * freq2)
                for phase in (0.0, -0.5 * np.pi):
                    om_rows.append(vec.copy())
                    b_rows.append(phase)
                    w_rows.append(sw)

            for i in range(d_s):
                for sc in (0.40, 0.80, 1.20, 1.65, 2.20, 2.90):
                    v = np.zeros(d_s, dtype=np.float64)
                    v[i] = sc
                    _add_wave(v, weight_scale=1.25)

            pairs = [(i, j) for i in range(d_s) for j in range(i + 1, d_s)]
            if len(pairs) > 15:
                sel_idx = rng.choice(len(pairs), size=15, replace=False)
                pairs = [pairs[k] for k in sorted(sel_idx)]
            delta = 0.28
            for i, j in pairs:
                for sa, sb_f in ((0.65, 0.65), (1.10, 1.10), (1.55, 1.55), (2.10, 2.10), (1.00, 1.35), (1.35, 1.00)):
                    for sgn in (1.0, -1.0):
                        v = np.zeros(d_s, dtype=np.float64)
                        v[i], v[j] = sa, sgn * sb_f
                        _add_wave(v, weight_scale=1.0)
                for sc in (0.85, 1.35, 1.95):
                    for sgn in (1.0, -1.0):
                        v1 = np.zeros(d_s, dtype=np.float64)
                        v1[i], v1[j] = sc, sgn * delta
                        _add_wave(v1, weight_scale=0.95)
                        v2 = np.zeros(d_s, dtype=np.float64)
                        v2[i], v2[j] = delta, sgn * sc
                        _add_wave(v2, weight_scale=0.95)

            self.Omega = np.vstack(om_rows)
            self.b = np.array(b_rows, dtype=np.float64)
            w_arr = np.array(w_rows, dtype=np.float64)
            self.rff_weights = np.sqrt(2.0) * w_arr / np.sqrt(np.sum(w_arr ** 2) + 1e-15)
            self.D_rff = self.Omega.shape[0]
        elif len(scales) > 0 and n_rff_per_scale > 0:
            omegas, biases, rff_weights = [], [], []
            raw_w = np.array([1.0 / (1.0 + sc ** 2) for sc in scales], dtype=np.float64)
            raw_w = raw_w / np.sum(raw_w)
            for sc, wl in zip(scales, raw_w):
                om = rng.normal(0.0, sc / np.sqrt(max(1, d_s)), size=(n_rff_per_scale, d_s))
                bi = rng.uniform(0.0, 2.0 * np.pi, size=(n_rff_per_scale,))
                omegas.append(om)
                biases.append(bi)
                rff_weights.append(np.full(n_rff_per_scale, np.sqrt(2.0 * wl / n_rff_per_scale)))
            self.Omega = np.vstack(omegas)
            self.b = np.concatenate(biases)
            self.rff_weights = np.concatenate(rff_weights)
            self.D_rff = self.Omega.shape[0]
        else:
            self.Omega = np.zeros((0, d_s), dtype=np.float64)
            self.b = np.zeros((0,), dtype=np.float64)
            self.rff_weights = np.zeros((0,), dtype=np.float64)
            self.D_rff = 0

        self.D_poly = 0
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.M_std_: Optional[np.ndarray] = None
        self.poly_mean_: Optional[np.ndarray] = None
        self.poly_scale_: Optional[np.ndarray] = None
        self.rff_mean_: Optional[np.ndarray] = None

    def clone_unfitted(self) -> "AmbientRKHS":
        return AmbientRKHS(
            d_s=self.d_s,
            family=self.family,
            scales=self.scales,
            n_rff_per_scale=self.n_rff_per_scale,
            poly_max_deg=self.poly_max_deg,
            seed=self.seed,
            use_wiener_pca=self.use_wiener_pca,
            wiener_reg_rel=self.wiener_reg_rel,
            soft_bound=self.soft_bound,
            anova_mode=self.anova_mode,
        )

    def standardize(self, S: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.M_std_ is not None
        Ss = (S - self.mean_) @ self.M_std_
        if self.soft_bound > 0.0:
            B = self.soft_bound
            az = np.abs(Ss)
            if np.any(az > B):
                Ss = np.where(az <= B, Ss, np.sign(Ss) * (B + np.tanh(np.maximum(0.0, az - B))))
        return Ss

    def standardize_with_jac(self, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return standardized S_std (K, d_s) and exact Jacobian dS_std/dS (K, d_s, d_s)."""
        assert self.mean_ is not None and self.M_std_ is not None
        K = S.shape[0]
        Z0 = (S - self.mean_) @ self.M_std_
        M_T = self.M_std_.T
        if self.soft_bound > 0.0:
            B = self.soft_bound
            az = np.abs(Z0)
            if np.any(az > B):
                ex = np.maximum(0.0, az - B)
                th = np.tanh(ex)
                Ss = np.where(az <= B, Z0, np.sign(Z0) * (B + th))
                g_der = np.where(az <= B, 1.0, 1.0 - th ** 2)
                return Ss, g_der[:, :, None] * M_T[None, :, :]
        if K == 1:
            return Z0, M_T[None, :, :]
        return Z0, np.repeat(M_T[None, :, :], K, axis=0)

    def _raw_eval(self, S_std: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        P = _poly_basis(S_std, max_deg=self.poly_max_deg)
        if self.D_rff > 0:
            C = np.cos(S_std @ self.Omega.T + self.b[None, :])
        else:
            C = np.zeros((S_std.shape[0], 0), dtype=np.float64)
        return P, C

    def fit(self, S: np.ndarray) -> np.ndarray:
        self.mean_ = np.mean(S, axis=0)
        std = np.std(S, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        if self.use_wiener_pca and S.shape[1] > 1:
            Sc = S - self.mean_
            C_s = (Sc.T @ Sc) / max(1, S.shape[0])
            C_s = 0.5 * (C_s + C_s.T)
            ev, V = np.linalg.eigh(C_s)
            idx = np.argsort(ev)[::-1]
            ev, V = ev[idx], V[:, idx]
            lam_reg = self.wiener_reg_rel * max(float(ev[0]), 1e-12)
            gains = np.sqrt(np.maximum(ev, 1e-12)) / (ev + lam_reg + 1e-12)
            self.M_std_ = V @ np.diag(gains)
        else:
            self.M_std_ = np.diag(1.0 / self.std_)

        S_std = self.standardize(S)
        P, C = self._raw_eval(S_std)
        self.D_poly = P.shape[1]

        parts = []
        if self.D_poly > 0:
            self.poly_mean_ = np.mean(P, axis=0)
            pstd = np.std(P, axis=0)
            pstd = np.where(pstd < 1e-8, 1.0, pstd)
            self.poly_scale_ = pstd * np.sqrt(self.D_poly)
            parts.append((P - self.poly_mean_) / self.poly_scale_)
        else:
            self.poly_mean_ = np.zeros(0)
            self.poly_scale_ = np.ones(0)

        if self.D_rff > 0:
            C_w = C * self.rff_weights[None, :]
            self.rff_mean_ = np.mean(C_w, axis=0)
            parts.append(C_w - self.rff_mean_)
        else:
            self.rff_mean_ = np.zeros(0)

        return np.hstack(parts) if parts else np.zeros((S.shape[0], 0))

    def transform(self, S: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.M_std_ is not None
        assert self.poly_mean_ is not None and self.poly_scale_ is not None
        assert self.rff_mean_ is not None
        S_std = self.standardize(S)
        P, C = self._raw_eval(S_std)
        parts = []
        if self.D_poly > 0:
            parts.append((P - self.poly_mean_) / self.poly_scale_)
        if self.D_rff > 0:
            parts.append(C * self.rff_weights[None, :] - self.rff_mean_)
        return np.hstack(parts) if parts else np.zeros((S.shape[0], 0))


def _stage3_fold_loss_and_grad(
    Omega: np.ndarray,
    b: np.ndarray,
    W_spec: np.ndarray,
    W_poly: np.ndarray,
    log_mu: float,
    fold_cache: dict,
    lambda_inv: float,
    eps_w: float,
    horizon_override: Optional[int] = None,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact forward & analytical reverse-mode pass for one (tr -> va) Willems-DeePC fold."""
    p, H = W_spec.shape
    D_poly = W_poly.shape[1]
    T_ini = fold_cache["T_ini"]
    T_f = fold_cache["T_f"]
    H_eff = T_f if horizon_override is None else min(T_f, max(1, horizon_override))
    n_y = fold_cache["n_y"]
    n_z = n_y + p
    N_tr = fold_cache["N_tr"]
    N_va = fold_cache["N_va"]
    m_eff = fold_cache["m_eff"]

    def fwd_raw(X_std: np.ndarray, P_poly: np.ndarray):
        if H > 0:
            Z_pre = X_std @ Omega.T + b[None, :]
            C = np.cos(Z_pre)
            S_sin = np.sin(Z_pre)
            F = C @ W_spec.T
        else:
            C = np.zeros((X_std.shape[0], 0), dtype=np.float64)
            S_sin = np.zeros((X_std.shape[0], 0), dtype=np.float64)
            F = np.zeros((X_std.shape[0], p), dtype=np.float64)
        if D_poly > 0:
            F = F + P_poly @ W_poly.T
        return F, C, S_sin

    F0, C0, S0 = fwd_raw(fold_cache["X0_std"], fold_cache["P0"])
    B0 = fold_cache["B0"]
    QB = fold_cache["QB"]
    A_orth = QB @ F0
    F_perp = F0 - B0 @ A_orth
    Sigma = (F_perp.T @ F_perp) / N_tr + eps_w * np.eye(p, dtype=np.float64)
    Sigma = 0.5 * (Sigma + Sigma.T)
    L = np.linalg.cholesky(Sigma)

    batches = {}
    for key in ("tr_p", "tr_f", "va_p", "va_f"):
        Fk, Ck, Sk = fwd_raw(fold_cache[f"X_{key}"], fold_cache[f"P_{key}"])
        Bk = fold_cache[f"B_{key}"]
        Dk = Fk - Bk @ A_orth
        Phi_k = solve_triangular(L, Dk.T, lower=True).T
        batches[key] = (Fk, Ck, Sk, Bk, Dk, Phi_k)

    Phi_tr_p_3d = batches["tr_p"][5].reshape(T_ini, N_tr, p)
    Phi_tr_f_3d = batches["tr_f"][5].reshape(T_f, N_tr, p)
    Phi_va_p_3d = batches["va_p"][5].reshape(T_ini, N_va, p)
    Phi_va_f_3d = batches["va_f"][5].reshape(T_f, N_va, p)

    Y_tr_p_3d = fold_cache["Y_tr_p_3d"]
    Y_va_p_3d = fold_cache["Y_va_p_3d"]
    Z_p_tr = np.concatenate([Y_tr_p_3d, Phi_tr_p_3d], axis=2).transpose(0, 2, 1).reshape(T_ini * n_z, N_tr)
    Z_p_va = np.concatenate([Y_va_p_3d, Phi_va_p_3d], axis=2).transpose(0, 2, 1).reshape(T_ini * n_z, N_va)

    mu = float(np.exp(log_mu))
    base_tr = np.vstack([fold_cache["ones_tr"], fold_cache["Vp_tr"], Z_p_tr])
    base_va = np.vstack([fold_cache["ones_va"], fold_cache["Vp_va"], Z_p_va])
    zp_row_start = 1 + fold_cache["Vp_tr"].shape[0]
    zp_row_end = zp_row_start + T_ini * n_z

    alpha_y = (
        1.0 / (fold_cache["y_val_var_1step"] + 1e-12)
        if H_eff == 1 and "y_val_var_1step" in fold_cache
        else 1.0 / (fold_cache["y_val_var_sum"] + 1e-12)
    )
    alpha_phi = lambda_inv / (H_eff * N_va * p) if lambda_inv > 0.0 else 0.0

    loss = 0.0
    dZ_p_tr = np.zeros_like(Z_p_tr)
    dZ_p_va = np.zeros_like(Z_p_va)
    dPhi_tr_f_3d = np.zeros_like(Phi_tr_f_3d)
    dPhi_va_f_3d = np.zeros_like(Phi_va_f_3d)
    d_log_mu = 0.0

    Vf_tr = fold_cache["Vf_tr"]
    Vf_va = fold_cache["Vf_va"]
    Yf_tr = fold_cache["Yf_tr"]
    Yf_va = fold_cache["Yf_va"]

    for k in range(1, H_eff + 1):
        W1 = np.vstack([base_tr, Vf_tr[: k * m_eff]])
        W2 = np.vstack([base_va, Vf_va[: k * m_eff]])
        q_k = W1.shape[0]

        M = W1 @ W1.T + mu * np.eye(q_k, dtype=np.float64)
        M = 0.5 * (M + M.T)
        Lm = np.linalg.cholesky(M)
        Xk = solve_triangular(Lm.T, solve_triangular(Lm, W2, lower=True), lower=False)
        Gk = W1.T @ Xk

        Yk_tr = Yf_tr[(k - 1) * n_y : k * n_y]
        Yk_va = Yf_va[(k - 1) * n_y : k * n_y]
        Ey = Yk_tr @ Gk - Yk_va

        Pk_tr = Phi_tr_f_3d[k - 1].T
        Pk_va = Phi_va_f_3d[k - 1].T
        Ephi = Pk_tr @ Gk - Pk_va

        loss += alpha_y * float(np.sum(Ey ** 2)) + alpha_phi * float(np.sum(Ephi ** 2))

        dEy = 2.0 * alpha_y * Ey
        dEphi = 2.0 * alpha_phi * Ephi

        dGk = Yk_tr.T @ dEy + Pk_tr.T @ dEphi
        dPhi_tr_f_3d[k - 1] += (dEphi @ Gk.T).T
        dPhi_va_f_3d[k - 1] += (-dEphi).T

        dXk = W1 @ dGk
        dW1 = Xk @ dGk.T
        Pk_sol = solve_triangular(Lm.T, solve_triangular(Lm, dXk, lower=True), lower=False)
        dW2 = Pk_sol
        dM = -Pk_sol @ Xk.T
        dW1 = dW1 + (dM + dM.T) @ W1
        d_log_mu += mu * float(np.trace(dM))

        dZ_p_tr += dW1[zp_row_start:zp_row_end]
        dZ_p_va += dW2[zp_row_start:zp_row_end]

    dPhi_tr_p_3d = dZ_p_tr.reshape(T_ini, n_z, N_tr)[:, n_y:, :].transpose(0, 2, 1)
    dPhi_va_p_3d = dZ_p_va.reshape(T_ini, n_z, N_va)[:, n_y:, :].transpose(0, 2, 1)

    dPhi_map = {
        "tr_p": dPhi_tr_p_3d.reshape(T_ini * N_tr, p),
        "tr_f": dPhi_tr_f_3d.reshape(T_f * N_tr, p),
        "va_p": dPhi_va_p_3d.reshape(T_ini * N_va, p),
        "va_f": dPhi_va_f_3d.reshape(T_f * N_va, p),
    }

    dA_orth = np.zeros_like(A_orth)
    dL = np.zeros_like(L)
    gOmega = np.zeros_like(Omega)
    gb = np.zeros_like(b)
    gW_spec = np.zeros_like(W_spec)
    gW_poly = np.zeros_like(W_poly)

    def bwd_raw(dF: np.ndarray, X_std: np.ndarray, P_poly: np.ndarray, C: np.ndarray, S_sin: np.ndarray):
        nonlocal gOmega, gb, gW_spec, gW_poly
        if H > 0:
            gW_spec += dF.T @ C
            dZ_pre = -(dF @ W_spec) * S_sin
            gOmega += dZ_pre.T @ X_std
            gb += np.sum(dZ_pre, axis=0)
        if D_poly > 0:
            gW_poly += dF.T @ P_poly

    for key in ("tr_p", "tr_f", "va_p", "va_f"):
        _, Ck, Sk, Bk, _, Phi_k = batches[key]
        dPhi_k = dPhi_map[key]
        dDk = solve_triangular(L.T, dPhi_k.T, lower=False).T
        dA_orth -= Bk.T @ dDk
        dL -= dDk.T @ Phi_k
        bwd_raw(dDk, fold_cache[f"X_{key}"], fold_cache[f"P_{key}"], Ck, Sk)

    S_chol = L.T @ dL
    Phi_tril = np.tril(S_chol, -1) + 0.5 * np.diag(np.diag(S_chol))
    M_chol = 0.5 * (Phi_tril + Phi_tril.T)
    tmp = solve_triangular(L.T, M_chol, lower=False)
    dSigma = solve_triangular(L.T, tmp.T, lower=False).T

    dF_perp = (2.0 / N_tr) * (F_perp @ dSigma)
    dA_orth -= B0.T @ dF_perp
    dF0 = dF_perp + QB.T @ dA_orth
    bwd_raw(dF0, fold_cache["X0_std"], fold_cache["P0"], C0, S0)

    return loss, gOmega, gb, gW_spec, gW_poly, d_log_mu


def _build_recursive_vf_for_cache(
    win_tr: BehavioralWindows,
    win_va: BehavioralWindows,
    lift_fn: Optional[Callable[[np.ndarray], np.ndarray]],
    bil_fn: Callable[..., np.ndarray],
    mu: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (Vp_va, Vf_va) for Stage 3 cache using recursive multi-step predictions on win_va."""
    Vp_va = build_past_bilinear_inputs(win_va, bil_fn)
    Y_pred_va = causal_deepc_predict(
        win_tr, win_va, mu=max(1e-7, float(mu)), lift_fn=lift_fn, bil_fn=bil_fn
    )
    N_va = win_va.Y_p.shape[1]
    T_f, m, n_y, tau_d = win_va.T_f, win_va.m, win_va.n_y, win_va.tau_d
    S_cur = win_va.S_anchor.T.copy()
    v_steps = []
    for k in range(1, T_f + 1):
        U_k = win_va.U_f[(k - 1) * m : k * m].T
        V_k = eval_bilinear_v_step(S_cur, U_k, bil_fn)
        v_steps.append(V_k.T)
        if k < T_f:
            Yh_k = Y_pred_va[(k - 1) * n_y : k * n_y]
            S_cur = Yh_k.T if tau_d == 1 else np.hstack([S_cur[:, n_y:], Yh_k.T])
    Vf_va = np.vstack(v_steps)
    return Vp_va, Vf_va


class WKSLLifter:
    """Willems-Krylov Spectral Lifting (WKSL) observable dictionary learner for DeePC."""

    def __init__(self, config: Optional[WKSLConfig] = None):
        self.config = config if config is not None else WKSLConfig()
        self.name = "WKSL (Ours)"
        self.p: int = 0
        self.mu_: float = 1e-4
        self.bil_fn: Optional[Callable[..., np.ndarray]] = None
        self.certificate_: Optional[NonlinearityCertificate] = None
        self.val_curve_: Dict[int, Tuple[float, float]] = {}
        self.family_scores_: Dict[str, Tuple[int, float]] = {}
        self.selected_family_: str = "unknown"
        self.stage2_val_nmse_: float = np.inf
        self.stage3_val_nmse_: float = np.inf
        self.iterated_rollout_: bool = False
        self.n_raw_evals_: int = 0
        self._bil_raw_evals: int = 0

    def _make_kernel_candidates(self, d_s: int, use_wiener_pca: bool = False) -> List[AmbientRKHS]:
        """Structured parameter-free hierarchy of candidate basis libraries."""
        cfg = self.config
        n_rff = cfg.n_rff_per_scale
        sb_poly = (2.6 if use_wiener_pca else 0.0) if cfg.soft_bound_override is None else float(cfg.soft_bound_override)
        sb_comp = (2.6 if use_wiener_pca else 2.8) if cfg.soft_bound_override is None else float(cfg.soft_bound_override)
        wreg = float(cfg.wiener_reg_rel)
        cands = [
            AmbientRKHS(d_s, "poly", (), 0, cfg.poly_max_deg, seed=cfg.seed, use_wiener_pca=use_wiener_pca, wiener_reg_rel=wreg, soft_bound=sb_poly),
            AmbientRKHS(d_s, "smooth_spectral", (0.25, 0.6, 1.2, 2.2, 3.5), n_rff, 0, seed=cfg.seed + 1, use_wiener_pca=use_wiener_pca, wiener_reg_rel=wreg, soft_bound=0.0),
        ]
        if d_s >= 2 and not use_wiener_pca:
            cands.append(
                AmbientRKHS(d_s, "anova_spectral", (), 0, 0, seed=cfg.seed + 4, use_wiener_pca=False, wiener_reg_rel=wreg, soft_bound=0.0, anova_mode=True)
            )
        cands.extend([
            AmbientRKHS(d_s, "hybrid", (0.25, 0.6, 1.2), n_rff, cfg.poly_max_deg, seed=cfg.seed + 2, use_wiener_pca=use_wiener_pca, wiener_reg_rel=wreg, soft_bound=sb_comp),
            AmbientRKHS(d_s, "multiscale", (0.2, 0.45, 1.0, 2.0, 3.6), n_rff, cfg.poly_max_deg, seed=cfg.seed + 3, use_wiener_pca=use_wiener_pca, wiener_reg_rel=wreg, soft_bound=sb_comp),
        ])
        return cands

    def _build_fold_cache(
        self,
        win_tr: BehavioralWindows,
        win_va: BehavioralWindows,
        mean: np.ndarray,
        std: np.ndarray,
        poly_max_deg: int,
        V_p_tr: Optional[np.ndarray] = None,
        V_f_tr: Optional[np.ndarray] = None,
        V_p_va: Optional[np.ndarray] = None,
        V_f_va: Optional[np.ndarray] = None,
        std_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> dict:
        N_tr, N_va = win_tr.N, win_va.N
        T_ini, T_f, n_y = win_tr.T_ini, win_tr.T_f, win_tr.n_y

        Vp_tr = win_tr.U_p if V_p_tr is None else V_p_tr
        Vf_tr = win_tr.U_f if V_f_tr is None else V_f_tr
        Vp_va = win_va.U_p if V_p_va is None else V_p_va
        Vf_va = win_va.U_f if V_f_va is None else V_f_va
        m_eff = Vf_tr.shape[0] // T_f

        _sfn = std_fn if std_fn is not None else (lambda S: (S - mean) / std)
        X0_std = _sfn(win_tr.S_anchor.T)
        P0 = _poly_basis(X0_std, max_deg=poly_max_deg)
        B0 = np.hstack([np.ones((N_tr, 1)), win_tr.Y_anchor.T])
        QB = np.linalg.solve(B0.T @ B0 + 1e-10 * np.eye(B0.shape[1]), B0.T)

        S_tr_p = win_tr.S_p.reshape(T_ini * N_tr, -1)
        S_tr_f = win_tr.S_f.reshape(T_f * N_tr, -1)
        S_va_p = win_va.S_p.reshape(T_ini * N_va, -1)
        S_va_f = win_va.S_f.reshape(T_f * N_va, -1)

        X_tr_p = _sfn(S_tr_p)
        X_tr_f = _sfn(S_tr_f)
        X_va_p = _sfn(S_va_p)
        X_va_f = _sfn(S_va_f)

        B_tr_p = np.hstack([np.ones((T_ini * N_tr, 1)), S_tr_p[:, -n_y:]])
        B_tr_f = np.hstack([np.ones((T_f * N_tr, 1)), S_tr_f[:, -n_y:]])
        B_va_p = np.hstack([np.ones((T_ini * N_va, 1)), S_va_p[:, -n_y:]])
        B_va_f = np.hstack([np.ones((T_f * N_va, 1)), S_va_f[:, -n_y:]])

        Y_tr_p_3d = win_tr.Y_p.reshape(T_ini, n_y, N_tr).transpose(0, 2, 1)
        Y_va_p_3d = win_va.Y_p.reshape(T_ini, n_y, N_va).transpose(0, 2, 1)

        y_mean = np.mean(win_va.Y_f, axis=1, keepdims=True)
        y_val_var_sum = float(np.sum((win_va.Y_f - y_mean) ** 2))

        return {
            "T_ini": T_ini,
            "T_f": T_f,
            "n_y": n_y,
            "N_tr": N_tr,
            "N_va": N_va,
            "m_eff": m_eff,
            "X0_std": X0_std,
            "P0": P0,
            "B0": B0,
            "QB": QB,
            "X_tr_p": X_tr_p,
            "P_tr_p": _poly_basis(X_tr_p, max_deg=poly_max_deg),
            "B_tr_p": B_tr_p,
            "X_tr_f": X_tr_f,
            "P_tr_f": _poly_basis(X_tr_f, max_deg=poly_max_deg),
            "B_tr_f": B_tr_f,
            "X_va_p": X_va_p,
            "P_va_p": _poly_basis(X_va_p, max_deg=poly_max_deg),
            "B_va_p": B_va_p,
            "X_va_f": X_va_f,
            "P_va_f": _poly_basis(X_va_f, max_deg=poly_max_deg),
            "B_va_f": B_va_f,
            "Y_tr_p_3d": Y_tr_p_3d,
            "Y_va_p_3d": Y_va_p_3d,
            "ones_tr": np.ones((1, N_tr), dtype=np.float64),
            "ones_va": np.ones((1, N_va), dtype=np.float64),
            "Vp_tr": Vp_tr,
            "Vf_tr": Vf_tr,
            "Vp_va": Vp_va,
            "Vf_va": Vf_va,
            "Yf_tr": win_tr.Y_f,
            "Yf_va": win_va.Y_f,
            "y_val_var_sum": y_val_var_sum,
        }

    def _eval_fold_pair_cv(
        self,
        win_A: BehavioralWindows,
        win_B: BehavioralWindows,
        lift_A: Optional[Callable[[np.ndarray], np.ndarray]],
        lift_B: Optional[Callable[[np.ndarray], np.ndarray]],
        mu_grid: np.ndarray,
        bil_A: Optional[Callable[..., np.ndarray]] = None,
        bil_B: Optional[Callable[..., np.ndarray]] = None,
        iter_1step: bool = False,
    ) -> Tuple[float, float]:
        """Strictly out-of-fold recursive 2-fold behavioral CV:
          - Fold A->B uses (lift_A, bil_A) fitted strictly inside D_A to predict D_B recursively.
          - Fold B->A uses (lift_B, bil_B) fitted strictly inside D_B to predict D_A recursively.
        """
        Z_p_A_tr = build_past_lifted_block(win_A, lift_A)
        Z_p_B_ev = build_past_lifted_block(win_B, lift_A)
        Z_p_B_tr = build_past_lifted_block(win_B, lift_B)
        Z_p_A_ev = build_past_lifted_block(win_A, lift_B)

        Vp_A, Vf_A = build_bilinear_inputs(win_A, bil_A) if bil_A is not None else (None, None)
        Vp_B, Vf_B = build_bilinear_inputs(win_B, bil_B) if bil_B is not None else (None, None)

        denom_B = float(np.sum((win_B.Y_f - np.mean(win_B.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12
        denom_A = float(np.sum((win_A.Y_f - np.mean(win_A.Y_f, axis=1, keepdims=True)) ** 2)) + 1e-12

        T_f, n_y = win_A.T_f, win_A.n_y
        ones_A = np.ones((1, win_A.N), dtype=np.float64)
        ones_B = np.ones((1, win_B.N), dtype=np.float64)

        if bil_A is None and bil_B is None and not iter_1step:
            m = win_A.m
            base_A_tr = np.vstack([ones_A, win_A.U_p, Z_p_A_tr])
            base_B_ev = np.vstack([ones_B, win_B.U_p, Z_p_B_ev])
            base_B_tr = np.vstack([ones_B, win_B.U_p, Z_p_B_tr])
            base_A_ev = np.vstack([ones_A, win_A.U_p, Z_p_A_ev])

            spec_AB = []
            spec_BA = []
            for k in range(1, T_f + 1):
                WA = np.vstack([base_A_tr, win_A.U_f[: k * m]])
                WB_ev = np.vstack([base_B_ev, win_B.U_f[: k * m]])
                GA = WA @ WA.T
                evA, VA = np.linalg.eigh(0.5 * (GA + GA.T))
                evA = np.maximum(evA, 0.0)
                YWA = (win_A.Y_f[(k - 1) * n_y : k * n_y] @ WA.T) @ VA
                VWB = VA.T @ WB_ev
                spec_AB.append((evA, YWA, VWB, win_B.Y_f[(k - 1) * n_y : k * n_y]))

                WB = np.vstack([base_B_tr, win_B.U_f[: k * m]])
                WA_ev = np.vstack([base_A_ev, win_A.U_f[: k * m]])
                GB = WB @ WB.T
                evB, VB = np.linalg.eigh(0.5 * (GB + GB.T))
                evB = np.maximum(evB, 0.0)
                YWB = (win_B.Y_f[(k - 1) * n_y : k * n_y] @ WB.T) @ VB
                VWA = VB.T @ WA_ev
                spec_BA.append((evB, YWB, VWA, win_A.Y_f[(k - 1) * n_y : k * n_y]))

            best_nmse = np.inf
            best_mu = float(mu_grid[0])
            for mu in mu_grid:
                mu_f = float(mu)
                err_B = 0.0
                err_A = 0.0
                for (evA, YWA, VWB, YBk), (evB, YWB, VWA, YAk) in zip(spec_AB, spec_BA):
                    pred_Bk = (YWA / (evA + mu_f)[None, :]) @ VWB
                    err_B += float(np.sum((YBk - pred_Bk) ** 2))
                    pred_Ak = (YWB / (evB + mu_f)[None, :]) @ VWA
                    err_A += float(np.sum((YAk - pred_Ak) ** 2))
                nmse = 0.5 * (err_B / denom_B + err_A / denom_A)
                if np.isfinite(nmse) and nmse < best_nmse:
                    best_nmse = nmse
                    best_mu = mu_f
            return best_nmse, best_mu

        # Precompute 1-step training Gram eigendecomposition for iterated lifted bilinear rollout
        Vp_A_ev = build_past_bilinear_inputs(win_A, bil_B) if bil_B is not None else win_A.U_p
        Vp_B_ev = build_past_bilinear_inputs(win_B, bil_A) if bil_A is not None else win_B.U_p
        Up_A_tr = Vp_A if Vp_A is not None else win_A.U_p
        Uf_A_tr = Vf_A if Vf_A is not None else win_A.U_f
        Up_B_tr = Vp_B if Vp_B is not None else win_B.U_p
        Uf_B_tr = Vf_B if Vf_B is not None else win_B.U_f
        m_eff_A = Uf_A_tr.shape[0] // T_f
        m_eff_B = Uf_B_tr.shape[0] // T_f

        W1_A = np.vstack([ones_A, Up_A_tr, Z_p_A_tr, Uf_A_tr[:m_eff_A]])
        GA1 = W1_A @ W1_A.T
        evA1, VA1 = np.linalg.eigh(0.5 * (GA1 + GA1.T))
        evA1 = np.maximum(evA1, 0.0)
        YWA1 = (win_A.Y_f[:n_y] @ W1_A.T) @ VA1

        W1_B = np.vstack([ones_B, Up_B_tr, Z_p_B_tr, Uf_B_tr[:m_eff_B]])
        GB1 = W1_B @ W1_B.T
        evB1, VB1 = np.linalg.eigh(0.5 * (GB1 + GB1.T))
        evB1 = np.maximum(evB1, 0.0)
        YWB1 = (win_B.Y_f[:n_y] @ W1_B.T) @ VB1

        def _fast_roll_1step(win_ev, ones_ev, Vp_ev_init, Zp_ev_init, P1, lift_fn, bil_fn, m_eff):
            N_ev = win_ev.Y_p.shape[1]
            T_ini_ev, m_in, tau_d = win_ev.T_ini, win_ev.m, win_ev.tau_d
            n_z_ev = Zp_ev_init.shape[0] // T_ini_ev
            S_cur = win_ev.S_anchor.T.copy()
            Vp_cur = Vp_ev_init.copy()
            Zp_cur = Zp_ev_init.copy()
            Yp = np.zeros((T_f * n_y, N_ev), dtype=np.float64)
            for k in range(1, T_f + 1):
                Uk = win_ev.U_f[(k - 1) * m_in : k * m_in].T
                Vk = eval_bilinear_v_step(S_cur, Uk, bil_fn).T
                Wev = np.vstack([ones_ev, Vp_cur, Zp_cur, Vk])
                Yhk = P1 @ Wev
                if not np.all(np.isfinite(Yhk)) or np.max(np.abs(Yhk)) > 1e6:
                    Yp.fill(1e9)
                    return Yp
                Yp[(k - 1) * n_y : k * n_y] = Yhk
                if k < T_f:
                    S_cur = Yhk.T if tau_d == 1 else np.hstack([S_cur[:, n_y:], Yhk.T])
                    if lift_fn is not None:
                        Phi_n = lift_fn(S_cur)
                        Z_n = np.vstack([Yhk, Phi_n.T]) if Phi_n.shape[1] > 0 else Yhk
                    else:
                        Z_n = Yhk
                    Zp_cur = Z_n if T_ini_ev == 1 else np.vstack([Zp_cur[n_z_ev:], Z_n])
                    if T_ini_ev > 1:
                        Vp_cur = Vk if T_ini_ev == 2 else np.vstack([Vp_cur[m_eff:], Vk])
            return Yp

        best_nmse = np.inf
        best_mu = float(mu_grid[0])
        for mu in mu_grid:
            mu_f = float(mu)
            P1_A = (YWA1 / (evA1 + mu_f)[None, :]) @ VA1.T
            P1_B = (YWB1 / (evB1 + mu_f)[None, :]) @ VB1.T
            pred_B = _fast_roll_1step(win_B, ones_B, Vp_B_ev, Z_p_B_ev, P1_A, lift_A, bil_A, m_eff_A)
            pred_A = _fast_roll_1step(win_A, ones_A, Vp_A_ev, Z_p_A_ev, P1_B, lift_B, bil_B, m_eff_B)
            nmse = 0.5 * (
                float(np.sum((win_B.Y_f - pred_B) ** 2)) / denom_B
                + float(np.sum((win_A.Y_f - pred_A) ** 2)) / denom_A
            )
            if np.isfinite(nmse) and nmse < best_nmse:
                best_nmse = nmse
                best_mu = mu_f
        return best_nmse, best_mu

    def _extract_krylov_in_fold(
        self,
        ds_fold: TrajectoryDataset,
        win_fold: BehavioralWindows,
        amb_template: AmbientRKHS,
        p_target_max: int,
        bil_fn_fold: Optional[Callable[..., np.ndarray]] = None,
        inner_seed: int = 31,
        force_1step: bool = False,
        allow_inner_split: bool = True,
    ) -> Tuple[
        AmbientRKHS,
        Dict[int, Optional[Callable[[np.ndarray], np.ndarray]]],
        Dict[int, np.ndarray],
        List[float],
        float,
    ]:
        """Fit preprocessing, inner-trajectory-validated FWL ridge penalties,
        supervised directions, and Schur-Cholesky whiteners strictly inside ds_fold.
        """
        cfg = self.config
        T_ini, T_f, tau_d = win_fold.T_ini, win_fold.T_f, win_fold.tau_d
        n_y = win_fold.n_y

        amb_fold = amb_template.clone_unfitted()
        Psi_fold = amb_fold.fit(win_fold.S_anchor.T).T
        D, N_fold = Psi_fold.shape

        # Inner trajectory-disjoint split (2-way symmetric inner ridge validation)
        use_inner_split = False
        win_in1 = win_in2 = None
        amb_in1 = amb_in2 = None
        Psi_11 = Psi_12 = Psi_22 = Psi_21 = None
        if allow_inner_split:
            try:
                ds_in1, ds_in2 = split_dataset_trajectories(
                    ds_fold, val_fraction=0.5, seed=inner_seed, stratify=True
                )
                win_in1 = extract_behavioral_windows(ds_in1, T_ini, T_f, tau_d)
                win_in2 = extract_behavioral_windows(ds_in2, T_ini, T_f, tau_d)
                if win_in1.N >= 10 and win_in2.N >= 10:
                    amb_in1 = amb_template.clone_unfitted()
                    Psi_11 = amb_in1.fit(win_in1.S_anchor.T).T
                    Psi_12 = amb_in1.transform(win_in2.S_anchor.T).T
                    amb_in2 = amb_template.clone_unfitted()
                    Psi_22 = amb_in2.fit(win_in2.S_anchor.T).T
                    Psi_21 = amb_in2.transform(win_in1.S_anchor.T).T
                    use_inner_split = True
            except ValueError:
                use_inner_split = False

        mu_0 = 1e-4
        if use_inner_split and win_in1 is not None and win_in2 is not None:
            mu_grid_0 = np.logspace(-7, 2, 13)
            _, mu_0 = self._eval_fold_pair_cv(
                win_in1, win_in2, None, None, mu_grid_0,
                bil_A=bil_fn_fold, bil_B=bil_fn_fold, iter_1step=force_1step,
            )

        mu_proj = min(1e-5, max(1e-9, 0.05 * mu_0))
        p_limit = min(p_target_max, D)
        a_grid = np.logspace(-3.5, 2.0, 18) if amb_fold.D_rff > 0 else np.logspace(-10, 2.0, 25)
        k_steps = (
            [1]
            if (bil_fn_fold is not None or force_1step)
            else sorted(set([1, min(2, T_f), max(1, T_f // 2), T_f]))
        )

        if bil_fn_fold is not None:
            Vp_fold, Vf_fold = build_bilinear_inputs(win_fold, bil_fn_fold)
            if use_inner_split and win_in1 is not None and win_in2 is not None:
                Vp_1, Vf_1 = build_bilinear_inputs(win_in1, bil_fn_fold)
                Vp_2, Vf_2 = build_bilinear_inputs(win_in2, bil_fn_fold)
            else:
                Vp_1 = Vf_1 = Vp_2 = Vf_2 = None
        else:
            Vp_fold, Vf_fold = win_fold.U_p, win_fold.U_f
            if use_inner_split and win_in1 is not None and win_in2 is not None:
                Vp_1, Vf_1 = win_in1.U_p, win_in1.U_f
                Vp_2, Vf_2 = win_in2.U_p, win_in2.U_f
            else:
                Vp_1 = Vf_1 = Vp_2 = Vf_2 = None
        m_eff = Vf_fold.shape[0] // T_f

        y_scales_fold = [
            float(
                np.linalg.norm(
                    win_fold.Y_f[(k - 1) * n_y : k * n_y]
                    - np.mean(win_fold.Y_f[(k - 1) * n_y : k * n_y], axis=1, keepdims=True)
                )
            ) + 1e-12
            for k in range(1, T_f + 1)
        ]

        lift_by_p: Dict[int, Optional[Callable[[np.ndarray], np.ndarray]]] = {0: None}
        W_by_p: Dict[int, np.ndarray] = {0: np.zeros((0, D), dtype=np.float64)}
        W_fold_list: List[np.ndarray] = []
        W_in1_list: List[np.ndarray] = []
        W_in2_list: List[np.ndarray] = []
        alpha_list: List[float] = []
        ones_fold = np.ones((1, N_fold), dtype=np.float64)

        def _inner_half_step(win_tr_i, win_va_i, amb_i, Psi_tr_i, Psi_va_i, W_i_list, Vp_tr_i, Vf_tr_i, Vp_va_i, Vf_va_i, r_idx):
            N_tr_i, N_va_i = win_tr_i.N, win_va_i.N
            ones_tr_i = np.ones((1, N_tr_i), dtype=np.float64)
            ones_va_i = np.ones((1, N_va_i), dtype=np.float64)
            if r_idx == 0 or len(W_i_list) == 0:
                c_lift = None
                Phi_a_i = np.zeros((0, N_tr_i), dtype=np.float64)
            else:
                Wm_i = np.vstack(W_i_list)
                Ao_i, Lo_i, Po_i = _schur_whiten_fit((Wm_i @ Psi_tr_i).T, win_tr_i.Y_anchor.T, eps_w=cfg.eps_white)
                Phi_a_i = Po_i.T
                c_lift = lambda S, Wm_c=Wm_i.copy(), Ao_c=Ao_i.copy(), Lo_c=Lo_i.copy(), amb_c=amb_i: _schur_whiten_apply(
                    amb_c.transform(S) @ Wm_c.T, S[:, -n_y:], Ao_c, Lo_c
                )
            Zp_t, _, _, Pf_t = build_lifted_blocks(win_tr_i, c_lift)
            Zp_v, _, _, Pf_v = build_lifted_blocks(win_va_i, c_lift)
            b_t = np.vstack([ones_tr_i, Vp_tr_i, Zp_t])
            b_v = np.vstack([ones_va_i, Vp_va_i, Zp_v])
            B_i = np.vstack([ones_tr_i, win_tr_i.Y_anchor, Phi_a_i])
            Psi_p_i = Psi_tr_i - (Psi_tr_i @ B_i.T) @ np.linalg.solve(B_i @ B_i.T + 1e-10 * np.eye(B_i.shape[0]), B_i)
            alphas_i = []
            C_i_blocks = []
            for k in k_steps:
                Wt = np.vstack([b_t, Vf_tr_i[: k * m_eff]])
                Wv = np.vstack([b_v, Vf_va_i[: k * m_eff]])
                Minv = np.linalg.inv(Wt @ Wt.T + mu_proj * np.eye(Wt.shape[0]))
                if cfg.enable_fwl:
                    Pp = (Psi_tr_i @ Wt.T) @ Minv
                    Xt, Xv = Psi_tr_i - Pp @ Wt, Psi_va_i - Pp @ Wv
                else:
                    Xt, Xv = Psi_tr_i, Psi_va_i
                Yt = win_tr_i.Y_f[(k - 1) * n_y : k * n_y]
                Yv = win_va_i.Y_f[(k - 1) * n_y : k * n_y]
                y_sc = float(np.linalg.norm(Yt - np.mean(Yt, axis=1, keepdims=True))) + 1e-12
                Clin = (Yt @ Wt.T) @ Minv
                gk = (cfg.horizon_decay ** (k - 1)) / y_sc
                Et, Ev = gk * (Yt - Clin @ Wt), gk * (Yv - Clin @ Wv)
                if k == 1 and r_idx > 0 and Pf_t.shape[0] >= r_idx:
                    P1t, P1v = Pf_t[:r_idx], Pf_v[:r_idx]
                    Cph = (P1t @ Wt.T) @ Minv
                    bt = cfg.closure_weight_s1 / (np.sqrt(N_tr_i * r_idx) + 1e-12)
                    Rt = np.vstack([Et, bt * (P1t - Cph @ Wt)])
                    Rv = np.vstack([Ev, bt * (P1v - Cph @ Wv)])
                else:
                    Rt, Rv = Et, Ev
                Ck_i, _, ak_i, _ = _cv_ridge_fit(Xt, Rt, Xv, Rv, alpha_grid=a_grid)
                alphas_i.append(ak_i)
                C_i_blocks.append(Ck_i)
            Ct_i = np.vstack(C_i_blocks)
            Ui, si, _ = np.linalg.svd(Ct_i @ Psi_p_i, full_matrices=False)
            if len(si) > 0 and si[0] > 1e-14:
                wi = (Ui[:, 0] @ Ct_i) / (si[0] + 1e-15)
                ni = np.linalg.norm(wi)
                if np.all(np.isfinite(wi)) and ni > 1e-14:
                    W_i_list.append(wi / ni)
            return alphas_i

        for r in range(p_limit):
            step_alphas: List[float] = []
            if use_inner_split and win_in1 is not None and win_in2 is not None:
                a_12 = _inner_half_step(win_in1, win_in2, amb_in1, Psi_11, Psi_12, W_in1_list, Vp_1, Vf_1, Vp_2, Vf_2, r)
                a_21 = _inner_half_step(win_in2, win_in1, amb_in2, Psi_22, Psi_21, W_in2_list, Vp_2, Vf_2, Vp_1, Vf_1, r)
                # Geometric mean of symmetric inner 2-fold ridge penalties, scaled to N_fold
                scale_f = N_fold / max(1.0, 0.5 * (win_in1.N + win_in2.N))
                step_alphas = [float(np.sqrt(x * y) * scale_f) for x, y in zip(a_12, a_21)]

            if r == 0:
                curr_lift = None
                Phi_anc = np.zeros((0, N_fold), dtype=np.float64)
            else:
                W_curr = np.vstack(W_fold_list)
                Ao, Lo, Phi_o = _schur_whiten_fit(
                    (W_curr @ Psi_fold).T, win_fold.Y_anchor.T, eps_w=cfg.eps_white
                )
                Phi_anc = Phi_o.T

                def _make_fold_lift(Wm=W_curr.copy(), Ao_c=Ao.copy(), Lo_c=Lo.copy(), amb_loc=amb_fold):
                    def _fn(S: np.ndarray) -> np.ndarray:
                        return _schur_whiten_apply(amb_loc.transform(S) @ Wm.T, S[:, -n_y:], Ao_c, Lo_c)
                    return _fn

                curr_lift = _make_fold_lift()

            Zp_f, _, _, Phi_f_fold = build_lifted_blocks(win_fold, curr_lift)
            base_f = np.vstack([ones_fold, Vp_fold, Zp_f])
            B_f = np.vstack([ones_fold, win_fold.Y_anchor, Phi_anc])
            G_bb_f = B_f @ B_f.T + 1e-10 * np.eye(B_f.shape[0], dtype=np.float64)
            Psi_perp_f = Psi_fold - (Psi_fold @ B_f.T) @ np.linalg.solve(G_bb_f, B_f)

            C_blocks = []
            used_alphas = []
            total_r_norm2 = 0.0
            for idx_k, k in enumerate(k_steps):
                Wk_f = np.vstack([base_f, Vf_fold[: k * m_eff]])
                Mk_f = Wk_f @ Wk_f.T + mu_proj * np.eye(Wk_f.shape[0], dtype=np.float64)
                Mk_f_inv = np.linalg.inv(Mk_f)
                if cfg.enable_fwl:
                    X_f = Psi_fold - ((Psi_fold @ Wk_f.T) @ Mk_f_inv) @ Wk_f
                else:
                    X_f = Psi_fold

                Yk_f = win_fold.Y_f[(k - 1) * n_y : k * n_y]
                gk_f = (cfg.horizon_decay ** (k - 1)) / y_scales_fold[k - 1]
                Ek_f = gk_f * (Yk_f - ((Yk_f @ Wk_f.T) @ Mk_f_inv) @ Wk_f)
                if k == 1 and r > 0:
                    P1_f = Phi_f_fold[:r]
                    beta_f = cfg.closure_weight_s1 / (np.sqrt(N_fold * r) + 1e-12)
                    Rk_f = np.vstack([Ek_f, beta_f * (P1_f - ((P1_f @ Wk_f.T) @ Mk_f_inv) @ Wk_f)])
                else:
                    Rk_f = Ek_f

                total_r_norm2 += float(np.sum(Rk_f ** 2))
                if idx_k < len(step_alphas):
                    ak_use = step_alphas[idx_k]
                    Ck_f = _ridge_fit_fixed_alpha(X_f, Rk_f, ak_use)
                else:
                    Ck_f, _, ak_use, _ = _cv_ridge_fit(X_f, Rk_f, None, None, alpha_grid=a_grid)
                C_blocks.append(Ck_f)
                used_alphas.append(ak_use)

            r_norm = float(np.sqrt(total_r_norm2))
            if r_norm < 1e-11:
                break

            C_tot = np.vstack(C_blocks)
            R_hat_state = C_tot @ Psi_perp_f
            U_s, s_s, _ = np.linalg.svd(R_hat_state, full_matrices=False)
            if len(s_s) == 0 or s_s[0] < 1e-10 * max(r_norm, 1.0):
                break

            w_new = (U_s[:, 0] @ C_tot) / (s_s[0] + 1e-15)
            if not np.all(np.isfinite(w_new)) or np.linalg.norm(w_new) < 1e-14:
                break
            w_new = w_new / np.linalg.norm(w_new)
            W_fold_list.append(w_new)
            alpha_list.append(float(np.median(used_alphas)))

            W_cand = np.vstack(W_fold_list)
            W_by_p[r + 1] = W_cand.copy()
            Ao_n, Lo_n, _ = _schur_whiten_fit(
                (W_cand @ Psi_fold).T, win_fold.Y_anchor.T, eps_w=cfg.eps_white
            )

            def _make_cand_lift(Wm=W_cand.copy(), Ao_c=Ao_n.copy(), Lo_c=Lo_n.copy(), amb_loc=amb_fold):
                G_c = solve_triangular(Lo_c, np.eye(Lo_c.shape[0], dtype=np.float64), lower=True)
                W_f = G_c @ Wm
                Ay_f = G_c @ Ao_c[1:, :].T
                b0_f = -(G_c @ Ao_c[0, :])

                def _fn(S: np.ndarray) -> np.ndarray:
                    return b0_f[None, :] + amb_loc.transform(S) @ W_f.T - S[:, -n_y:] @ Ay_f.T

                return _fn

            lift_by_p[r + 1] = _make_cand_lift()

        return amb_fold, lift_by_p, W_by_p, alpha_list, mu_0

    def _run_stage12_multikernel(
        self,
        ds_A: TrajectoryDataset,
        ds_B: TrajectoryDataset,
        dataset_all: TrajectoryDataset,
        win_A: BehavioralWindows,
        win_B: BehavioralWindows,
        win_all: BehavioralWindows,
        bil_A: Optional[Callable[..., np.ndarray]] = None,
        bil_B: Optional[Callable[..., np.ndarray]] = None,
        bil_all: Optional[Callable[..., np.ndarray]] = None,
        iter_1step: bool = False,
    ):
        """Fold-independent multi-library search, parsimonious order selection, and full refit."""
        cfg = self.config
        d_s = win_all.S_anchor.shape[0]
        use_wpca = (win_all.tau_d > 1) if cfg.wiener_pca_override is None else bool(cfg.wiener_pca_override)
        candidates = self._make_kernel_candidates(d_s, use_wiener_pca=use_wpca)

        results = []
        family_scores: Dict[str, Tuple[int, float]] = {}

        for amb_tmpl in candidates:
            if bil_A is not None or iter_1step:
                mu_grid = np.logspace(-8.0, 2.5, 17) if amb_tmpl.family == "poly" else np.logspace(-4.5, 2.5, 15)
            else:
                mu_grid = np.logspace(-9.0, 3.0, 25) if amb_tmpl.family == "poly" else np.logspace(-5.5, 3.0, 21)
            _, lift_A_map, _, _, _ = self._extract_krylov_in_fold(
                ds_A, win_A, amb_tmpl, cfg.p_max, bil_fn_fold=bil_A,
                inner_seed=cfg.seed + 31, force_1step=iter_1step,
            )
            _, lift_B_map, _, _, _ = self._extract_krylov_in_fold(
                ds_B, win_B, amb_tmpl, cfg.p_max, bil_fn_fold=bil_B,
                inner_seed=cfg.seed + 47, force_1step=iter_1step,
            )

            max_common_p = min(max(lift_A_map.keys()), max(lift_B_map.keys()))
            val_curve: Dict[int, Tuple[float, float]] = {}
            for p_cand in range(0, max_common_p + 1):
                nmse_p, mu_p = self._eval_fold_pair_cv(
                    win_A, win_B, lift_A_map[p_cand], lift_B_map[p_cand], mu_grid,
                    bil_A=bil_A, bil_B=bil_B, iter_1step=iter_1step,
                )
                val_curve[p_cand] = (nmse_p, mu_p)
                if nmse_p < 1e-11:
                    break

            raw_min = min(v[0] for v in val_curve.values())
            noise_floor = 0.65 * raw_min if use_wpca else 0.0

            def _pen_score(p_val: int, nmse_val: float) -> float:
                excess = max(0.0, nmse_val - noise_floor)
                return nmse_val + cfg.dim_penalty * p_val * excess

            pen_scores = {p: _pen_score(p, v[0]) for p, v in val_curve.items()}
            min_pen = min(pen_scores.values())
            tol_thresh = max(min_pen * (1.0 + cfg.parsimony_tol), min_pen + 1e-10)
            p_star = min(p for p, sc in pen_scores.items() if sc <= tol_thresh)
            best_nmse, best_mu = val_curve[p_star]

            family_scores[amb_tmpl.family] = (p_star, best_nmse)
            results.append((amb_tmpl, p_star, best_mu, best_nmse, val_curve, lift_A_map, lift_B_map))

        raw_min_fam = min(r[3] for r in results)
        nf_fam = 0.65 * raw_min_fam if use_wpca else 0.0
        pen_list = [r[3] + cfg.dim_penalty * r[1] * max(0.0, r[3] - nf_fam) for r in results]
        best_pen = min(pen_list)
        tol = max(best_pen * (1.0 + cfg.parsimony_tol), best_pen + 1e-10)
        winner = next(r for r, ps in zip(results, pen_list) if ps <= tol)
        amb_tmpl_w, p_w, mu_w, nmse_w, curve_w, lift_A_w, lift_B_w = winner

        # Refit winning library and p_w directions on 100% of offline dataset
        amb_all, lift_all_map, W_all_map, alphas_all, _ = self._extract_krylov_in_fold(
            dataset_all, win_all, amb_tmpl_w, p_w, bil_fn_fold=bil_all,
            inner_seed=cfg.seed + 17, force_1step=iter_1step,
        )
        p_actual = min(p_w, max(W_all_map.keys()))
        W_full = W_all_map[p_actual]
        lift_full = lift_all_map[p_actual]

        return (
            amb_tmpl_w,
            amb_all,
            p_actual,
            mu_w,
            nmse_w,
            W_full,
            lift_full,
            lift_A_w.get(p_actual),
            lift_B_w.get(p_actual),
            curve_w,
            family_scores,
            alphas_all[:p_actual],
        )

    def _fit_diagnostic_in_fold(
        self,
        ds_fold: TrajectoryDataset,
        win_fold: BehavioralWindows,
        state_lift_fold: Optional[Callable[[np.ndarray], np.ndarray]],
        mu_lin: float,
        mu_lifted: float,
        inner_seed: int = 61,
    ) -> dict:
        """Fit sequential 1-step residual operators and candidate auxiliary channels
        strictly inside ds_fold (using an inner split of ds_fold for ridge penalties).
        """
        cfg = self.config
        n_y, m, N_f = win_fold.n_y, win_fold.m, win_fold.N
        d_s = win_fold.S_anchor.shape[0]
        T_ini, T_f, tau_d = win_fold.T_ini, win_fold.T_f, win_fold.tau_d

        # Inner split for ridge regularization tuning
        has_inner = False
        win_1 = win_2 = None
        try:
            ds_1, ds_2 = split_dataset_trajectories(ds_fold, val_fraction=0.5, seed=inner_seed, stratify=True)
            win_1 = extract_behavioral_windows(ds_1, T_ini, T_f, tau_d)
            win_2 = extract_behavioral_windows(ds_2, T_ini, T_f, tau_d)
            has_inner = (win_1.N >= 10 and win_2.N >= 6)
        except ValueError:
            has_inner = False

        Y1_f = win_fold.Y_f[:n_y]
        Zp_0 = win_fold.Y_p
        Zp_p = build_past_lifted_block(win_fold, state_lift_fold)
        W0_f = np.vstack([np.ones((1, N_f)), win_fold.U_p, Zp_0, win_fold.U_curr])
        Wp_f = np.vstack([np.ones((1, N_f)), win_fold.U_p, Zp_p, win_fold.U_curr])

        # Select 1-step ridge penalties (mu_0_1s, mu_p_1s) strictly inside ds_fold
        mu_0_1s = mu_lin
        mu_p_1s = mu_lifted
        if has_inner and win_1 is not None and win_2 is not None:
            Y1_1, Y1_2 = win_1.Y_f[:n_y], win_2.Y_f[:n_y]
            W0_1 = np.vstack([np.ones((1, win_1.N)), win_1.U_p, win_1.Y_p, win_1.U_curr])
            W0_2 = np.vstack([np.ones((1, win_2.N)), win_2.U_p, win_2.Y_p, win_2.U_curr])
            Wp_1 = np.vstack([np.ones((1, win_1.N)), win_1.U_p, build_past_lifted_block(win_1, state_lift_fold), win_1.U_curr])
            Wp_2 = np.vstack([np.ones((1, win_2.N)), win_2.U_p, build_past_lifted_block(win_2, state_lift_fold), win_2.U_curr])

            def _tune_1step_mu(Wa: np.ndarray, Ya: np.ndarray, Wb: np.ndarray, Yb: np.ndarray) -> float:
                best_m, best_e = 1e-4, np.inf
                q_loc = Wa.shape[0]
                Ga, Gb = Wa @ Wa.T, Wb @ Wb.T
                for m_cand in np.logspace(-7, 2, 19):
                    Ca = (Ya @ Wa.T) @ np.linalg.inv(Ga + m_cand * np.eye(q_loc))
                    Cb = (Yb @ Wb.T) @ np.linalg.inv(Gb + m_cand * np.eye(q_loc))
                    e_tot = float(np.sum((Yb - Ca @ Wb) ** 2) + np.sum((Ya - Cb @ Wa) ** 2))
                    if np.isfinite(e_tot) and e_tot < best_e:
                        best_e, best_m = e_tot, float(m_cand)
                return best_m * (N_f / max(1.0, 0.5 * (win_1.N + win_2.N)))

            mu_0_1s = _tune_1step_mu(W0_1, Y1_1, W0_2, Y1_2)
            mu_p_1s = _tune_1step_mu(Wp_1, Y1_1, Wp_2, Y1_2)

        C0 = (Y1_f @ W0_f.T) @ np.linalg.inv(W0_f @ W0_f.T + mu_0_1s * np.eye(W0_f.shape[0]))
        Cp = (Y1_f @ Wp_f.T) @ np.linalg.inv(Wp_f @ Wp_f.T + mu_p_1s * np.eye(Wp_f.shape[0]))
        Rp_f = Y1_f - Cp @ Wp_f

        diag_rkhs = AmbientRKHS(d_s, "diag", (0.3, 0.8, 1.8), 35, cfg.poly_max_deg, seed=cfg.seed + 55)
        Psi_s_f = diag_rkhs.fit(win_fold.S_anchor.T).T
        assert diag_rkhs.mean_ is not None and diag_rkhs.std_ is not None
        diag_a_grid = np.logspace(-3.0, 3.0, 19)

        if has_inner and win_1 is not None and win_2 is not None:
            N_1 = win_1.N
            scale_n = N_f / max(1, N_1)
            Cp_1 = (Y1_1 @ Wp_1.T) @ np.linalg.inv(Wp_1 @ Wp_1.T + (mu_p_1s / scale_n) * np.eye(Wp_1.shape[0]))
            Rp_1 = Y1_1 - Cp_1 @ Wp_1
            Rp_2 = Y1_2 - Cp_1 @ Wp_2
            diag_1 = AmbientRKHS(d_s, "diag", (0.3, 0.8, 1.8), 35, cfg.poly_max_deg, seed=cfg.seed + 55)
            Psi_s_1 = diag_1.fit(win_1.S_anchor.T).T
            Psi_s_2 = diag_1.transform(win_2.S_anchor.T).T
            C_st_1, _, a_st, rel_st = _cv_ridge_fit(Psi_s_1, Rp_1, Psi_s_2, Rp_2, alpha_grid=diag_a_grid)
            if rel_st < 0.995:
                E1_1 = Rp_1 - C_st_1 @ Psi_s_1
                E1_2 = Rp_2 - C_st_1 @ Psi_s_2
                C_st = _ridge_fit_fixed_alpha(Psi_s_f, Rp_f, a_st * scale_n)
            else:
                E1_1, E1_2 = Rp_1, Rp_2
                C_st = np.zeros((n_y, Psi_s_f.shape[0]), dtype=np.float64)
        else:
            scale_n = 1.0
            C_st, _, _, rel_st = _cv_ridge_fit(Psi_s_f, Rp_f, alpha_grid=diag_a_grid)
            if rel_st >= 0.995:
                C_st = np.zeros_like(C_st)
            E1_1 = E1_2 = None

        E1_f = Rp_f - C_st @ Psi_s_f

        # Stage (b): pure input features standardized on win_fold
        u_mean = np.mean(win_fold.U_curr, axis=1, keepdims=True)
        u_std = np.std(win_fold.U_curr, axis=1, keepdims=True)
        u_std = np.where(u_std < 1e-8, 1.0, u_std)

        def _phi_u(U_mat: np.ndarray, um=u_mean, us=u_std) -> np.ndarray:
            Us = ((U_mat - um) / us).T
            return np.hstack([_poly_basis(Us, max_deg=3), np.tanh(Us)]).T

        Phi_u_f = _phi_u(win_fold.U_curr)
        if has_inner and win_1 is not None and win_2 is not None and E1_1 is not None and E1_2 is not None:
            um1 = np.mean(win_1.U_curr, axis=1, keepdims=True)
            us1 = np.where(np.std(win_1.U_curr, axis=1, keepdims=True) < 1e-8, 1.0, np.std(win_1.U_curr, axis=1, keepdims=True))
            Pu_1, Pu_2 = _phi_u(win_1.U_curr, um1, us1), _phi_u(win_2.U_curr, um1, us1)
            C_inp_1, _, a_inp, rel_inp = _cv_ridge_fit(Pu_1, E1_1, Pu_2, E1_2, alpha_grid=diag_a_grid)
            if rel_inp < 0.995:
                E2_1 = E1_1 - C_inp_1 @ Pu_1
                E2_2 = E1_2 - C_inp_1 @ Pu_2
                C_inp = _ridge_fit_fixed_alpha(Phi_u_f, E1_f, a_inp * scale_n)
            else:
                E2_1, E2_2 = E1_1, E1_2
                C_inp = np.zeros((n_y, Phi_u_f.shape[0]), dtype=np.float64)
        else:
            C_inp, _, _, rel_inp = _cv_ridge_fit(Phi_u_f, E1_f, alpha_grid=diag_a_grid)
            if rel_inp >= 0.995:
                C_inp = np.zeros_like(C_inp)
            E2_1 = E2_2 = None

        E2_f = E1_f - C_inp @ Phi_u_f

        # Stage (c): polynomial state-input Kronecker and Theorem-2 Chen-Fliess ZOH channels
        s_mean_f = diag_rkhs.mean_.copy()
        s_std_f = diag_rkhs.std_.copy()
        inv_s_std = 1.0 / s_std_f

        def _c2_cap(Z: np.ndarray, B: float = 4.0) -> np.ndarray:
            az = np.abs(Z)
            if not np.any(az > B):
                return Z
            return np.where(az <= B, Z, np.sign(Z) * (B + np.tanh(np.maximum(0.0, az - B))))

        def _c2_cap_and_der(Z: np.ndarray, B: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
            az = np.abs(Z)
            if not np.any(az > B):
                return Z, np.ones_like(Z)
            ex = np.maximum(0.0, az - B)
            th = np.tanh(ex)
            val = np.where(az <= B, Z, np.sign(Z) * (B + th))
            der = np.where(az <= B, 1.0, 1.0 - th ** 2)
            return val, der

        n_p2_bil = d_s * (d_s + 1) // 2
        D_b_tot = d_s + n_p2_bil
        I_ds_static = np.eye(d_s, dtype=np.float64)
        spec2_bil = _get_poly_spec(d_s, 2)

        def _bil_state_basis_1d(s_1d: np.ndarray, sm=s_mean_f, inv_ss=inv_s_std) -> np.ndarray:
            z0 = (s_1d - sm) * inv_ss
            az = np.abs(z0)
            ss_c = np.where(az <= 4.0, z0, np.sign(z0) * (4.0 + np.tanh(np.maximum(0.0, az - 4.0)))) if np.any(az > 4.0) else z0
            out = np.empty(D_b_tot, dtype=np.float64)
            out[:d_s] = ss_c
            out[d_s:] = ss_c[spec2_bil["ia2"]] * ss_c[spec2_bil["ib2"]]
            return out

        def _bil_state_basis_and_jac_1d(s_1d: np.ndarray, sm=s_mean_f, inv_ss=inv_s_std):
            z0 = (s_1d - sm) * inv_ss
            az = np.abs(z0)
            if np.any(az > 4.0):
                th = np.tanh(np.maximum(0.0, az - 4.0))
                ss_c = np.where(az <= 4.0, z0, np.sign(z0) * (4.0 + th))
                dss = (1.0 - np.where(az <= 4.0, 0.0, th ** 2)) * inv_ss
            else:
                ss_c = z0
                dss = inv_ss
            bs_1d = np.empty(D_b_tot, dtype=np.float64)
            bs_1d[:d_s] = ss_c
            bs_1d[d_s:] = ss_c[spec2_bil["ia2"]] * ss_c[spec2_bil["ib2"]]

            J_ss = np.zeros((D_b_tot, d_s), dtype=np.float64)
            J_ss[:d_s, :] = I_ds_static
            for v_i in range(d_s):
                c2_v, m2_v, o2_v = spec2_bil["jac2"][v_i]
                J_ss[d_s + c2_v, v_i] = ss_c[o2_v] * m2_v[0]
            return bs_1d, J_ss * dss[None, :], ss_c, dss

        def _bil_state_basis(S_raw: np.ndarray, sm=s_mean_f, ss=s_std_f) -> np.ndarray:
            K_loc = S_raw.shape[0]
            Ss = _c2_cap((S_raw - sm) / ss, B=4.0)
            P2 = _poly_basis(Ss, max_deg=2)
            out = np.empty((K_loc, D_b_tot), dtype=np.float64)
            out[: , :d_s] = Ss
            out[:, d_s:] = P2
            return out

        def _bil_state_basis_and_jac(S_raw: np.ndarray, sm=s_mean_f, ss=s_std_f):
            K_loc = S_raw.shape[0]
            Z0 = (S_raw - sm) / ss
            Ss, g_der = _c2_cap_and_der(Z0, B=4.0)
            dSs_diag = g_der / ss[None, :]
            P2, J_P2 = _poly_basis_and_jac(Ss, max_deg=2)
            Bs = np.empty((K_loc, D_b_tot), dtype=np.float64)
            Bs[:, :d_s] = Ss
            Bs[:, d_s:] = P2

            J_Bs_Ss = np.empty((K_loc, D_b_tot, d_s), dtype=np.float64)
            J_Bs_Ss[:, :d_s, :] = I_ds_static[None, :, :]
            J_Bs_Ss[:, d_s:, :] = J_P2
            J_Bs_S = J_Bs_Ss * dSs_diag[:, None, :]
            return Bs, J_Bs_S, Ss, dSs_diag

        Bs_f = _bil_state_basis(win_fold.S_anchor.T)
        bs_mean = np.mean(Bs_f, axis=0, keepdims=True)
        bs_std = np.where(np.std(Bs_f, axis=0, keepdims=True) < 1e-8, 1.0, np.std(Bs_f, axis=0, keepdims=True))
        Bs_f_n = (Bs_f - bs_mean) / bs_std
        D_b = Bs_f_n.shape[1]
        Phi_bil_f = (Bs_f_n[:, :, None] * win_fold.U_curr.T[:, None, :]).reshape(N_f, D_b * m).T

        if has_inner and win_1 is not None and win_2 is not None and E2_1 is not None and E2_2 is not None:
            sm1 = np.mean(win_1.S_anchor.T, axis=0)
            ss1 = np.where(np.std(win_1.S_anchor.T, axis=0) < 1e-8, 1.0, np.std(win_1.S_anchor.T, axis=0))
            Bs_1 = _bil_state_basis(win_1.S_anchor.T, sm1, ss1)
            Bs_2 = _bil_state_basis(win_2.S_anchor.T, sm1, ss1)
            bm1 = np.mean(Bs_1, axis=0, keepdims=True)
            bs1 = np.where(np.std(Bs_1, axis=0, keepdims=True) < 1e-8, 1.0, np.std(Bs_1, axis=0, keepdims=True))
            Pb_1 = (((Bs_1 - bm1) / bs1)[:, :, None] * win_1.U_curr.T[:, None, :]).reshape(win_1.N, D_b * m).T
            Pb_2 = (((Bs_2 - bm1) / bs1)[:, :, None] * win_2.U_curr.T[:, None, :]).reshape(win_2.N, D_b * m).T
            _, _, a_bil, _ = _cv_ridge_fit(Pb_1, E2_1, Pb_2, E2_2, alpha_grid=diag_a_grid)
            C_bil = _ridge_fit_fixed_alpha(Phi_bil_f, E2_f, a_bil * scale_n)
        else:
            C_bil, _, _, _ = _cv_ridge_fit(Phi_bil_f, E2_f, alpha_grid=diag_a_grid)

        # Build candidate Class A (Kronecker) via two-sided FWL + Krylov response SVD
        M1_inv = np.linalg.inv(Wp_f @ Wp_f.T + 1e-6 * np.eye(Wp_f.shape[0]))
        Phi_bil_fwl = Phi_bil_f - ((Phi_bil_f @ Wp_f.T) @ M1_inv) @ Wp_f
        Ry_fwl = Y1_f - ((Y1_f @ Wp_f.T) @ M1_inv) @ Wp_f
        sy_fwl = float(np.sqrt(np.mean(Ry_fwl ** 2))) + 1e-12
        tgt_blocks_f = [Ry_fwl / sy_fwl]
        p_phi_rows = 0
        if state_lift_fold is not None:
            Phi1_f = state_lift_fold(win_fold.S_f[0]).T
            if Phi1_f.shape[0] > 0:
                p_phi_rows = Phi1_f.shape[0]
                Rphi_fwl = Phi1_f - ((Phi1_f @ Wp_f.T) @ M1_inv) @ Wp_f
                sphi_fwl = float(np.sqrt(np.mean(Rphi_fwl ** 2))) + 1e-12
                tgt_blocks_f.append(0.25 * (Rphi_fwl / sphi_fwl))

        need_p2_aug = (n_y + p_phi_rows) < 5
        if need_p2_aug:
            Ss_nxt_f = _c2_cap((win_fold.S_f[0] - s_mean_f) / s_std_f, B=4.0)
            P2_nxt_raw = _poly_basis(Ss_nxt_f, max_deg=2)
            p2m_f = np.mean(P2_nxt_raw, axis=0, keepdims=True)
            p2s_f = np.where(np.std(P2_nxt_raw, axis=0, keepdims=True) < 1e-8, 1.0, np.std(P2_nxt_raw, axis=0, keepdims=True))
            P2_nxt_f = ((P2_nxt_raw - p2m_f) / p2s_f).T
            Rp2_fwl = P2_nxt_f - ((P2_nxt_f @ Wp_f.T) @ M1_inv) @ Wp_f
            sp2_fwl = float(np.sqrt(np.mean(Rp2_fwl ** 2))) + 1e-12
            tgt_blocks_f.append(0.15 * (Rp2_fwl / sp2_fwl))
        R_tgt_fwl = np.vstack(tgt_blocks_f)

        zoh_a_grid = np.logspace(-6.0, 3.0, 19)
        C_bil_fwl, _, _, _ = _cv_ridge_fit(Phi_bil_fwl, R_tgt_fwl, alpha_grid=zoh_a_grid)
        C_bil_mat = C_bil_fwl.reshape(-1, D_b, m).transpose(0, 2, 1).reshape(-1, D_b)
        U_b_resp, _, _ = np.linalg.svd(C_bil_mat @ Bs_f_n.T, full_matrices=False)
        W_b_dirs = U_b_resp.T @ C_bil_mat
        W_b_dirs = W_b_dirs / np.maximum(np.linalg.norm(W_b_dirs, axis=1, keepdims=True), 1e-12)

        cand_kronecker: Dict[int, Callable[[np.ndarray], np.ndarray]] = {}
        for pb in range(1, min(cfg.p_bil_max, W_b_dirs.shape[0]) + 1):
            Wb = W_b_dirs[:pb]
            F_b = Bs_f_n @ Wb.T
            Cov_b = (F_b.T @ F_b) / max(1, N_f) + 1e-6 * np.eye(pb, dtype=np.float64)
            Lb = np.linalg.cholesky(0.5 * (Cov_b + Cov_b.T))
            Gb = solve_triangular(Lb, np.eye(pb, dtype=np.float64), lower=True)
            Wb_norm = Gb @ Wb

            def _make_bil(Wm=Wb_norm.copy(), bsm=bs_mean.copy(), bss=bs_std.copy()):
                W_eff = Wm / bss  # (pb, D_b)
                b_eff = -(bsm[0] @ W_eff.T)

                def _bfn(S: np.ndarray) -> np.ndarray:
                    if S.shape[0] == 1:
                        return (b_eff + W_eff @ _bil_state_basis_1d(S[0]))[None, :]
                    return b_eff[None, :] + _bil_state_basis(S) @ W_eff.T

                def _bfn_vj(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                    if S.shape[0] == 1:
                        bs1, J1, _, _ = _bil_state_basis_and_jac_1d(S[0])
                        return (b_eff + W_eff @ bs1)[None, :], (W_eff @ J1)[None, :, :]
                    Bs, J_Bs_S, _, _ = _bil_state_basis_and_jac(S)
                    val = b_eff[None, :] + Bs @ W_eff.T
                    jac = np.einsum("pd,kdm->kpm", W_eff, J_Bs_S)
                    return val, jac

                _bfn.value_and_jac = _bfn_vj  # type: ignore[attr-defined]
                _bfn.raw_dim = D_b  # type: ignore[attr-defined]
                return _bfn

            cand_kronecker[pb] = _make_bil()

        # Build candidate Class B (Theorem-2 Chen-Fliess ZOH channels) via FWL Krylov response SVD
        u_m_tr = u_mean.T
        u_s_tr = u_std.T
        inv_us_1d = 1.0 / u_s_tr[0]
        u2_pairs = [(i_u, j_u) for i_u in range(m) for j_u in range(i_u, m)]
        m2 = len(u2_pairs)
        u2_i = np.array([p[0] for p in u2_pairs], dtype=np.intp)
        u2_j = np.array([p[1] for p in u2_pairs], dtype=np.intp)
        off_u2 = D_b * m
        off_su2 = off_u2 + m2
        off_u3 = off_su2 + d_s * m2
        D_xi_tot = off_u3 + m

        def _zoh_xi_raw(S_raw: np.ndarray, U_raw: np.ndarray) -> np.ndarray:
            K_loc = S_raw.shape[0]
            Ss = _c2_cap((S_raw - s_mean_f) / s_std_f, B=4.0)
            Us = (U_raw - u_m_tr) / u_s_tr
            B1 = (_bil_state_basis(S_raw) - bs_mean) / bs_std
            U2 = Us[:, u2_i] * Us[:, u2_j]
            out = np.empty((K_loc, D_xi_tot), dtype=np.float64)
            out[:, :off_u2] = (B1[:, :, None] * Us[:, None, :]).reshape(K_loc, off_u2)
            out[:, off_u2:off_su2] = U2
            out[:, off_su2:off_u3] = (Ss[:, :, None] * U2[:, None, :]).reshape(K_loc, d_s * m2)
            out[:, off_u3:] = Us ** 3
            return out

        def _zoh_xi_raw_and_jac(S_raw: np.ndarray, U_raw: np.ndarray):
            K_loc = S_raw.shape[0]
            Bs, J_Bs_S, Ss, dSs_diag = _bil_state_basis_and_jac(S_raw)
            B1 = (Bs - bs_mean) / bs_std
            J_B1_S = J_Bs_S / bs_std[:, :, None]
            Us = (U_raw - u_m_tr) / u_s_tr
            U2 = Us[:, u2_i] * Us[:, u2_j]

            J_U2_U = np.zeros((K_loc, m2, m), dtype=np.float64)
            for q_idx, (iu, ju) in enumerate(u2_pairs):
                if iu == ju:
                    J_U2_U[:, q_idx, iu] = (2.0 * Us[:, iu]) * inv_us_1d[iu]
                else:
                    J_U2_U[:, q_idx, iu] = Us[:, ju] * inv_us_1d[iu]
                    J_U2_U[:, q_idx, ju] = Us[:, iu] * inv_us_1d[ju]

            Xi_out = np.empty((K_loc, D_xi_tot), dtype=np.float64)
            jS_out = np.zeros((K_loc, D_xi_tot, d_s), dtype=np.float64)
            jU_out = np.zeros((K_loc, D_xi_tot, m), dtype=np.float64)

            Xi_out[:, :off_u2] = (B1[:, :, None] * Us[:, None, :]).reshape(K_loc, off_u2)
            jS_out[:, :off_u2, :] = (J_B1_S[:, :, None, :] * Us[:, None, :, None]).reshape(K_loc, off_u2, d_s)
            for j_u in range(m):
                jU_out[:, j_u:off_u2:m, j_u] = B1 * inv_us_1d[j_u]

            Xi_out[:, off_u2:off_su2] = U2
            jU_out[:, off_u2:off_su2, :] = J_U2_U

            Xi_out[:, off_su2:off_u3] = (Ss[:, :, None] * U2[:, None, :]).reshape(K_loc, d_s * m2)
            for c_i in range(d_s):
                r0_c = off_su2 + c_i * m2
                jS_out[:, r0_c : r0_c + m2, c_i] = dSs_diag[:, c_i : c_i + 1] * U2
            jU_out[:, off_su2:off_u3, :] = (Ss[:, :, None, None] * J_U2_U[:, None, :, :]).reshape(K_loc, d_s * m2, m)

            Xi_out[:, off_u3:] = Us ** 3
            for j_u in range(m):
                jU_out[:, off_u3 + j_u, j_u] = (3.0 * (Us[:, j_u] ** 2)) * inv_us_1d[j_u]
            return Xi_out, jS_out, jU_out

        Xi_raw_f = _zoh_xi_raw(win_fold.S_anchor.T, win_fold.U_curr.T)
        xi_mean = np.mean(Xi_raw_f, axis=0, keepdims=True)
        xi_std = np.where(np.std(Xi_raw_f, axis=0, keepdims=True) < 1e-8, 1.0, np.std(Xi_raw_f, axis=0, keepdims=True))
        Xi_f = ((Xi_raw_f - xi_mean) / xi_std).T
        Xi_fwl_f = Xi_f - ((Xi_f @ Wp_f.T) @ M1_inv) @ Wp_f

        if has_inner and win_1 is not None and win_2 is not None:
            Xi_1 = ((_zoh_xi_raw(win_1.S_anchor.T, win_1.U_curr.T) - xi_mean) / xi_std).T
            Xi_2 = ((_zoh_xi_raw(win_2.S_anchor.T, win_2.U_curr.T) - xi_mean) / xi_std).T
            M1_1_inv = np.linalg.inv(Wp_1 @ Wp_1.T + 1e-6 * np.eye(Wp_1.shape[0]))
            P_xi_1 = (Xi_1 @ Wp_1.T) @ M1_1_inv
            Py_1 = (Y1_1 @ Wp_1.T) @ M1_1_inv
            Ry_1 = Y1_1 - Py_1 @ Wp_1
            Ry_2 = Y1_2 - Py_1 @ Wp_2
            sy_1 = float(np.sqrt(np.mean(Ry_1 ** 2))) + 1e-12
            rt1_list = [Ry_1 / sy_1]
            rt2_list = [Ry_2 / sy_1]

            if state_lift_fold is not None:
                Phi1_1 = state_lift_fold(win_1.S_f[0]).T
                Phi1_2 = state_lift_fold(win_2.S_f[0]).T
                if Phi1_1.shape[0] > 0:
                    P_ph_1 = (Phi1_1 @ Wp_1.T) @ M1_1_inv
                    Rph_1 = Phi1_1 - P_ph_1 @ Wp_1
                    Rph_2 = Phi1_2 - P_ph_1 @ Wp_2
                    sph_1 = float(np.sqrt(np.mean(Rph_1 ** 2))) + 1e-12
                    rt1_list.append(0.25 * (Rph_1 / sph_1))
                    rt2_list.append(0.25 * (Rph_2 / sph_1))
            if need_p2_aug:
                P2n_1 = ((_poly_basis(_c2_cap((win_1.S_f[0] - s_mean_f) / s_std_f, B=4.0), max_deg=2) - p2m_f) / p2s_f).T
                P2n_2 = ((_poly_basis(_c2_cap((win_2.S_f[0] - s_mean_f) / s_std_f, B=4.0), max_deg=2) - p2m_f) / p2s_f).T
                Pp2_1 = (P2n_1 @ Wp_1.T) @ M1_1_inv
                Rp2_1 = P2n_1 - Pp2_1 @ Wp_1
                Rp2_2 = P2n_2 - Pp2_1 @ Wp_2
                sp2_1 = float(np.sqrt(np.mean(Rp2_1 ** 2))) + 1e-12
                rt1_list.append(0.15 * (Rp2_1 / sp2_1))
                rt2_list.append(0.15 * (Rp2_2 / sp2_1))
            Rt_1, Rt_2 = np.vstack(rt1_list), np.vstack(rt2_list)
            _, _, a_zoh, _ = _cv_ridge_fit(Xi_1 - P_xi_1 @ Wp_1, Rt_1, Xi_2 - P_xi_1 @ Wp_2, Rt_2, alpha_grid=zoh_a_grid)
            C_zoh = _ridge_fit_fixed_alpha(Xi_fwl_f, R_tgt_fwl, a_zoh * scale_n)
        else:
            C_zoh, _, _, _ = _cv_ridge_fit(Xi_fwl_f, R_tgt_fwl, alpha_grid=zoh_a_grid)

        U_z_resp, _, _ = np.linalg.svd(C_zoh @ Xi_fwl_f, full_matrices=False)
        W_z_dirs = U_z_resp.T @ C_zoh
        W_z_dirs = W_z_dirs / np.maximum(np.linalg.norm(W_z_dirs, axis=1, keepdims=True), 1e-12)

        cand_zoh: Dict[int, Callable[..., np.ndarray]] = {}
        for pv in range(1, min(cfg.p_zoh_max, W_z_dirs.shape[0]) + 1):
            Wz = W_z_dirs[:pv]
            F_z = Xi_f.T @ Wz.T
            Cov_z = (F_z.T @ F_z) / max(1, N_f) + 1e-6 * np.eye(pv, dtype=np.float64)
            Lz = np.linalg.cholesky(0.5 * (Cov_z + Cov_z.T))
            Gz = solve_triangular(Lz, np.eye(pv, dtype=np.float64), lower=True)
            Wz_norm = Gz @ Wz

            def _make_zoh(Wm=Wz_norm.copy(), xm=xi_mean.copy(), xs=xi_std.copy()):
                Wz_eff = Wm / xs  # (pv, D_xi)
                bz_eff = -(xm[0] @ Wz_eff.T)
                W_su = (Wz_eff[:, :off_u2].reshape(Wm.shape[0], D_b, m) / bs_std[0, None, :, None])
                b_su = -np.einsum("d,pdj->pj", bs_mean[0], W_su)
                W_u2 = Wz_eff[:, off_u2:off_su2]
                W_ssu2 = Wz_eff[:, off_su2:off_u3].reshape(Wm.shape[0], d_s, m2)
                W_u3 = Wz_eff[:, off_u3:]
                um_1d = u_m_tr[0]

                def _zfn(S: np.ndarray, U: np.ndarray) -> np.ndarray:
                    if S.shape[0] == 1:
                        bs1, _, ss1, _ = _bil_state_basis_and_jac_1d(S[0])
                        us1 = (U[0] - um_1d) * inv_us_1d
                        u2_1 = us1[u2_i] * us1[u2_j]
                        c_u = b_su + np.einsum("pdj,d->pj", W_su, bs1)
                        c_u2 = W_u2 + np.einsum("pcm,c->pm", W_ssu2, ss1)
                        v1 = bz_eff + c_u @ us1 + c_u2 @ u2_1 + W_u3 @ (us1 ** 3)
                        return v1[None, :]
                    return (_zoh_xi_raw(S, U) - xm) @ Wz_eff.T

                def _zfn_vj(S: np.ndarray, U: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                    if S.shape[0] == 1:
                        bs1, J1, ss1, dss1 = _bil_state_basis_and_jac_1d(S[0])
                        us1 = (U[0] - um_1d) * inv_us_1d
                        u2_1 = us1[u2_i] * us1[u2_j]
                        c_u = b_su + np.einsum("pdj,d->pj", W_su, bs1)
                        c_u2 = W_u2 + np.einsum("pcm,c->pm", W_ssu2, ss1)
                        v1 = bz_eff + c_u @ us1 + c_u2 @ u2_1 + W_u3 @ (us1 ** 3)

                        W_su_u = np.einsum("pdj,j->pd", W_su, us1)
                        W_ss_u2 = np.einsum("pcm,m->pc", W_ssu2, u2_1)
                        dS1 = W_su_u @ J1 + W_ss_u2 * dss1[None, :]

                        du2_du = np.zeros((m2, m), dtype=np.float64)
                        for q_i, (iu, ju) in enumerate(u2_pairs):
                            if iu == ju:
                                du2_du[q_i, iu] = (2.0 * us1[iu]) * inv_us_1d[iu]
                            else:
                                du2_du[q_i, iu] = us1[ju] * inv_us_1d[iu]
                                du2_du[q_i, ju] = us1[iu] * inv_us_1d[ju]
                        dU1 = (c_u + W_u3 * (3.0 * (us1 ** 2))[None, :]) * inv_us_1d[None, :] + c_u2 @ du2_du
                        return v1[None, :], dS1[None, :, :], dU1[None, :, :]

                    Xi_r, J_Xi_S, J_Xi_U = _zoh_xi_raw_and_jac(S, U)
                    val = (Xi_r - xm) @ Wz_eff.T
                    dS = np.einsum("px,kxd->kpd", Wz_eff, J_Xi_S)
                    dU = np.einsum("px,kxj->kpj", Wz_eff, J_Xi_U)
                    return val, dS, dU

                _zfn.is_zoh_ulift = True  # type: ignore[attr-defined]
                _zfn.value_and_jac = _zfn_vj  # type: ignore[attr-defined]
                _zfn.raw_dim = D_xi_tot  # type: ignore[attr-defined]
                return _zfn

            cand_zoh[pv] = _make_zoh()

        def eval_on_untouched(win_ev: BehavioralWindows) -> Tuple[float, float, float, float, float, float]:
            N_ev = win_ev.N
            Y1_ev = win_ev.Y_f[:n_y]
            denom_ev = float(np.sum((Y1_ev - np.mean(Y1_ev, axis=1, keepdims=True)) ** 2))
            W0_ev = np.vstack([np.ones((1, N_ev)), win_ev.U_p, win_ev.Y_p, win_ev.U_curr])
            Wp_ev = np.vstack([np.ones((1, N_ev)), win_ev.U_p, build_past_lifted_block(win_ev, state_lift_fold), win_ev.U_curr])
            R0_ev = Y1_ev - C0 @ W0_ev
            Rp_ev = Y1_ev - Cp @ Wp_ev
            E1_ev = Rp_ev - C_st @ diag_rkhs.transform(win_ev.S_anchor.T).T
            E2_ev = E1_ev - C_inp @ _phi_u(win_ev.U_curr)
            Bs_ev_n = (_bil_state_basis(win_ev.S_anchor.T) - bs_mean) / bs_std
            Phi_bil_ev = (Bs_ev_n[:, :, None] * win_ev.U_curr.T[:, None, :]).reshape(N_ev, D_b * m).T
            E3_ev = E2_ev - C_bil @ Phi_bil_ev
            return (
                float(np.sum(R0_ev ** 2)),
                float(np.sum(Rp_ev ** 2)),
                float(np.sum(E1_ev ** 2)),
                float(np.sum(E2_ev ** 2)),
                float(np.sum(E3_ev ** 2)),
                denom_ev,
            )

        return {
            "eval_on_untouched": eval_on_untouched,
            "cand_kronecker": cand_kronecker,
            "cand_zoh": cand_zoh,
        }

    def _compute_certificate_and_bilinear(
        self,
        ds_A: TrajectoryDataset,
        ds_B: TrajectoryDataset,
        dataset_all: TrajectoryDataset,
        win_A: BehavioralWindows,
        win_B: BehavioralWindows,
        win_all: BehavioralWindows,
        lift_A: Optional[Callable[[np.ndarray], np.ndarray]],
        lift_B: Optional[Callable[[np.ndarray], np.ndarray]],
        lift_all: Optional[Callable[[np.ndarray], np.ndarray]],
        mu_lin: float,
        mu_lifted: float,
        selected_family: str,
        amb_tmpl_ref: Optional[AmbientRKHS] = None,
        p_state_ref: int = 4,
    ) -> Tuple[
        NonlinearityCertificate,
        Optional[Callable[..., np.ndarray]],
        Optional[Callable[..., np.ndarray]],
        Optional[Callable[..., np.ndarray]],
    ]:
        """Compute out-of-fold clamped sequential validation-error reductions and
        select low-rank auxiliary channels via recursive multi-step CV.
        """
        cfg = self.config
        diag_A = self._fit_diagnostic_in_fold(ds_A, win_A, lift_A, mu_lin, mu_lifted, inner_seed=cfg.seed + 61)
        diag_B = self._fit_diagnostic_in_fold(ds_B, win_B, lift_B, mu_lin, mu_lifted, inner_seed=cfg.seed + 79)

        e0_B, ep_B, e1_B, e2_B, e3_B, den_B = diag_A["eval_on_untouched"](win_B)
        e0_A, ep_A, e1_A, e2_A, e3_A, den_A = diag_B["eval_on_untouched"](win_A)

        e0 = e0_B + e0_A
        ep = ep_B + ep_A
        e1_raw = e1_B + e1_A
        e2_raw = e2_B + e2_A
        e3_raw = e3_B + e3_A
        y1_denom = den_B + den_A + 1e-12

        lin_nmse = e0 / y1_denom
        lift_nmse = ep / y1_denom

        if e0 < 1e-12:
            cert = NonlinearityCertificate(
                linear_1step_nmse=lin_nmse,
                lifted_1step_nmse=lift_nmse,
                state_captured_fraction=1.0,
                state_remaining_fraction=0.0,
                input_nonlin_fraction=0.0,
                bilinear_fraction=0.0,
                noise_lag_floor_fraction=0.0,
                recommend_bilinear=False,
                selected_kernel_family=selected_family,
            )
            return cert, None, None, None

        # Exact running-minimum clamping starting from e0_tilde = e0 (paper Eq. (21))
        e0_tilde = e0
        e1_tilde = min(e0_tilde, ep)
        e2_tilde = min(e1_tilde, e1_raw)
        e3_tilde = min(e2_tilde, e2_raw)
        e4_tilde = min(e3_tilde, e3_raw)

        rho_captured = (e0_tilde - e1_tilde) / e0_tilde
        rho_state_rem = (e1_tilde - e2_tilde) / e0_tilde
        rho_input = (e2_tilde - e3_tilde) / e0_tilde
        rho_bil = (e3_tilde - e4_tilde) / e0_tilde
        rho_floor = e4_tilde / e0_tilde
        rho_aux_post = (e2_tilde - e4_tilde) / e1_tilde if e1_tilde > 1e-12 else 0.0

        recommend_bil = (
            cfg.enable_auto_bilinear
            and max(rho_bil + rho_input, rho_aux_post) >= cfg.bilinear_threshold
            and (e2_tilde - e4_tilde) / y1_denom > 1e-4
        )

        bil_A_sel = bil_B_sel = bil_all_sel = None
        p_bil_sel = 0
        p_v_sel = 0
        ch_kind_sel = "none"

        if recommend_bil:
            mu_probe = np.logspace(-7.5, 1.5, 8)
            base_cv_nmse, _ = self._eval_fold_pair_cv(win_A, win_B, lift_A, lift_B, mu_probe)
            all_cands = self._make_kernel_candidates(
                win_all.S_anchor.shape[0], use_wiener_pca=(win_all.tau_d > 1)
            )
            probe_tmpls = [c for c in all_cands if c.family in ("poly", "multiscale")]
            p_probe = min(cfg.p_max, 6)

            # When direct state-only CV exceeds 0.08, also measure state-only iterated P_1 CV
            # so auxiliary channels are retained ONLY if they beat BOTH direct and iterated state-only models.
            ref_cv_nmse = base_cv_nmse
            if base_cv_nmse > 0.08:
                for p_tmpl in probe_tmpls:
                    _, lA_it, _, _, _ = self._extract_krylov_in_fold(
                        ds_A, win_A, p_tmpl, p_probe, inner_seed=cfg.seed + 31,
                        allow_inner_split=False, force_1step=True,
                    )
                    _, lB_it, _, _, _ = self._extract_krylov_in_fold(
                        ds_B, win_B, p_tmpl, p_probe, inner_seed=cfg.seed + 47,
                        allow_inner_split=False, force_1step=True,
                    )
                    max_it_p = min(max(lA_it.keys()), max(lB_it.keys()))
                    for pc in (2, 4, max_it_p):
                        if pc in lA_it and pc in lB_it:
                            nm_it, _ = self._eval_fold_pair_cv(
                                win_A, win_B, lA_it[pc], lB_it[pc], mu_probe, iter_1step=True
                            )
                            if nm_it < ref_cv_nmse:
                                ref_cv_nmse = nm_it

            best_pen_score = ref_cv_nmse * 0.90
            best_choice: Optional[Tuple[str, int]] = None

            def _score_cand_channel(cand_A_fn, cand_B_fn) -> float:
                sc_base, _ = self._eval_fold_pair_cv(
                    win_A, win_B, lift_A, lift_B, mu_probe, bil_A=cand_A_fn, bil_B=cand_B_fn
                )
                best_c = sc_base
                for p_tmpl in probe_tmpls:
                    _, lA_map, _, _, _ = self._extract_krylov_in_fold(
                        ds_A, win_A, p_tmpl, p_probe,
                        bil_fn_fold=cand_A_fn, inner_seed=cfg.seed + 31, allow_inner_split=False,
                    )
                    _, lB_map, _, _, _ = self._extract_krylov_in_fold(
                        ds_B, win_B, p_tmpl, p_probe,
                        bil_fn_fold=cand_B_fn, inner_seed=cfg.seed + 47, allow_inner_split=False,
                    )
                    max_cp = min(max(lA_map.keys()), max(lB_map.keys()))
                    probe_ps = sorted(set([1, 2, 3, max_cp]))
                    for pc in probe_ps:
                        if pc <= max_cp:
                            nm_c, _ = self._eval_fold_pair_cv(
                                win_A, win_B, lA_map[pc], lB_map[pc], mu_probe, bil_A=cand_A_fn, bil_B=cand_B_fn
                            )
                            if nm_c < best_c:
                                best_c = nm_c
                return best_c

            m_in = win_all.m
            common_pb = sorted(set(diag_A["cand_kronecker"].keys()) & set(diag_B["cand_kronecker"].keys()))
            for pb in common_pb:
                cand_nmse = _score_cand_channel(diag_A["cand_kronecker"][pb], diag_B["cand_kronecker"][pb])
                pv_eff = pb * m_in
                pen = cand_nmse * (1.0 + 0.025 * pv_eff)
                if pen < best_pen_score:
                    best_pen_score = pen
                    best_choice = ("kronecker", pb)
                    p_bil_sel = pb
                    p_v_sel = pv_eff
                    ch_kind_sel = "kronecker"

            common_pv = sorted(set(diag_A["cand_zoh"].keys()) & set(diag_B["cand_zoh"].keys()))
            for pv in common_pv:
                cand_nmse_z = _score_cand_channel(diag_A["cand_zoh"][pv], diag_B["cand_zoh"][pv])
                pen_z = cand_nmse_z * (1.0 + 0.025 * pv)
                if pen_z < best_pen_score:
                    best_pen_score = pen_z
                    best_choice = ("zoh", pv)
                    p_bil_sel = pv
                    p_v_sel = pv
                    ch_kind_sel = "zoh"

            if best_choice is not None:
                kind, ord_sel = best_choice
                key_map = "cand_kronecker" if kind == "kronecker" else "cand_zoh"
                bil_A_sel = diag_A[key_map][ord_sel]
                bil_B_sel = diag_B[key_map][ord_sel]
                diag_all = self._fit_diagnostic_in_fold(
                    dataset_all, win_all, lift_all, mu_lin, mu_lifted, inner_seed=cfg.seed + 17
                )
                bil_all_sel = diag_all[key_map][ord_sel]
            else:
                recommend_bil = False

        cert = NonlinearityCertificate(
            linear_1step_nmse=lin_nmse,
            lifted_1step_nmse=lift_nmse,
            state_captured_fraction=rho_captured,
            state_remaining_fraction=rho_state_rem,
            input_nonlin_fraction=rho_input,
            bilinear_fraction=rho_bil,
            noise_lag_floor_fraction=rho_floor,
            recommend_bilinear=recommend_bil,
            selected_kernel_family=selected_family,
            p_bil_selected=p_bil_sel,
            p_v_selected=p_v_sel,
            channel_kind_selected=ch_kind_sel,
            post_lift_aux_fraction=rho_aux_post,
        )
        return cert, bil_A_sel, bil_B_sel, bil_all_sel

    def _fit_stage3_on_dataset(
        self,
        ds_parent: TrajectoryDataset,
        win_parent: BehavioralWindows,
        amb_tmpl: AmbientRKHS,
        p_star: int,
        mu_init: float,
        bil_fn: Optional[Callable[..., np.ndarray]],
        split_seed: int,
        force_1step: bool = False,
    ) -> Optional[Tuple[AmbientRKHS, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, Callable[[np.ndarray], np.ndarray]]]:
        """Fit Stage 3 subspace/bandwidth parameters strictly inside ds_parent using its internal split."""
        cfg = self.config
        T_ini, T_f, tau_d = win_parent.T_ini, win_parent.T_f, win_parent.tau_d
        n_y = win_parent.n_y
        try:
            ds_1, ds_2 = split_dataset_trajectories(ds_parent, val_fraction=0.5, seed=split_seed, stratify=True)
            win_1 = extract_behavioral_windows(ds_1, T_ini, T_f, tau_d)
            win_2 = extract_behavioral_windows(ds_2, T_ini, T_f, tau_d)
        except ValueError:
            return None
        if win_1.N < 10 or win_2.N < 8:
            return None

        K_target = min(cfg.p_max, p_star + 4)
        amb_p, lift_map_p, W_map_p, _, _ = self._extract_krylov_in_fold(
            ds_parent, win_parent, amb_tmpl, K_target,
            bil_fn_fold=bil_fn, inner_seed=split_seed + 5, force_1step=force_1step,
        )
        if p_star not in W_map_p:
            return None
        K_avail = max(W_map_p.keys())
        W_cone = W_map_p[K_avail].copy()
        W_s2 = W_map_p[p_star]
        W_cone[:p_star] = W_s2
        K = W_cone.shape[0]

        D_poly = amb_p.D_poly
        d_s = amb_p.d_s
        poly_deg = amb_p.poly_max_deg
        assert amb_p.mean_ is not None and amb_p.std_ is not None

        if amb_p.D_rff > 0:
            Om_base = amb_p.Omega.copy()
            b_base = amb_p.b.copy()
            WK_spec = W_cone[:, D_poly:] * amb_p.rff_weights[None, :]
        else:
            Om_base = np.zeros((0, d_s), dtype=np.float64)
            b_base = np.zeros((0,), dtype=np.float64)
            WK_spec = np.zeros((K, 0), dtype=np.float64)

        WK_poly = (
            W_cone[:, :D_poly] / amb_p.poly_scale_[None, :]
            if D_poly > 0
            else np.zeros((K, 0), dtype=np.float64)
        )

        use_1step_s3 = (bil_fn is not None or force_1step)
        if bil_fn is not None:
            Vp_1, Vf_1 = build_bilinear_inputs(win_1, bil_fn)
            Vp_2, Vf_2 = build_bilinear_inputs(win_2, bil_fn)
            Vp_2_ev, Vf_2_ev = build_bilinear_inputs(win_2, bil_fn)
            Vp_1_ev, Vf_1_ev = build_bilinear_inputs(win_1, bil_fn)
        else:
            Vp_1 = Vf_1 = Vp_2 = Vf_2 = Vp_2_ev = Vf_2_ev = Vp_1_ev = Vf_1_ev = None

        fold1 = self._build_fold_cache(win_1, win_2, amb_p.mean_, amb_p.std_, poly_deg, Vp_1, Vf_1, Vp_2_ev, Vf_2_ev, std_fn=amb_p.standardize)
        fold2 = self._build_fold_cache(win_2, win_1, amb_p.mean_, amb_p.std_, poly_deg, Vp_2, Vf_2, Vp_1_ev, Vf_1_ev, std_fn=amb_p.standardize)
        fold1["y_val_var_1step"] = float(np.sum((win_2.Y_f[:n_y] - np.mean(win_2.Y_f[:n_y], axis=1, keepdims=True)) ** 2))
        fold2["y_val_var_1step"] = float(np.sum((win_1.Y_f[:n_y] - np.mean(win_1.Y_f[:n_y], axis=1, keepdims=True)) ** 2))
        s3_h_override = 1 if use_1step_s3 else None

        V0 = np.zeros((p_star, K), dtype=np.float64)
        V0[:, :p_star] = np.eye(p_star, dtype=np.float64)
        gamma0 = np.zeros(d_s, dtype=np.float64)
        log_mu0 = float(np.log(max(1e-8, min(1e3, mu_init))))

        def pack(V, gam, lm):
            return np.concatenate([V.ravel(), gam.ravel(), np.array([lm])])

        def unpack(th):
            V = th[: p_star * K].reshape(p_star, K)
            gam = th[p_star * K : p_star * K + d_s]
            lm = float(th[-1])
            return V, gam, lm

        theta0 = pack(V0, gamma0, log_mu0)
        bounds = [(None, None)] * (p_star * K) + [(-1.0, 1.0)] * d_s + [(-18.0, 7.0)]
        reg_v = max(1e-3, cfg.stage3_reg)
        reg_g = 2e-2

        def obj_and_grad(th: np.ndarray):
            V, gam, lm = unpack(th)
            Om = Om_base * np.exp(gam)[None, :] if amb_p.D_rff > 0 else Om_base
            Ws = V @ WK_spec
            Wp = V @ WK_poly
            try:
                l1, gOm1, _, gWs1, gWp1, glm1 = _stage3_fold_loss_and_grad(
                    Om, b_base, Ws, Wp, lm, fold1, cfg.stage3_lambda_inv, cfg.eps_white, horizon_override=s3_h_override
                )
                l2, gOm2, _, gWs2, gWp2, glm2 = _stage3_fold_loss_and_grad(
                    Om, b_base, Ws, Wp, lm, fold2, cfg.stage3_lambda_inv, cfg.eps_white, horizon_override=s3_h_override
                )
            except np.linalg.LinAlgError:
                return 1e6, np.zeros_like(th)

            loss = 0.5 * (l1 + l2)
            gOm = 0.5 * (gOm1 + gOm2)
            gWs = 0.5 * (gWs1 + gWs2)
            gWp = 0.5 * (gWp1 + gWp2)
            glm = 0.5 * (glm1 + glm2)

            gV = gWs @ WK_spec.T + gWp @ WK_poly.T
            gGam = np.sum(gOm * Om, axis=0) if amb_p.D_rff > 0 else np.zeros(d_s, dtype=np.float64)

            dV = V - V0
            loss += reg_v * float(np.sum(dV ** 2)) + reg_g * float(np.sum(gam ** 2))
            gV += 2.0 * reg_v * dV
            gGam += 2.0 * reg_g * gam
            return loss, pack(gV, gGam, glm)

        res = minimize(
            obj_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": cfg.stage3_max_iter, "ftol": 1e-11},
        )
        V_f, gam_f, lm_f = unpack(res.x)
        Om_f = Om_base * np.exp(gam_f)[None, :] if amb_p.D_rff > 0 else Om_base
        Ws_f = V_f @ WK_spec
        Wp_f = V_f @ WK_poly
        mu_f = float(np.exp(lm_f))

        S_p_std = amb_p.standardize(win_parent.S_anchor.T)
        F_p = (np.cos(S_p_std @ Om_f.T + b_base[None, :]) @ Ws_f.T) if amb_p.D_rff > 0 else np.zeros((win_parent.N, p_star))
        if D_poly > 0:
            F_p = F_p + _poly_basis(S_p_std, max_deg=poly_deg) @ Wp_f.T
        Ao_p, Lo_p, _ = _schur_whiten_fit(F_p, win_parent.Y_anchor.T, eps_w=cfg.eps_white)

        def _s3_lift(S: np.ndarray, amb_loc=amb_p, Om_e=Om_f.copy(), b_e=b_base.copy(), Ws_e=Ws_f.copy(), Wp_e=Wp_f.copy(), Ao_e=Ao_p.copy(), Lo_e=Lo_p.copy()):
            Ss = amb_loc.standardize(S)
            F = (np.cos(Ss @ Om_e.T + b_e[None, :]) @ Ws_e.T) if amb_loc.D_rff > 0 else np.zeros((S.shape[0], p_star))
            if D_poly > 0:
                F = F + _poly_basis(Ss, max_deg=poly_deg) @ Wp_e.T
            return _schur_whiten_apply(F, S[:, -n_y:], Ao_e, Lo_e)

        return amb_p, Om_f, b_base.copy(), Ws_f, Wp_f, Ao_p, Lo_p, mu_f, _s3_lift

    def fit(
        self,
        dataset: TrajectoryDataset,
        T_ini: int,
        T_f: int,
        tau_d: int = 1,
    ) -> "WKSLLifter":
        """Discover compact observable dictionary, order p*, auxiliary channels, and mu*."""
        cfg = self.config
        self.n_y_ = dataset.ys[0].shape[1]

        ds_A, ds_B = split_dataset_trajectories(dataset, val_fraction=0.5, seed=cfg.seed + cfg.outer_split_seed, stratify=True)
        win_A = extract_behavioral_windows(ds_A, T_ini, T_f, tau_d)
        win_B = extract_behavioral_windows(ds_B, T_ini, T_f, tau_d)
        win_all = extract_behavioral_windows(dataset, T_ini, T_f, tau_d)

        (
            amb_tmpl_w,
            amb_w,
            p_star,
            mu_star,
            s2_nmse,
            W_rkhs_s2,
            s2_lift_all,
            s2_lift_A,
            s2_lift_B,
            val_curve,
            fam_scores,
            _,
        ) = self._run_stage12_multikernel(ds_A, ds_B, dataset, win_A, win_B, win_all)

        self.ambient_ = amb_w
        self.val_curve_ = val_curve
        self.family_scores_ = fam_scores
        self.selected_family_ = amb_w.family

        cert, bil_A, bil_B, bil_all = self._compute_certificate_and_bilinear(
            ds_A, ds_B, dataset, win_A, win_B, win_all,
            s2_lift_A, s2_lift_B, s2_lift_all,
            mu_lin=val_curve[0][1],
            mu_lifted=mu_star,
            selected_family=amb_w.family,
            amb_tmpl_ref=amb_tmpl_w,
            p_state_ref=p_star,
        )
        self.certificate_ = cert
        self.bil_fn = bil_all
        self.iterated_rollout_ = False

        if bil_all is not None and bil_A is not None and bil_B is not None:
            (
                amb_tmpl_b,
                amb_b,
                p_b,
                mu_b,
                s2_nmse_b,
                W_rkhs_b,
                s2_lift_all_b,
                s2_lift_A_b,
                s2_lift_B_b,
                val_curve_b,
                fam_scores_b,
                _,
            ) = self._run_stage12_multikernel(
                ds_A, ds_B, dataset, win_A, win_B, win_all,
                bil_A=bil_A, bil_B=bil_B, bil_all=bil_all,
            )
            cert.bilinear_lifted_val_nmse = s2_nmse_b
            if s2_nmse_b < s2_nmse:
                amb_tmpl_w, amb_w, p_star, mu_star, s2_nmse, W_rkhs_s2 = (
                    amb_tmpl_b, amb_b, p_b, mu_b, s2_nmse_b, W_rkhs_b
                )
                s2_lift_all, s2_lift_A, s2_lift_B = s2_lift_all_b, s2_lift_A_b, s2_lift_B_b
                val_curve = val_curve_b
                self.ambient_ = amb_w
                self.val_curve_ = val_curve
                self.family_scores_ = fam_scores_b
                self.selected_family_ = amb_w.family
                cert.selected_kernel_family = amb_w.family
        elif s2_nmse > 0.08:
            # CV-gated iterated 1-step state rollout for strongly non-invariant / chaotic drift:
            # activates iterated P_1 rollout ONLY when out-of-fold recursive CV drops by >50%.
            (
                amb_tmpl_it,
                amb_it,
                p_it,
                mu_it,
                s2_nmse_it,
                W_rkhs_it,
                s2_lift_all_it,
                s2_lift_A_it,
                s2_lift_B_it,
                val_curve_it,
                fam_scores_it,
                _,
            ) = self._run_stage12_multikernel(
                ds_A, ds_B, dataset, win_A, win_B, win_all, iter_1step=True
            )
            if s2_nmse_it < 0.50 * s2_nmse:
                self.iterated_rollout_ = True
                amb_tmpl_w, amb_w, p_star, mu_star, s2_nmse, W_rkhs_s2 = (
                    amb_tmpl_it, amb_it, p_it, mu_it, s2_nmse_it, W_rkhs_it
                )
                s2_lift_all, s2_lift_A, s2_lift_B = s2_lift_all_it, s2_lift_A_it, s2_lift_B_it
                val_curve = val_curve_it
                self.ambient_ = amb_w
                self.val_curve_ = val_curve
                self.family_scores_ = fam_scores_it
                self.selected_family_ = amb_w.family
                cert.selected_kernel_family = amb_w.family

        if p_star > 0 and W_rkhs_s2.shape[0] > 0:
            F_all_s2 = amb_w.transform(win_all.S_anchor.T) @ W_rkhs_s2.T
            Ao_s2, Lo_s2, _ = _schur_whiten_fit(F_all_s2, win_all.Y_anchor.T, eps_w=cfg.eps_white)
        else:
            Ao_s2 = np.zeros((1 + self.n_y_, 0))
            Lo_s2 = np.zeros((0, 0))

        self.p = p_star
        self.mu_ = mu_star
        self.stage2_val_nmse_ = s2_nmse
        self.stage3_val_nmse_ = s2_nmse
        self._mode = "stage2"
        self._W_rkhs = W_rkhs_s2
        self._A_orth = Ao_s2
        self._L = Lo_s2
        self._poly_deg_s3 = amb_w.poly_max_deg

        # Stage 3: strictly fold-independent outer CV gate, followed by full refit if accepted
        if cfg.enable_stage3 and p_star > 0 and s2_nmse > 1e-8:
            s3_A = self._fit_stage3_on_dataset(
                ds_A, win_A, amb_tmpl_w, p_star, mu_star, bil_A, cfg.seed + 91, force_1step=self.iterated_rollout_
            )
            s3_B = self._fit_stage3_on_dataset(
                ds_B, win_B, amb_tmpl_w, p_star, mu_star, bil_B, cfg.seed + 107, force_1step=self.iterated_rollout_
            )
            if s3_A is not None and s3_B is not None:
                mu_floor = max(1e-5, 0.25 * mu_star)
                mu_fine = np.unique(
                    np.concatenate([
                        np.geomspace(mu_floor, max(1e3, 2.0 * mu_star), 17),
                        [mu_star, max(mu_floor, s3_A[7]), max(mu_floor, s3_B[7])],
                    ])
                )
                s2_cv, _ = self._eval_fold_pair_cv(
                    win_A, win_B, s2_lift_A, s2_lift_B, mu_fine,
                    bil_A=bil_A, bil_B=bil_B, iter_1step=self.iterated_rollout_,
                )
                s3_cv, mu_s3_best = self._eval_fold_pair_cv(
                    win_A, win_B, s3_A[8], s3_B[8], mu_fine,
                    bil_A=bil_A, bil_B=bil_B, iter_1step=self.iterated_rollout_,
                )
                self.stage3_val_nmse_ = s3_cv
                if s3_cv < s2_cv * 0.98:
                    s3_full = self._fit_stage3_on_dataset(
                        dataset, win_all, amb_tmpl_w, p_star, mu_star,
                        self.bil_fn, cfg.seed + 17, force_1step=self.iterated_rollout_,
                    )
                    if s3_full is not None:
                        amb_f, Om_f, b_f, Ws_f, Wp_f, Ao_f, Lo_f, _, _ = s3_full
                        self._mode = "stage3"
                        self.ambient_ = amb_f
                        self._Om_s3 = Om_f
                        self._b_s3 = b_f
                        self._Ws_s3 = Ws_f
                        self._Wp_s3 = Wp_f
                        self._A_orth = Ao_f
                        self._L = Lo_f
                        self.mu_ = mu_s3_best

        self._compile_fused_readout()
        st_raw = (self.ambient_.D_poly + self.ambient_.D_rff) if self.p > 0 else 0
        bil_raw = int(getattr(self.bil_fn, "raw_dim", 0)) if self.bil_fn is not None else 0
        self._bil_raw_evals = bil_raw
        self.n_raw_evals_ = st_raw + bil_raw
        return self

    def _compile_fused_readout(self) -> None:
        """Fuse whitening Cholesky inverse, orthogonalization, and feature weights for O(p*D) online eval."""
        if self.p == 0 or self._L.shape[0] == 0:
            self._Phi_Om = np.zeros((0, 0), dtype=np.float64)
            self._Phi_b = np.zeros((0,), dtype=np.float64)
            self._Phi_W_cos = np.zeros((0, 0), dtype=np.float64)
            self._Phi_W_poly = np.zeros((0, 0), dtype=np.float64)
            self._Phi_A_y = np.zeros((0, self.n_y_), dtype=np.float64)
            self._Phi_bias = np.zeros((0,), dtype=np.float64)
            return

        amb = self.ambient_
        G = solve_triangular(self._L, np.eye(self.p, dtype=np.float64), lower=True)  # L^{-1}

        if self._mode == "stage3":
            self._Phi_Om = self._Om_s3.copy()
            self._Phi_b = self._b_s3.copy()
            W_cos_raw = self._Ws_s3 if amb.D_rff > 0 else np.zeros((self.p, 0), dtype=np.float64)
            W_poly_raw = self._Wp_s3 if amb.D_poly > 0 else np.zeros((self.p, 0), dtype=np.float64)
            c_F = np.zeros(self.p, dtype=np.float64)
        else:
            D_poly = amb.D_poly
            self._Phi_Om = amb.Omega.copy()
            self._Phi_b = amb.b.copy()
            if D_poly > 0:
                assert amb.poly_scale_ is not None and amb.poly_mean_ is not None
                W_poly_raw = self._W_rkhs[:, :D_poly] / amb.poly_scale_[None, :]
                c_poly = -(W_poly_raw @ amb.poly_mean_)
            else:
                W_poly_raw = np.zeros((self.p, 0), dtype=np.float64)
                c_poly = np.zeros(self.p, dtype=np.float64)

            if amb.D_rff > 0:
                assert amb.rff_mean_ is not None
                W_rff_sub = self._W_rkhs[:, D_poly:]
                W_cos_raw = W_rff_sub * amb.rff_weights[None, :]
                c_rff = -(W_rff_sub @ amb.rff_mean_)
            else:
                W_cos_raw = np.zeros((self.p, 0), dtype=np.float64)
                c_rff = np.zeros(self.p, dtype=np.float64)
            c_F = c_poly + c_rff

        self._Phi_W_cos = G @ W_cos_raw
        self._Phi_W_poly = G @ W_poly_raw
        self._Phi_A_y = G @ self._A_orth[1:, :].T
        self._Phi_bias = G @ (c_F - self._A_orth[0, :])
        assert amb.mean_ is not None and amb.M_std_ is not None
        self._std_mean = amb.mean_.copy()
        self._std_M = amb.M_std_.copy()
        self._std_MT = amb.M_std_.T.copy()
        self._soft_B = float(amb.soft_bound)

    def transform(self, S: np.ndarray) -> np.ndarray:
        """Map anchor matrix S of shape (K, d_s) -> Schur-whitened observables (K, p*)."""
        K = S.shape[0]
        if self.p == 0:
            return np.zeros((K, 0), dtype=np.float64)
        Ss = (S - self._std_mean) @ self._std_M
        if self._soft_B > 0.0:
            B = self._soft_B
            az = np.abs(Ss)
            if np.any(az > B):
                Ss = np.where(az <= B, Ss, np.sign(Ss) * (B + np.tanh(np.maximum(0.0, az - B))))
        Phi = self._Phi_bias[None, :] - S[:, -self.n_y_ :] @ self._Phi_A_y.T
        if self._Phi_W_cos.shape[1] > 0:
            Phi = Phi + np.cos(Ss @ self._Phi_Om.T + self._Phi_b[None, :]) @ self._Phi_W_cos.T
        if self._Phi_W_poly.shape[1] > 0:
            Phi = Phi + _poly_basis(Ss, max_deg=self._poly_deg_s3) @ self._Phi_W_poly.T
        return Phi

    def value_and_jac(self, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (Phi, dPhi_dS) of shapes (K, p*) and (K, p*, d_s)."""
        K, d_s = S.shape
        if self.p == 0:
            return np.zeros((K, 0), dtype=np.float64), np.zeros((K, 0, d_s), dtype=np.float64)
        if K == 1:
            s0 = S[0]
            z0 = (s0 - self._std_mean) @ self._std_M
            if self._soft_B > 0.0:
                B = self._soft_B
                az = np.abs(z0)
                if np.any(az > B):
                    th = np.tanh(np.maximum(0.0, az - B))
                    ss0 = np.where(az <= B, z0, np.sign(z0) * (B + th))
                    J_std0 = (1.0 - np.where(az <= B, 0.0, th * th))[:, None] * self._std_MT
                else:
                    ss0 = z0
                    J_std0 = self._std_MT
            else:
                ss0 = z0
                J_std0 = self._std_MT

            phi0 = self._Phi_bias - self._Phi_A_y @ s0[-self.n_y_ :]
            J_Ss0 = np.zeros((self.p, d_s), dtype=np.float64)
            if self._Phi_W_cos.shape[1] > 0:
                zr = self._Phi_Om @ ss0 + self._Phi_b
                phi0 = phi0 + self._Phi_W_cos @ np.cos(zr)
                J_Ss0 -= (self._Phi_W_cos * np.sin(zr)[None, :]) @ self._Phi_Om
            if self._Phi_W_poly.shape[1] > 0:
                spec_p = _get_poly_spec(d_s, self._poly_deg_s3)
                n2_p, n3_p = spec_p["n2"], spec_p["n3"]
                P0 = np.empty(spec_p["D_poly"], dtype=np.float64)
                P0[:n2_p] = ss0[spec_p["ia2"]] * ss0[spec_p["ib2"]]
                if n3_p > 0:
                    P0[n2_p:] = ss0[spec_p["ia3"]] * ss0[spec_p["ib3"]] * ss0[spec_p["ic3"]]
                phi0 = phi0 + self._Phi_W_poly @ P0
                J_P0 = np.zeros((spec_p["D_poly"], d_s), dtype=np.float64)
                for v_i in range(d_s):
                    c2_v, m2_v, o2_v = spec_p["jac2"][v_i]
                    if c2_v.size > 0:
                        J_P0[c2_v, v_i] = ss0[o2_v] * m2_v[0]
                    if n3_p > 0:
                        c3_v, m3_v, oa3_v, ob3_v = spec_p["jac3"][v_i]
                        if c3_v.size > 0:
                            J_P0[c3_v, v_i] = (ss0[oa3_v] * ss0[ob3_v]) * m3_v[0]
                J_Ss0 += self._Phi_W_poly @ J_P0
            J_Phi0 = J_Ss0 @ J_std0
            J_Phi0[:, -self.n_y_ :] -= self._Phi_A_y
            return phi0[None, :], J_Phi0[None, :, :]

        Ss, J_std = self.ambient_.standardize_with_jac(S)
        Phi = self._Phi_bias[None, :] - S[:, -self.n_y_ :] @ self._Phi_A_y.T

        J_Ss = np.zeros((K, self.p, d_s), dtype=np.float64)
        if self._Phi_W_cos.shape[1] > 0:
            Z = Ss @ self._Phi_Om.T + self._Phi_b[None, :]
            Phi = Phi + np.cos(Z) @ self._Phi_W_cos.T
            J_Ss -= np.einsum("ph,kh,hd->kpd", self._Phi_W_cos, np.sin(Z), self._Phi_Om)

        if self._Phi_W_poly.shape[1] > 0:
            P, J_P = _poly_basis_and_jac(Ss, max_deg=self._poly_deg_s3)
            Phi = Phi + P @ self._Phi_W_poly.T
            J_Ss += np.einsum("pm,kmd->kpd", self._Phi_W_poly, J_P)

        J_Phi = np.einsum("kpm,kmd->kpd", J_Ss, J_std)
        J_Phi[:, :, -self.n_y_ :] -= self._Phi_A_y[None, :, :]
        return Phi, J_Phi

    def __call__(self, S: np.ndarray) -> np.ndarray:
        return self.transform(S)
