"""Strictly-Causal Regularized Behavioral DeePC & Auto-Bilinear Convex-QP DeePC.

Implements the exact closed-form strictly-causal regularized behavioral predictor
(exact limit of Dörfler-Coulson-Markovsky Projection-Regularized DeePC with
ridge parameter mu* and strict block-lower-triangular causality):

    y_f = c + P_ini @ [v_ini; z_ini] + T_causal @ v_f,

where for each future step k = 1..T_f:
    P_k = Y_{f,k} W_k^T (W_k W_k^T + mu * I)^{-1},   W_k = [1^T; V_p; Z_p; V_{f, 1:k}].

Advantages over naive raw-L2-on-g DeePC:
  1. Zero artificial shrinkage bias on control effort u_f when mu is moderate.
  2. Strict block-lower-triangular causality online (future u_{t+k} cannot leak into y_{t+1}).
  3. Exact alignment with WKSL's learned regularization mu*.
  4. Compact (T_f * m)-variable strictly convex QP solved in < 0.1 ms by OSQP.
  5. Seamless Sequential-Convex / RTI Auto-Bilinear extension v_f = Gamma(y_nom) u_f,
     preserving a single convex QP per RTI pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Optional, Tuple
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
import osqp

from .hankel import (
    BehavioralWindows,
    build_delay_anchors,
    build_lifted_blocks,
    build_offline_bilinear_inputs,
    build_past_lifted_block,
    eval_bilinear_v_step,
    eval_bilinear_v_step_and_jac,
)
from .systems import NonlinearSystem


@dataclass
class DeePCConfig:
    Q_diag: np.ndarray                      # (n_y,) output tracking weights
    R_diag: np.ndarray                      # (m,) control effort weights
    R_du_diag: Optional[np.ndarray] = None  # (m,) control rate weights
    lambda_sigma: float = 1e4               # kept for API compatibility
    mu: float = 1e-3                        # causal behavioral ridge parameter
    lambda_eq: float = 1e5                  # kept for API compatibility
    bil_rti_iters: int = 2                  # two-pass SQP for active auxiliary channels
    use_centered_cost: bool = True          # center ||u_f - u_ref||_R^2 via learned equilibrium target


def build_bilinear_inputs(
    windows: BehavioralWindows,
    bil_fn: Callable[..., np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct offline training past & future lifted input blocks (V_p, V_f)."""
    return build_offline_bilinear_inputs(windows, bil_fn)


class LiftedDeePCController:
    """Strictly-Causal Regularized Lifted Convex-QP DeePC (and Analytical-SQP DeePC)."""

    def __init__(
        self,
        windows: BehavioralWindows,
        lift_fn: Optional[Callable[[np.ndarray], np.ndarray]],
        u_min: np.ndarray,
        u_max: np.ndarray,
        config: DeePCConfig,
        bil_fn: Optional[Callable[..., np.ndarray]] = None,
        iterated_rollout: bool = False,
    ):
        self.T_ini = windows.T_ini
        self.T_f = windows.T_f
        self.tau_d = windows.tau_d
        self.m = windows.m
        self.n_y = windows.n_y
        self.lift_fn = lift_fn
        self.bil_fn = bil_fn
        self.iterated_rollout = bool(iterated_rollout)
        self._use_iterated_sqp = (self.bil_fn is not None) or self.iterated_rollout
        self.config = config
        self.u_min = np.asarray(u_min, dtype=np.float64).reshape(-1)
        self.u_max = np.asarray(u_max, dtype=np.float64).reshape(-1)

        # Resolve analytical value_and_jac callable for lift_fn if available
        self._lift_vj_fn: Optional[Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None
        if lift_fn is not None:
            vj_direct = getattr(lift_fn, "value_and_jac", None)
            if callable(vj_direct):
                self._lift_vj_fn = vj_direct
            else:
                owner = getattr(lift_fn, "__self__", None)
                vj_owner = getattr(owner, "value_and_jac", None) if owner is not None else None
                if callable(vj_owner):
                    self._lift_vj_fn = vj_owner

        Z_p = build_past_lifted_block(windows, lift_fn)
        self.n_z = Z_p.shape[0] // self.T_ini
        self.p = self.n_z - self.n_y

        self._is_zoh_ulift = bool(getattr(bil_fn, "is_zoh_ulift", False)) if bil_fn is not None else False
        if bil_fn is not None:
            V_p, V_f = build_bilinear_inputs(windows, bil_fn)
            self.m_eff = V_f.shape[0] // self.T_f
            self.p_v_extra = self.m_eff - self.m
            self.p_bil = self.p_v_extra if self._is_zoh_ulift else (self.m_eff // self.m) - 1
        else:
            V_p, V_f = windows.U_p, windows.U_f
            self.m_eff = self.m
            self.p_v_extra = 0
            self.p_bil = 0

        # Precompute strictly-causal behavioral predictor matrices (c, P_ini, T_causal)
        N = windows.N
        ones = np.ones((1, N), dtype=np.float64)
        base = np.vstack([ones, V_p, Z_p])
        n_ini = V_p.shape[0] + Z_p.shape[0]

        self.c_vec = np.zeros(self.T_f * self.n_y, dtype=np.float64)
        self.P_ini = np.zeros((self.T_f * self.n_y, n_ini), dtype=np.float64)
        self.T_causal = np.zeros((self.T_f * self.n_y, self.T_f * self.m_eff), dtype=np.float64)

        mu = max(1e-9, float(config.mu))
        k_build_max = 1 if self._use_iterated_sqp else self.T_f
        for k in range(1, k_build_max + 1):
            Wk = np.vstack([base, V_f[: k * self.m_eff]])
            Mk = Wk @ Wk.T + mu * np.eye(Wk.shape[0], dtype=np.float64)
            Yk = windows.Y_f[(k - 1) * self.n_y : k * self.n_y]
            # P_k = Yk @ Wk^T @ Mk^{-1}
            Pk = np.linalg.solve(Mk, Wk @ Yk.T).T  # (n_y, 1 + n_ini + k * m_eff)

            r0 = (k - 1) * self.n_y
            r1 = k * self.n_y
            self.c_vec[r0:r1] = Pk[:, 0]
            self.P_ini[r0:r1, :] = Pk[:, 1 : 1 + n_ini]
            self.T_causal[r0:r1, : k * self.m_eff] = Pk[:, 1 + n_ini :]

        # Cost weights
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
        self._u_min_tile = np.tile(self.u_min, self.T_f)
        self._u_max_tile = np.tile(self.u_max, self.T_f)
        self._I_box = sp.eye(self.n_uf, format="csc")

        # Static base input penalty Hessian
        self._P_u_reg = np.diag(self.R_mat)
        if np.any(self.R_du_diag > 0):
            self._P_u_reg = self._P_u_reg + (self.D_u.T * self.R_du_full[None, :]) @ self.D_u

        self._n_vp = (self.T_ini - 1) * self.m_eff
        self._P1_c = self.c_vec[: self.n_y].copy()
        self._P1_vp = self.P_ini[: self.n_y, : self._n_vp].copy()
        self._P1_zp = self.P_ini[: self.n_y, self._n_vp :].copy()
        self._P1_vk = self.T_causal[: self.n_y, : self.m_eff].copy()
        self._y_tr_min = np.min(windows.Y_anchor, axis=1)
        self._y_tr_max = np.max(windows.Y_anchor, axis=1)
        self._y_tr_mean = np.mean(windows.Y_anchor, axis=1)
        self._u_ss_cache: dict = {}
        self.last_sqp_passes: int = 0
        self.last_sqp_backtracks: int = 0

        # Setup persistent OSQP solver for standard linear-lifted mode (or full upper-triangle SQP mode)
        self._solver_linear: Optional[osqp.OSQP] = None
        self._solver_bil: Optional[osqp.OSQP] = None
        if not self._use_iterated_sqp:
            P = (self.T_causal.T * self.Q_mat[None, :]) @ self.T_causal + self._P_u_reg
            P_sym = 0.5 * (P + P.T) * 2.0 + 1e-9 * np.eye(self.n_uf)
            self._P_lin_dense = P_sym
            solver = osqp.OSQP()
            solver.setup(
                P=sp.csc_matrix(P_sym),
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
            self._solver_linear = solver
        else:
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
            self._bil_vj_fn = getattr(bil_fn, "value_and_jac", None) if bil_fn is not None else None
            self._I_m_dense = np.eye(self.m, dtype=np.float64)

            # Pre-equilibrate persistent OSQP solver at representative nominal sensitivity J_0
            s0_nom = np.mean(windows.S_anchor, axis=1, keepdims=True).T
            y0_nom = np.mean(windows.Y_anchor, axis=1)
            if self.lift_fn is not None and self.p > 0:
                phi0_nom = self.lift_fn(s0_nom)[0]
                z0_one = np.concatenate([y0_nom, phi0_nom])
            else:
                z0_one = y0_nom
            z0_ini = np.tile(z0_one, self.T_ini)
            v0_ini = np.zeros(self._n_vp, dtype=np.float64)
            u0_vec = np.zeros(self.n_uf, dtype=np.float64)
            _, J0_init = self._rollout_and_jac_1step(u0_vec, s0_nom, z0_ini, v0_ini)
            P0 = (J0_init.T * self.Q_mat[None, :]) @ J0_init + self._P_u_reg
            P0_sym = 0.5 * (P0 + P0.T) * 2.0 + 1e-9 * np.eye(self.n_uf)
            P0_csc = sp.csc_matrix(
                (P0_sym[self._triu_r, self._triu_c], self._csc_indices, self._csc_indptr),
                shape=(self.n_uf, self.n_uf),
            )
            solver_bil = osqp.OSQP()
            solver_bil.setup(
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
            self._solver_bil = solver_bil

    def _eval_lift_and_jac(self, S_batch: np.ndarray, eps_fd: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
        """Return (Phi, dPhi_dS) of shapes (K, p) and (K, p, d_s)."""
        K, d_s = S_batch.shape
        if self.lift_fn is None or self.p == 0:
            return np.zeros((K, 0), dtype=np.float64), np.zeros((K, 0, d_s), dtype=np.float64)
        if self._lift_vj_fn is not None:
            return self._lift_vj_fn(S_batch)
        Phi = self.lift_fn(S_batch)
        J_Phi = np.zeros((K, self.p, d_s), dtype=np.float64)
        for j in range(d_s):
            sp_j = S_batch.copy(); sp_j[:, j] += eps_fd
            sm_j = S_batch.copy(); sm_j[:, j] -= eps_fd
            J_Phi[:, :, j] = (self.lift_fn(sp_j) - self.lift_fn(sm_j)) / (2.0 * eps_fd)
        return Phi, J_Phi

    def _eval_z_ini(self, y_hist: np.ndarray) -> np.ndarray:
        S_all = build_delay_anchors(y_hist, self.tau_d)
        S_ini = S_all[-self.T_ini :]
        Y_ini = y_hist[-self.T_ini :]
        if self.lift_fn is None or self.p == 0:
            return Y_ini.reshape(-1)
        Phi_ini = self.lift_fn(S_ini)
        Z_ini = np.concatenate([Y_ini, Phi_ini], axis=1)
        return Z_ini.reshape(-1)

    def _eval_v_step(self, s_k: np.ndarray, u_k: np.ndarray) -> np.ndarray:
        """Evaluate lifted input channels for batch of K pairs: s_k (K, d_s), u_k (K, m) -> (K, m_eff)."""
        return eval_bilinear_v_step(s_k, u_k, self.bil_fn)

    def one_step_input_sensitivity(self, s_batch: np.ndarray, u_batch: Optional[np.ndarray] = None) -> np.ndarray:
        """Return learned 1-step Jacobian dy_hat_{t+1}/du_t of shape (K, n_y, m) at anchor states s_batch."""
        K = s_batch.shape[0]
        if u_batch is None:
            u_batch = np.zeros((K, self.m), dtype=np.float64)
        T11 = self.T_causal[: self.n_y, : self.m_eff]  # (n_y, m_eff)
        if self.bil_fn is None:
            return np.broadcast_to(T11[None, :, :], (K, self.n_y, self.m)).copy()
        _, _, dV_dU = eval_bilinear_v_step_and_jac(s_batch, u_batch, self.bil_fn)
        return np.einsum("nm,kmj->knj", T11, dV_dU)

    def _eval_v_ini(self, y_hist: np.ndarray, u_hist: np.ndarray) -> np.ndarray:
        if self.T_ini <= 1:
            return np.zeros((0,), dtype=np.float64)
        u_past = u_hist[-(self.T_ini - 1) :]
        if self.bil_fn is None:
            return u_past.reshape(-1)
        S_all = build_delay_anchors(y_hist, self.tau_d)
        S_past = S_all[-self.T_ini : -1]
        return self._eval_v_step(S_past, u_past).reshape(-1)

    def _rollout_only_1step(
        self,
        u_vec: np.ndarray,
        s_t: np.ndarray,
        z_ini: np.ndarray,
        v_ini: np.ndarray,
    ) -> np.ndarray:
        """Single-trajectory 1-step iterated rollout u_vec (T_f * m,) -> y_roll (T_f, n_y)."""
        u_seq = u_vec.reshape(self.T_f, self.m)
        S_cur = s_t.copy()
        Zp_cur = z_ini[:, None].copy()
        Vp_cur = v_ini[:, None].copy() if self._n_vp > 0 else np.zeros((0, 1), dtype=np.float64)
        y_roll = np.zeros((self.T_f, self.n_y), dtype=np.float64)
        for k in range(self.T_f):
            Vk = self._eval_v_step(S_cur, u_seq[k : k + 1, :]).T  # (m_eff, 1)
            Y_raw = self._P1_c[:, None] + self._P1_zp @ Zp_cur + self._P1_vk @ Vk
            if self._n_vp > 0:
                Y_raw = Y_raw + self._P1_vp @ Vp_cur
            if not np.all(np.isfinite(Y_raw)):
                Y_raw = np.nan_to_num(Y_raw, nan=1e4, posinf=1e4, neginf=-1e4)
            Y_next = np.clip(Y_raw, -1e4, 1e4)
            y_roll[k, :] = Y_next[:, 0]
            if k < self.T_f - 1:
                S_cur = Y_next.T if self.tau_d == 1 else np.hstack([S_cur[:, self.n_y :], Y_next.T])
                if self.lift_fn is not None and self.p > 0:
                    Phi_n = self.lift_fn(S_cur)
                    Z_n = np.empty((self.n_z, 1), dtype=np.float64)
                    Z_n[: self.n_y, 0] = Y_next[:, 0]
                    Z_n[self.n_y :, 0] = Phi_n[0]
                else:
                    Z_n = Y_next
                Zp_cur = Z_n if self.T_ini == 1 else np.vstack([Zp_cur[self.n_z :], Z_n])
                if self.T_ini > 1:
                    Vp_cur = Vk if self.T_ini == 2 else np.vstack([Vp_cur[self.m_eff :], Vk])
        return y_roll

    def _rollout_and_jac_1step(
        self,
        u_vec: np.ndarray,
        s_t: np.ndarray,
        z_ini: np.ndarray,
        v_ini: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact block-lower-triangular sensitivity recursion for J_SQP:
            J_SQP = (I - P_diag Gamma_y)^{-1} P_diag Gamma_u
        computed in a single forward pass alongside y_roll.
        """
        u_seq = u_vec.reshape(self.T_f, self.m)
        d_s = s_t.shape[1]
        S_cur = s_t.copy()
        Zp_cur = z_ini[:, None].copy()
        Vp_cur = v_ini[:, None].copy() if self._n_vp > 0 else np.zeros((0, 1), dtype=np.float64)

        D_S = np.zeros((d_s, self.n_uf), dtype=np.float64)
        D_Zp = np.zeros((self.T_ini * self.n_z, self.n_uf), dtype=np.float64)
        D_Vp = np.zeros((self._n_vp, self.n_uf), dtype=np.float64)

        y_roll = np.zeros((self.T_f, self.n_y), dtype=np.float64)
        J_sqp = np.zeros((self.T_f * self.n_y, self.n_uf), dtype=np.float64)

        for k in range(self.T_f):
            uk_row = u_seq[k : k + 1, :]
            if self.bil_fn is None:
                Vk = uk_row.T
                D_Vk = np.zeros((self.m, self.n_uf), dtype=np.float64)
                D_Vk[:, k * self.m : (k + 1) * self.m] = self._I_m_dense
            elif self._bil_vj_fn is not None:
                if self._is_zoh_ulift:
                    ve, dve_dS, dve_dU = self._bil_vj_fn(S_cur, uk_row)
                    Vk = np.empty((self.m_eff, 1), dtype=np.float64)
                    Vk[: self.m, 0] = uk_row[0]
                    Vk[self.m :, 0] = ve[0]
                    D_Vk = np.zeros((self.m_eff, self.n_uf), dtype=np.float64)
                    D_Vk[self.m :, :] = dve_dS[0] @ D_S
                    D_Vk[: self.m, k * self.m : (k + 1) * self.m] = self._I_m_dense
                    D_Vk[self.m :, k * self.m : (k + 1) * self.m] += dve_dU[0]
                else:
                    B, dB_dS = self._bil_vj_fn(S_cur)
                    Vk = np.empty((self.m_eff, 1), dtype=np.float64)
                    Vk[: self.m, 0] = uk_row[0]
                    Vk[self.m :, 0] = (B[0, :, None] * uk_row[0, None, :]).reshape(-1)
                    dprod_dS = (dB_dS[0, :, None, :] * uk_row[0, None, :, None]).reshape(
                        self.p_bil * self.m, d_s
                    )
                    D_Vk = np.zeros((self.m_eff, self.n_uf), dtype=np.float64)
                    D_Vk[self.m :, :] = dprod_dS @ D_S
                    D_Vk[: self.m, k * self.m : (k + 1) * self.m] = self._I_m_dense
                    for r_b in range(self.p_bil):
                        for j_m in range(self.m):
                            D_Vk[self.m + r_b * self.m + j_m, k * self.m + j_m] += B[0, r_b]
            else:
                Vk_row, dV_dS_3d, dV_dU_3d = eval_bilinear_v_step_and_jac(
                    S_cur, uk_row, self.bil_fn
                )
                Vk = Vk_row.T
                D_Vk = dV_dS_3d[0] @ D_S
                D_Vk[:, k * self.m : (k + 1) * self.m] += dV_dU_3d[0]

            Y_raw = self._P1_c[:, None] + self._P1_zp @ Zp_cur + self._P1_vk @ Vk
            D_Y = self._P1_zp @ D_Zp + self._P1_vk @ D_Vk
            if self._n_vp > 0:
                Y_raw = Y_raw + self._P1_vp @ Vp_cur
                D_Y = D_Y + self._P1_vp @ D_Vp

            if not np.all(np.isfinite(Y_raw)) or np.any(np.abs(Y_raw) > 1e4):
                active = np.isfinite(Y_raw[:, 0]) & (np.abs(Y_raw[:, 0]) <= 1e4)
                Y_next = np.clip(np.nan_to_num(Y_raw, nan=1e4, posinf=1e4, neginf=-1e4), -1e4, 1e4)
                D_Y = D_Y * active[:, None]
            else:
                Y_next = Y_raw

            y_roll[k, :] = Y_next[:, 0]
            J_sqp[k * self.n_y : (k + 1) * self.n_y, :] = D_Y

            if k < self.T_f - 1:
                if self.tau_d == 1:
                    S_cur = Y_next.T
                    D_S = D_Y
                else:
                    S_cur = np.hstack([S_cur[:, self.n_y :], Y_next.T])
                    D_S = np.vstack([D_S[self.n_y :], D_Y])

                if self.lift_fn is not None and self.p > 0:
                    Phi_n, dPhi_dS_3d = self._eval_lift_and_jac(S_cur)
                    D_Phi = dPhi_dS_3d[0] @ D_S
                    Z_n = np.empty((self.n_z, 1), dtype=np.float64)
                    Z_n[: self.n_y, 0] = Y_next[:, 0]
                    Z_n[self.n_y :, 0] = Phi_n[0]
                    D_Zn = np.empty((self.n_z, self.n_uf), dtype=np.float64)
                    D_Zn[: self.n_y, :] = D_Y
                    D_Zn[self.n_y :, :] = D_Phi
                else:
                    Z_n = Y_next
                    D_Zn = D_Y

                Zp_cur = Z_n if self.T_ini == 1 else np.vstack([Zp_cur[self.n_z :], Z_n])
                D_Zp = D_Zn if self.T_ini == 1 else np.vstack([D_Zp[self.n_z :], D_Zn])
                if self.T_ini > 1:
                    Vp_cur = Vk if self.T_ini == 2 else np.vstack([Vp_cur[self.m_eff :], Vk])
                    D_Vp = D_Vk if self.T_ini == 2 else np.vstack([D_Vp[self.m_eff :], D_Vk])

        return y_roll, J_sqp

    def _predict_steady_1step(self, y_eq: np.ndarray, u_eq: np.ndarray) -> np.ndarray:
        """Evaluate learned 1-step operator P_1 at steady output y_eq and constant input u_eq."""
        s_eq = np.tile(y_eq, self.tau_d)[None, :]
        if self.lift_fn is not None and self.p > 0:
            phi_eq = self.lift_fn(s_eq)[0]
            z_one = np.concatenate([y_eq, phi_eq])
        else:
            z_one = y_eq
        z_ini = np.tile(z_one, self.T_ini)
        v_one = self._eval_v_step(s_eq, u_eq[None, :])[0]
        y_next = self._P1_c + self._P1_zp @ z_ini + self._P1_vk @ v_one
        if self._n_vp > 0:
            v_ini = np.tile(v_one, self.T_ini - 1)
            y_next = y_next + self._P1_vp @ v_ini
        return y_next

    def compute_steady_state_input(self, r_vec: np.ndarray) -> np.ndarray:
        """Compute steady-state input target u_ref in [u_min, u_max] from the learned 1-step predictor."""
        key = tuple(np.round(r_vec, 5))
        if key in self._u_ss_cache:
            return self._u_ss_cache[key]

        Q_d = np.asarray(self.config.Q_diag, dtype=np.float64)
        R_d = np.asarray(self.config.R_diag, dtype=np.float64)
        free_y = np.where(Q_d <= 0.0)[0]

        if self.bil_fn is None and free_y.size == 0:
            # Fast exact closed-form box-constrained least squares for affine-in-u, full-Q models
            y_eq = r_vec.copy()
            s_eq = np.tile(y_eq, self.tau_d)[None, :]
            if self.lift_fn is not None and self.p > 0:
                z_one = np.concatenate([y_eq, self.lift_fn(s_eq)[0]])
            else:
                z_one = y_eq
            z_ini = np.tile(z_one, self.T_ini)
            B_ss = self._P1_vk.copy()
            if self._n_vp > 0:
                for lag in range(self.T_ini - 1):
                    B_ss = B_ss + self._P1_vp[:, lag * self.m : (lag + 1) * self.m]
            rhs = y_eq - (self._P1_c + self._P1_zp @ z_ini)
            H = B_ss.T @ B_ss + 1e-5 * np.diag(R_d) + 1e-8 * np.eye(self.m)
            u_ss = np.clip(np.linalg.solve(H, B_ss.T @ rhs), self.u_min, self.u_max)
            self._u_ss_cache[key] = u_ss
            return u_ss

        # General case: solve tiny (|free_y| + m) equilibrium problem on learned P_1
        n_fy = free_y.size
        y_lo = self._y_tr_min[free_y]
        y_hi = self._y_tr_max[free_y]
        bounds = [(float(y_lo[i]), float(y_hi[i])) for i in range(n_fy)] + [
            (float(self.u_min[j]), float(self.u_max[j])) for j in range(self.m)
        ]
        y_base = r_vec.copy()

        def _obj(theta: np.ndarray) -> float:
            y_eq = y_base.copy()
            if n_fy > 0:
                y_eq[free_y] = theta[:n_fy]
            u_eq = theta[n_fy:]
            y_nxt = self._predict_steady_1step(y_eq, u_eq)
            res = y_nxt - y_eq
            return float(np.sum(res ** 2) + 1e-5 * np.sum(R_d * (u_eq ** 2)))

        x0 = np.concatenate([self._y_tr_mean[free_y], np.zeros(self.m, dtype=np.float64)])
        res_opt = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80, "ftol": 1e-14, "gtol": 1e-10})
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
        """Solve online strictly-causal convex-QP (or two-pass analytical SQP) DeePC."""
        z_ini = self._eval_z_ini(y_hist)
        v_ini = self._eval_v_ini(y_hist, u_hist)
        y_ref_flat = y_ref.reshape(-1)
        if u_prev is None:
            u_prev = u_hist[-1] if u_hist.shape[0] > 0 else np.zeros(self.m, dtype=np.float64)

        q_du = np.zeros(self.n_uf, dtype=np.float64)
        if np.any(self.R_du_diag > 0):
            e_prev = np.zeros(self.n_uf, dtype=np.float64)
            e_prev[: self.m] = u_prev
            q_du = -2.0 * (self.D_u.T @ (self.R_du_full * e_prev))

        if self.config.use_centered_cost:
            u_ref_seq = np.zeros((self.T_f, self.m), dtype=np.float64)
            for k_r in range(self.T_f):
                u_ref_seq[k_r] = self.compute_steady_state_input(y_ref[k_r])
            u_ref_flat = u_ref_seq.reshape(-1)
            q_u_center = -2.0 * (self.R_mat * u_ref_flat)
        else:
            u_ref_flat = np.zeros(self.n_uf, dtype=np.float64)
            q_u_center = np.zeros(self.n_uf, dtype=np.float64)

        q_base = q_du + q_u_center

        if not self._use_iterated_sqp:
            self.last_sqp_passes = 0
            self.last_sqp_backtracks = 0
            w_ini = np.concatenate([v_ini, z_ini])
            y_free = self.c_vec + self.P_ini @ w_ini
            err_free = y_free - y_ref_flat
            q = 2.0 * (self.T_causal.T @ (self.Q_mat * err_free)) + q_base
            assert self._solver_linear is not None
            self._solver_linear.update(q=q)
            res = self._solver_linear.solve()
            if res.x is None or not np.all(np.isfinite(res.x)):
                u_sol = -np.linalg.solve(self._P_lin_dense, q)
            else:
                u_sol = res.x
            u_sol = np.clip(u_sol, self._u_min_tile, self._u_max_tile)
            y_f = (y_free + self.T_causal @ u_sol).reshape(self.T_f, self.n_y)
            u_f = u_sol.reshape(self.T_f, self.m)
            return u_f[0].copy(), u_f, y_f

        # Iterated 1-step lifted two-pass Gauss-Newton SQP with analytical J_SQP
        if y_nom_prev is not None and hasattr(self, "_u_nom_prev") and self._u_nom_prev is not None:
            u_nom = np.vstack([self._u_nom_prev[1:], self._u_nom_prev[-1:]]).reshape(-1)
        else:
            u_nom = np.clip(np.tile(u_prev, self.T_f), self._u_min_tile, self._u_max_tile)

        s_t = build_delay_anchors(y_hist[-self.tau_d :], self.tau_d)[-1:]  # (1, d_s)

        def _true_cost(u_vec: np.ndarray, y_r: np.ndarray) -> float:
            err = y_r.reshape(-1) - y_ref_flat
            c_y = float(np.sum(self.Q_mat * (err ** 2)))
            c_u = float(u_vec @ (self._P_u_reg @ u_vec) + q_base @ u_vec)
            return c_y + c_u

        n_iters = max(1, self.config.bil_rti_iters)
        y_roll, J_sqp = self._rollout_and_jac_1step(u_nom, s_t, z_ini, v_ini)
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
                assert self._solver_bil is not None
                px_vals = P_sym[self._triu_r, self._triu_c]
                self._solver_bil.update(Px=px_vals, q=q)
                self._solver_bil.warm_start(x=u_nom)
                res = self._solver_bil.solve()
                if res.x is None or res.info.status_val not in (1, 2) or res.info.iter > 600 or not np.all(np.isfinite(res.x)):
                    P_csc = sp.csc_matrix(
                        (px_vals, self._csc_indices, self._csc_indptr),
                        shape=(self.n_uf, self.n_uf),
                    )
                    solver_b = osqp.OSQP()
                    solver_b.setup(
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
                    res = solver_b.solve()
                    self._solver_bil = solver_b
                u_cand = res.x if (res.x is not None and np.all(np.isfinite(res.x))) else u_unc
                u_cand = np.clip(u_cand, self._u_min_tile, self._u_max_tile)

            if np.max(np.abs(u_cand - u_nom)) <= 1e-6:
                u_nom = u_cand
                break

            step_accepted = False
            need_next_jac = (it + 1 < n_iters)
            for alpha in (1.0, 0.5, 0.25):
                u_try = (1.0 - alpha) * u_nom + alpha * u_cand
                if need_next_jac and alpha == 1.0:
                    y_try, J_try = self._rollout_and_jac_1step(u_try, s_t, z_ini, v_ini)
                else:
                    y_try = self._rollout_only_1step(u_try, s_t, z_ini, v_ini)
                    J_try = None
                c_try = _true_cost(u_try, y_try)
                if c_try <= cur_cost + 1e-9:
                    if alpha < 1.0:
                        backtracks_run += 1
                    u_nom, y_roll, cur_cost = u_try, y_try, c_try
                    if need_next_jac:
                        if J_try is None:
                            _, J_sqp = self._rollout_and_jac_1step(u_nom, s_t, z_ini, v_ini)
                        else:
                            J_sqp = J_try
                    step_accepted = True
                    break
            if not step_accepted:
                break

        self.last_sqp_passes = passes_run
        self.last_sqp_backtracks = backtracks_run
        u_f = u_nom.reshape(self.T_f, self.m)
        self._u_nom_prev = u_f.copy()
        return u_f[0].copy(), u_f, y_roll


def compute_true_steady_state_input(
    system: NonlinearSystem,
    r_vec: np.ndarray,
    Q_diag: np.ndarray,
    R_diag: np.ndarray,
) -> np.ndarray:
    """Compute true-plant steady-state equilibrium input u_ref in [u_min, u_max] for output target r_vec."""
    n_x, m = system.n_x, system.m
    Q_d = np.asarray(Q_diag, dtype=np.float64)
    R_d = np.asarray(R_diag, dtype=np.float64)
    bounds = [(float(system.x_init_low[i]) - 1.5, float(system.x_init_high[i]) + 1.5) for i in range(n_x)] + [
        (float(system.u_min[j]), float(system.u_max[j])) for j in range(m)
    ]

    def _obj(theta: np.ndarray) -> float:
        x_eq = theta[:n_x]
        u_eq = theta[n_x:]
        x_nxt = system.step(x_eq, u_eq)
        y_eq = system.observe(x_eq)
        return float(
            100.0 * np.sum((x_nxt - x_eq) ** 2)
            + np.sum(Q_d * ((y_eq - r_vec) ** 2))
            + 1e-5 * np.sum(R_d * (u_eq ** 2))
        )

    best_u = np.zeros(m, dtype=np.float64)
    best_val = np.inf
    x_init_mid = 0.5 * (system.x_init_low + system.x_init_high)
    x_guess = x_init_mid.copy()
    if system.n_y == n_x:
        x_guess = np.where(Q_d > 0.0, r_vec, x_init_mid)
    elif system.n_y == 1:
        x_guess[0] = r_vec[0]
        if n_x > 1:
            x_guess[1] = 0.0
    for u_init in (np.zeros(m), 0.5 * system.u_max, 0.5 * system.u_min):
        th0 = np.concatenate([x_guess, u_init])
        res = minimize(_obj, th0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80, "ftol": 1e-12})
        if res.fun < best_val and np.all(np.isfinite(res.x)):
            best_val = float(res.fun)
            best_u = np.clip(res.x[n_x:], system.u_min, system.u_max)
    return best_u


class OracleNMPCController:
    """True-plant full-state Oracle NMPC lower bound using exact simulator dynamics
    and converged multi-start Gauss-Newton SQP with tangent-propagated Jacobians.
    """

    def __init__(
        self,
        system: NonlinearSystem,
        T_f: int,
        config: DeePCConfig,
        T_ini: int = 1,
        tau_d: int = 1,
        max_sqp_iters: int = 15,
    ):
        self.system = system
        self.T_ini = T_ini
        self.T_f = T_f
        self.tau_d = tau_d
        self.n_x = system.n_x
        self.m = system.m
        self.n_y = system.n_y
        self.n_uf = T_f * self.m
        self.config = config
        self.max_sqp_iters = max_sqp_iters
        self.u_min = np.asarray(system.u_min, dtype=np.float64).reshape(-1)
        self.u_max = np.asarray(system.u_max, dtype=np.float64).reshape(-1)
        self._u_min_tile = np.tile(self.u_min, self.T_f)
        self._u_max_tile = np.tile(self.u_max, self.T_f)
        self.Q_diag = np.asarray(config.Q_diag, dtype=np.float64)
        self.R_diag = np.asarray(config.R_diag, dtype=np.float64)
        self.R_du_diag = (
            np.zeros(self.m, dtype=np.float64)
            if config.R_du_diag is None
            else np.asarray(config.R_du_diag, dtype=np.float64)
        )
        self.Q_mat = np.tile(self.Q_diag, self.T_f)
        self.R_mat = np.tile(self.R_diag, self.T_f)
        self.R_du_full = np.tile(self.R_du_diag, self.T_f)

        D_u = np.eye(self.n_uf, dtype=np.float64)
        for k in range(1, self.T_f):
            D_u[k * self.m : (k + 1) * self.m, (k - 1) * self.m : k * self.m] = -np.eye(self.m)
        self.D_u = D_u
        self._P_u_reg = np.diag(self.R_mat)
        if np.any(self.R_du_diag > 0):
            self._P_u_reg = self._P_u_reg + (self.D_u.T * self.R_du_full[None, :]) @ self.D_u

        # Precompute upper-triangular CSC mapping for fast OSQP updates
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
        self._I_box = sp.eye(self.n_uf, format="csc")
        P0 = 2.0 * self._P_u_reg + 1e-6 * np.eye(self.n_uf)
        self._solver = osqp.OSQP()
        self._solver.setup(
            P=sp.csc_matrix((P0[self._triu_r, self._triu_c], self._csc_indices, self._csc_indptr), shape=(self.n_uf, self.n_uf)),
            q=np.zeros(self.n_uf, dtype=np.float64),
            A=self._I_box,
            l=self._u_min_tile,
            u=self._u_max_tile,
            verbose=False,
            eps_abs=1e-8,
            eps_rel=1e-8,
            max_iter=4000,
            polish=False,
        )

        self._u_nom_prev: Optional[np.ndarray] = None
        self._u_ss_cache: dict = {}
        self.is_oracle: bool = True
        self.last_sqp_passes: int = 0
        self.last_sqp_backtracks: int = 0

    def _get_u_ref(self, r_vec: np.ndarray) -> np.ndarray:
        if not self.config.use_centered_cost:
            return np.zeros(self.m, dtype=np.float64)
        key = tuple(np.round(r_vec, 5))
        if key not in self._u_ss_cache:
            self._u_ss_cache[key] = compute_true_steady_state_input(
                self.system, r_vec, self.Q_diag, self.R_diag
            )
        return self._u_ss_cache[key]

    def _rollout_only(self, x0: np.ndarray, u_flat: np.ndarray) -> np.ndarray:
        u_seq = u_flat.reshape(self.T_f, self.m)
        xc = x0.copy()
        y_f = np.empty((self.T_f, self.n_y), dtype=np.float64)
        for k in range(self.T_f):
            xc = self.system.step(xc, u_seq[k])
            y_f[k] = self.system.observe(xc)
        return y_f

    def _rollout_and_jac(self, x0: np.ndarray, u_flat: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
        u_seq = u_flat.reshape(self.T_f, self.m)
        xc = x0.copy()
        y_f = np.empty((self.T_f, self.n_y), dtype=np.float64)
        J_y = np.zeros((self.T_f * self.n_y, self.n_uf), dtype=np.float64)
        D_x = np.zeros((self.n_x, self.n_uf), dtype=np.float64)
        # Observation Jacobian C = dy/dx (exact for linear observe, computed via FD once per step)
        for k in range(self.T_f):
            uk = u_seq[k]
            x_next = self.system.step(xc, uk)
            y_f[k] = self.system.observe(x_next)

            A_k = np.empty((self.n_x, self.n_x), dtype=np.float64)
            for i in range(self.n_x):
                xp = xc.copy(); xp[i] += eps
                xm = xc.copy(); xm[i] -= eps
                A_k[:, i] = (self.system.step(xp, uk) - self.system.step(xm, uk)) / (2.0 * eps)
            B_k = np.empty((self.n_x, self.m), dtype=np.float64)
            for j in range(self.m):
                up = uk.copy(); up[j] += eps
                um = uk.copy(); um[j] -= eps
                B_k[:, j] = (self.system.step(xc, up) - self.system.step(xc, um)) / (2.0 * eps)

            D_x = A_k @ D_x
            D_x[:, k * self.m : (k + 1) * self.m] += B_k

            if self.n_y == self.n_x:
                J_y[k * self.n_y : (k + 1) * self.n_y, :] = D_x
            else:
                C_k = np.empty((self.n_y, self.n_x), dtype=np.float64)
                for i in range(self.n_x):
                    xp = x_next.copy(); xp[i] += eps
                    xm = x_next.copy(); xm[i] -= eps
                    C_k[:, i] = (self.system.observe(xp) - self.system.observe(xm)) / (2.0 * eps)
                J_y[k * self.n_y : (k + 1) * self.n_y, :] = C_k @ D_x
            xc = x_next
        return y_f, J_y

    def _run_sqp_from(
        self,
        x0: np.ndarray,
        u_init: np.ndarray,
        y_ref_flat: np.ndarray,
        q_base: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        u_nom = np.clip(u_init.copy(), self._u_min_tile, self._u_max_tile)

        def _cost(u_v: np.ndarray, y_r: np.ndarray) -> float:
            err = y_r.reshape(-1) - y_ref_flat
            return float(np.sum(self.Q_mat * (err ** 2)) + u_v @ (self._P_u_reg @ u_v) + q_base @ u_v)

        y_roll, J_sqp = self._rollout_and_jac(x0, u_nom)
        cur_cost = _cost(u_nom, y_roll)
        for it in range(self.max_sqp_iters):
            y_lin_0 = y_roll.reshape(-1) - J_sqp @ u_nom
            err_0 = y_lin_0 - y_ref_flat
            P = (J_sqp.T * self.Q_mat[None, :]) @ J_sqp + self._P_u_reg
            P_sym = 0.5 * (P + P.T) * 2.0 + 1e-8 * np.eye(self.n_uf)
            q = 2.0 * (J_sqp.T @ (self.Q_mat * err_0)) + q_base

            u_unc = -np.linalg.solve(P_sym, q)
            if np.all(u_unc >= self._u_min_tile) and np.all(u_unc <= self._u_max_tile):
                u_cand = u_unc
            else:
                px_vals = P_sym[self._triu_r, self._triu_c]
                self._solver.update(Px=px_vals, q=q)
                self._solver.warm_start(x=u_nom)
                res = self._solver.solve()
                if res.x is None or res.info.status_val not in (1, 2) or not np.all(np.isfinite(res.x)):
                    s_new = osqp.OSQP()
                    s_new.setup(
                        P=sp.csc_matrix((px_vals, self._csc_indices, self._csc_indptr), shape=(self.n_uf, self.n_uf)),
                        q=q, A=self._I_box, l=self._u_min_tile, u=self._u_max_tile,
                        verbose=False, eps_abs=1e-8, eps_rel=1e-8, max_iter=4000, polish=False,
                    )
                    res = s_new.solve()
                    self._solver = s_new
                u_cand = np.clip(res.x if (res.x is not None and np.all(np.isfinite(res.x))) else u_unc, self._u_min_tile, self._u_max_tile)

            step_norm = float(np.max(np.abs(u_cand - u_nom)))
            if step_norm <= 1e-6:
                u_nom = u_cand
                y_roll = self._rollout_only(x0, u_nom)
                cur_cost = _cost(u_nom, y_roll)
                break

            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.05):
                u_try = (1.0 - alpha) * u_nom + alpha * u_cand
                y_try = self._rollout_only(x0, u_try)
                c_try = _cost(u_try, y_try)
                if c_try <= cur_cost + 1e-9:
                    u_nom, y_roll, cur_cost = u_try, y_try, c_try
                    if it + 1 < self.max_sqp_iters:
                        y_roll, J_sqp = self._rollout_and_jac(x0, u_nom)
                    accepted = True
                    break
            if not accepted:
                break
        return u_nom, y_roll, cur_cost

    def solve(
        self,
        y_hist: np.ndarray,
        u_hist: np.ndarray,
        y_ref: np.ndarray,
        u_prev: Optional[np.ndarray] = None,
        y_nom_prev: Optional[np.ndarray] = None,
        x_true: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0 = np.asarray(x_true if x_true is not None else y_hist[-1], dtype=np.float64)
        y_ref_flat = y_ref.reshape(-1)
        if u_prev is None:
            u_prev = np.zeros(self.m, dtype=np.float64)

        q_du = np.zeros(self.n_uf, dtype=np.float64)
        if np.any(self.R_du_diag > 0):
            e_prev = np.zeros(self.n_uf, dtype=np.float64)
            e_prev[: self.m] = u_prev
            q_du = -2.0 * (self.D_u.T @ (self.R_du_full * e_prev))
        u_ref_seq = np.stack([self._get_u_ref(y_ref[k]) for k in range(self.T_f)], axis=0)
        q_u_center = -2.0 * (self.R_mat * u_ref_seq.reshape(-1)) if self.config.use_centered_cost else np.zeros(self.n_uf)
        q_base = q_du + q_u_center

        inits = []
        if self._u_nom_prev is not None:
            inits.append(np.vstack([self._u_nom_prev[1:], self._u_nom_prev[-1:]]).reshape(-1))
        inits.append(u_ref_seq.reshape(-1))

        best_u, best_y, best_c = None, None, np.inf
        for u0 in inits:
            u_s, y_s, c_s = self._run_sqp_from(x0, u0, y_ref_flat, q_base)
            if c_s < best_c:
                best_u, best_y, best_c = u_s, y_s, c_s

        assert best_u is not None and best_y is not None
        u_f = best_u.reshape(self.T_f, self.m)
        self._u_nom_prev = u_f.copy()
        return u_f[0].copy(), u_f, best_y


def _steady_state_mask(ref_traj: np.ndarray, T_f: int = 10, window: int = 10) -> np.ndarray:
    """Identify settled steady-state steps of each constant plateau, excluding the
    T_f-step anticipatory preview window prior to interior reference jumps.
    """
    n_steps = ref_traj.shape[0]
    diffs = np.linalg.norm(np.diff(ref_traj, axis=0), axis=1)
    change_pts = list(np.where(diffs > 1e-6)[0] + 1)
    if len(change_pts) > n_steps // 4:
        mask = np.zeros(n_steps, dtype=bool)
        mask[max(0, int(0.75 * n_steps)) :] = True
        return mask
    seg_ends = change_pts + [n_steps]
    seg_starts = [0] + change_pts
    mask = np.zeros(n_steps, dtype=bool)
    for idx, (st, en) in enumerate(zip(seg_starts, seg_ends)):
        is_last = (idx == len(seg_ends) - 1)
        eff_en = en if is_last else max(st + 1, en - T_f)
        mid = st + (en - st) // 2
        eff_st = max(st, min(mid, eff_en - 1))
        if is_last:
            eff_st = max(st, en - window)
        mask[eff_st:eff_en] = True
    if not np.any(mask):
        mask[max(0, n_steps - window) :] = True
    return mask


def simulate_closed_loop_deepc(
    system: NonlinearSystem,
    controller: Any,
    x0: np.ndarray,
    ref_traj: np.ndarray,
    noise_std: float = 0.0,
    seed: int = 123,
    state_bound: float = 15.0,
    deploy_system: Optional[NonlinearSystem] = None,
    disturbance_fn: Optional[Callable[[int, np.ndarray, np.random.Generator], np.ndarray]] = None,
    u_ref_true: Optional[np.ndarray] = None,
) -> dict:
    """Run closed-loop receding-horizon DeePC simulation."""
    plant = deploy_system if deploy_system is not None else system
    rng = np.random.default_rng(seed)
    n_steps = ref_traj.shape[0]
    T_ini = controller.T_ini
    T_f = controller.T_f
    tau_d = controller.tau_d
    n_warmup = T_ini + tau_d - 1

    xs = np.zeros((n_steps + 1, plant.n_x), dtype=np.float64)
    ys_true = np.zeros((n_steps + 1, plant.n_y), dtype=np.float64)
    ys_meas = np.zeros((n_steps + 1, plant.n_y), dtype=np.float64)
    us = np.zeros((n_steps, plant.m), dtype=np.float64)

    xs[0] = np.asarray(x0, dtype=np.float64)
    ys_true[0] = plant.observe(xs[0])
    ys_meas[0] = ys_true[0] + (rng.normal(0.0, noise_std, size=plant.n_y) if noise_std > 0 else 0.0)

    y_buffer = [ys_meas[0].copy() for _ in range(n_warmup)]
    u_buffer = [np.zeros(plant.m, dtype=np.float64) for _ in range(max(1, T_ini - 1))]

    y_nom_prev: Optional[np.ndarray] = None
    diverged = False
    solve_times_ms = []
    sqp_pass2_hits = 0
    sqp_backtrack_hits = 0
    sqp_active_steps = 0

    for t in range(n_steps):
        ref_slice = np.zeros((T_f, plant.n_y), dtype=np.float64)
        for k in range(T_f):
            ref_slice[k] = ref_traj[min(n_steps - 1, t + k)]

        y_hist = np.stack(y_buffer[-n_warmup:], axis=0)
        u_hist = (
            np.stack(u_buffer[-(T_ini - 1) :], axis=0)
            if T_ini > 1
            else np.zeros((0, plant.m), dtype=np.float64)
        )
        u_prev = u_buffer[-1] if u_buffer else np.zeros(plant.m, dtype=np.float64)

        t_solve_0 = time.perf_counter()
        if getattr(controller, "is_oracle", False):
            u_t, _, y_f_pred = controller.solve(
                y_hist=y_hist, u_hist=u_hist, y_ref=ref_slice,
                u_prev=u_prev, y_nom_prev=y_nom_prev, x_true=xs[t],
            )
        else:
            u_t, _, y_f_pred = controller.solve(
                y_hist=y_hist, u_hist=u_hist, y_ref=ref_slice,
                u_prev=u_prev, y_nom_prev=y_nom_prev,
            )
        solve_times_ms.append((time.perf_counter() - t_solve_0) * 1000.0)

        n_passes = int(getattr(controller, "last_sqp_passes", 0))
        if n_passes > 0:
            sqp_active_steps += 1
            if n_passes >= 2:
                sqp_pass2_hits += 1
            if int(getattr(controller, "last_sqp_backtracks", 0)) > 0:
                sqp_backtrack_hits += 1

        y_nom_prev = y_f_pred
        us[t] = u_t

        x_next = plant.step(xs[t], u_t)
        if disturbance_fn is not None:
            x_next = x_next + disturbance_fn(t, x_next, rng)
        if not np.all(np.isfinite(x_next)) or np.max(np.abs(x_next)) > state_bound:
            diverged = True
            xs[t + 1 :] = np.clip(np.nan_to_num(x_next, nan=state_bound), -state_bound, state_bound)
            ys_true[t + 1 :] = np.array([plant.observe(xs[k]) for k in range(t + 1, n_steps + 1)])
            break

        xs[t + 1] = x_next
        ys_true[t + 1] = plant.observe(x_next)
        y_m = ys_true[t + 1] + (
            rng.normal(0.0, noise_std, size=plant.n_y) if noise_std > 0 else 0.0
        )
        ys_meas[t + 1] = y_m
        y_buffer.append(y_m)
        u_buffer.append(u_t.copy())

    Q_w = np.asarray(controller.config.Q_diag, dtype=np.float64)
    R_w = np.asarray(controller.config.R_diag, dtype=np.float64)
    R_du_w = (
        np.zeros(plant.m, dtype=np.float64)
        if controller.config.R_du_diag is None
        else np.asarray(controller.config.R_du_diag, dtype=np.float64)
    )
    Q_norm = Q_w / (np.sum(Q_w) + 1e-12)
    err_all = ys_true[1:] - ref_traj
    tracking_rmse = float(np.sqrt(np.mean(np.sum((err_all ** 2) * Q_norm[None, :], axis=1))))
    ss_mask = _steady_state_mask(ref_traj, T_f=T_f, window=10)
    steady_state_rmse = float(np.sqrt(np.mean(np.sum((err_all[ss_mask] ** 2) * Q_norm[None, :], axis=1))))

    du_all = np.vstack([us[0:1], np.diff(us, axis=0)])
    u_diff = us - u_ref_true if u_ref_true is not None else us
    closed_loop_cost = float(
        np.mean(
            np.sum((err_all ** 2) * Q_w[None, :], axis=1)
            + np.sum((u_diff ** 2) * R_w[None, :], axis=1)
            + np.sum((du_all ** 2) * R_du_w[None, :], axis=1)
        )
    )

    primary_idx = int(np.argmax(Q_w))
    primary_rmse = float(np.sqrt(np.mean(err_all[:, primary_idx] ** 2)))
    tracking_mae = float(np.mean(np.abs(err_all[:, primary_idx])))
    control_energy = float(np.mean(np.sum(us ** 2, axis=1)))
    solve_arr = np.asarray(solve_times_ms, dtype=np.float64) if solve_times_ms else np.zeros(1)
    solve_ms_mean = float(np.mean(solve_arr))
    solve_ms_median = float(np.median(solve_arr))
    solve_ms_p95 = float(np.percentile(solve_arr, 95))
    solve_ms_std = float(np.std(solve_arr))

    return {
        "xs": xs,
        "ys": ys_true,
        "ys_meas": ys_meas,
        "us": us,
        "ref": ref_traj,
        "tracking_rmse": tracking_rmse,
        "steady_state_rmse": steady_state_rmse,
        "closed_loop_cost": closed_loop_cost,
        "primary_rmse": primary_rmse,
        "tracking_mae": tracking_mae,
        "control_energy": control_energy,
        "solve_ms_mean": solve_ms_mean,
        "solve_ms_median": solve_ms_median,
        "solve_ms_p95": solve_ms_p95,
        "solve_ms_std": solve_ms_std,
        "sqp_pass2_frac": float(sqp_pass2_hits / sqp_active_steps) if sqp_active_steps > 0 else 0.0,
        "sqp_backtrack_frac": float(sqp_backtrack_hits / sqp_active_steps) if sqp_active_steps > 0 else 0.0,
        "diverged": diverged,
    }
