"""Generate publication-quality figures for WKSL (Willems-Krylov Spectral Lifting)."""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

COLORS = {
    "Linear DeePC": "#7f8c8d",
    "Poly-deg2": "#b2bec3",
    "Poly-deg3": "#636e72",
    "RBF-TPS(10)": "#e17055",
    "RBF-Gauss(10)": "#fab1a0",
    "Kernel-EDMD(8)": "#fdcb6e",
    "DeepKoopman-MLP(8)": "#0984e3",
    "WKSL (Stage 1-2)": "#00b894",
    "WKSL (Full)": "#6c5ce7",
}


def _safe_key(mname: str) -> str:
    return mname.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")


def make_fig1_benchmark_bars(results: dict, out_dir: str) -> None:
    benchmarks = list(results["benchmarks"].keys())
    nice_names = {
        "ExactFiniteKoopman": "1. Exact Finite Koopman\n(True minimal p* = 2)",
        "ForcedDuffing": "2. Forced Double-Well\nDuffing Oscillator",
        "VanDerPol": "3. Van der Pol\nLimit-Cycle Oscillator",
        "InvertedPendulum": "4. Inverted Pendulum\n(Large-Angle sin(theta))",
        "BilinearDCMotor": "5. Bilinear DC Motor\n(State-Input Coupling)",
        "PartialObsDuffing": "6. Partially Observed\nNoisy Duffing (y = q + v)",
    }
    methods = [
        "Linear DeePC",
        "Poly-deg3",
        "RBF-TPS(10)",
        "Kernel-EDMD(8)",
        "DeepKoopman-MLP(8)",
        "WKSL (Full)",
    ]
    short_labels = ["Linear", "Poly-3", "RBF-TPS", "K-EDMD", "DeepK", "WKSL\n(Ours)"]

    fig, axes = plt.subplots(2, 6, figsize=(17.5, 6.8), constrained_layout=True)

    for col, bkey in enumerate(benchmarks):
        mdata = results["benchmarks"][bkey]["methods"]

        # Row 0: Open-Loop T_f NMSE (log scale)
        ax0 = axes[0, col]
        ol_vals = [max(1e-17, mdata[m]["ol_nmse"]) for m in methods]
        ps = [mdata[m]["p"] for m in methods]
        bar_cols = [COLORS[m] for m in methods]
        x = np.arange(len(methods))
        bars = ax0.bar(x, ol_vals, color=bar_cols, edgecolor="black", linewidth=0.6, width=0.72)
        ax0.set_yscale("log")
        ax0.set_title(nice_names.get(bkey, bkey), pad=8)
        ax0.set_xticks(x)
        ax0.set_xticklabels(short_labels, rotation=28, ha="right")
        if col == 0:
            ax0.set_ylabel("Open-Loop Multi-Step NMSE\n(log scale, lower is better)")

        # Annotate lifting dimension p on top of each bar
        min_v, max_v = min(ol_vals), max(ol_vals)
        if min_v < 1e-12:
            ax0.set_ylim(1e-18, max_v * 15.0)
        else:
            ax0.set_ylim(min_v * 0.35, max_v * 5.0)
        for rect, p_val, val, m in zip(bars, ps, ol_vals, methods):
            bil = mdata[m].get("certificate", {}).get("recommend_bilinear", False)
            lbl = f"p={p_val}+B" if bil else f"p={p_val}"
            y_pos = max(val * 1.45, 2.5e-18) if min_v < 1e-12 else val * 1.25
            ax0.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_pos,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if m == "WKSL (Full)" else "normal",
                color="#6c5ce7" if m == "WKSL (Full)" else "#2d3436",
            )

        # Row 1: Closed-Loop Convex-QP DeePC Tracking RMSE
        ax1 = axes[1, col]
        cl_vals = [mdata[m]["cl_rmse"] for m in methods]
        bars1 = ax1.bar(x, cl_vals, color=bar_cols, edgecolor="black", linewidth=0.6, width=0.72)
        ax1.set_xticks(x)
        ax1.set_xticklabels(short_labels, rotation=28, ha="right")
        if col == 0:
            ax1.set_ylabel("Closed-Loop DeePC RMSE\n(lower is better)")
        ymax1 = max(cl_vals) * 1.25
        ax1.set_ylim(0, max(ymax1, 1e-3))
        for rect, val, m in zip(bars1, cl_vals, methods):
            div = mdata[m]["diverged"]
            txt = f"{val:.2f}*" if div else f"{val:.2f}"
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.02 * ymax1,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if m == "WKSL (Full)" else "normal",
                color="#d63031" if div else "#2d3436",
            )

    fig.suptitle(
        "Willems-Krylov Spectral Lifting (WKSL) vs. Koopman-DeePC Baselines Across Six Nonlinear Regimes",
        fontsize=13.5,
        fontweight="bold",
        y=1.06,
    )
    out_path = os.path.join(out_dir, "fig1_benchmark_comparison.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig2_closed_loop_trajectories(results: dict, trajs: dict, out_dir: str) -> None:
    panels = [
        ("ForcedDuffing", 0, "Position q(t)", "Forced Double-Well Duffing (Well Switching & Saddle Stabilization)"),
        ("VanDerPol", 0, "Position x1(t)", "Van der Pol Oscillator (Limit-Cycle Suppression & Tracking)"),
        ("InvertedPendulum", 0, "Angle theta(t) [rad]", "Inverted Pendulum (Large-Angle Swing & Upright Tracking)"),
        ("BilinearDCMotor", 1, "Output x2(t)", "Bilinear DC Motor (Auto-Detected Bilinear Convex-QP DeePC)"),
    ]
    plot_methods = [
        ("Linear DeePC", "--", 1.5, 0.85),
        ("RBF-TPS(10)", "-.", 1.5, 0.85),
        ("DeepKoopman-MLP(8)", ":", 1.8, 0.95),
        ("WKSL (Full)", "-", 2.4, 1.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), constrained_layout=True)
    for ax, (bkey, out_idx, ylabel, title) in zip(axes.flat, panels):
        ref = trajs[f"{bkey}__ref"]
        t = np.arange(1, ref.shape[0] + 1)
        ax.plot(t, ref[:, out_idx], color="black", linestyle="-", linewidth=1.8, alpha=0.55, label="Reference")

        mdata = results["benchmarks"][bkey]["methods"]
        for mname, ls, lw, alpha in plot_methods:
            sk = _safe_key(mname)
            ys = trajs[f"{bkey}__{sk}__ys"][1:, out_idx]
            rmse = mdata[mname]["cl_rmse"]
            p_val = mdata[mname]["p"]
            lbl = f"{mname} (p={p_val}, RMSE={rmse:.3f})"
            ax.plot(t, ys, color=COLORS[mname], linestyle=ls, linewidth=lw, alpha=alpha, label=lbl)

        ax.set_title(title)
        ax.set_xlabel("Time Step k")
        ax.set_ylabel(ylabel)
        # Keep y-limits cleanly bounded around reference + WKSL
        ref_min, ref_max = float(np.min(ref[:, out_idx])), float(np.max(ref[:, out_idx]))
        span = max(0.8, ref_max - ref_min)
        ax.set_ylim(ref_min - 0.85 * span, ref_max + 0.85 * span)
        ax.legend(loc="best", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Closed-Loop Convex-QP DeePC Tracking Performance with Automatically Discovered WKSL Lifters",
        fontsize=13.5,
        fontweight="bold",
        y=1.04,
    )
    out_path = os.path.join(out_dir, "fig2_closed_loop_trajectories.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig3_discovery_and_certificate(
    results: dict,
    interp: dict | None,
    out_dir: str,
) -> None:
    ncols = 3 if interp else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.3 * ncols, 5.4), constrained_layout=True)
    ax1, ax2 = axes[0], axes[1]

    # Panel A: Automatic Minimal Dimension Discovery U-curves
    curve_specs = [
        ("ExactFiniteKoopman", "#6c5ce7", "o", "ExactFiniteKoopman (True p*=2)"),
        ("ForcedDuffing", "#00b894", "s", "ForcedDuffing"),
        ("VanDerPol", "#0984e3", "^", "VanDerPol"),
        ("InvertedPendulum", "#e17055", "D", "InvertedPendulum"),
        ("PartialObsDuffing", "#fdcb6e", "v", "PartialObsDuffing (Noisy)"),
    ]
    for bkey, col, marker, label in curve_specs:
        entry = results["benchmarks"][bkey]["methods"]["WKSL (Full)"]
        vc = entry["val_curve"]
        ps = sorted(int(k) for k in vc.keys())
        vals = [max(1e-16, vc[str(p)]) for p in ps]
        p_star = entry["p"]
        ax1.plot(ps, vals, color=col, marker=marker, linewidth=2.0, markersize=5.5, label=f"{label} -> p*={p_star}")
        if str(p_star) in vc:
            ax1.scatter(
                [p_star],
                [max(1e-16, vc[str(p_star)])],
                color=col,
                edgecolor="black",
                s=140,
                marker="*",
                zorder=6,
            )

    ax1.set_yscale("log")
    ax1.set_xlabel("Candidate Lifting Dimension p")
    ax1.set_ylabel("Leak-Free Behavioral CV NMSE (log)")
    ax1.set_title("A. Automatic Minimal Dimension Discovery (Star = Auto p*)")
    ax1.set_xticks(range(0, 11))
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel B: Exact 4-Way Orthogonal Nonlinearity Certificate
    bkeys = list(results["benchmarks"].keys())
    labels = [
        "ExactFinite\nKoopman",
        "Forced\nDuffing",
        "Van der Pol",
        "Inverted\nPendulum",
        "Bilinear\nDC Motor",
        "Partial-Obs\nNoisy Duffing",
    ]
    state_cap, state_rem, inp_nl, bil_frac, floor_frac = [], [], [], [], []
    for bk in bkeys:
        cert = results["benchmarks"][bk]["methods"]["WKSL (Full)"]["certificate"]
        state_cap.append(cert["state_captured"] * 100.0)
        state_rem.append(cert["state_remaining"] * 100.0)
        inp_nl.append(cert["input_nonlin"] * 100.0)
        bil_frac.append(cert["bilinear"] * 100.0)
        floor_frac.append(cert["noise_lag_floor"] * 100.0)

    y = np.arange(len(bkeys))
    s_cap = np.array(state_cap)
    s_rem = np.array(state_rem)
    i_nl = np.array(inp_nl)
    b_fr = np.array(bil_frac)
    f_fr = np.array(floor_frac)

    ax2.barh(y, s_cap, color="#00b894", edgecolor="white", label="State-Linearized (WKSL)")
    ax2.barh(y, s_rem, left=s_cap, color="#55efc4", edgecolor="white", label="Remaining State-Liftable")
    ax2.barh(y, i_nl, left=s_cap + s_rem, color="#fdcb6e", edgecolor="white", label="Hammerstein Input NL")
    ax2.barh(y, b_fr, left=s_cap + s_rem + i_nl, color="#d63031", edgecolor="white", label="Bilinear g(x)u (Auto-BIL)")
    ax2.barh(y, f_fr, left=s_cap + s_rem + i_nl + b_fr, color="#636e72", edgecolor="white", label="Noise / Lag Floor")

    for idx, bk in enumerate(bkeys):
        cert = results["benchmarks"][bk]["methods"]["WKSL (Full)"]["certificate"]
        fam = results["benchmarks"][bk]["methods"]["WKSL (Full)"]["selected_family"]
        tag = f"Auto-BIL(p_b={cert['p_bil_selected']})" if cert["recommend_bilinear"] else f"{fam}"
        ax2.text(
            101.5,
            idx,
            tag,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color="#d63031" if cert["recommend_bilinear"] else "#2d3436",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 134)
    ax2.set_xlabel("Share of 1-Step Nonlinear Residual Variance (%)")
    ax2.set_title("B. Exact 4-Way Nonlinearity Certificate (Theorem 2)")
    ax2.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.95)

    # Panel C: Physical Lie-Derivative Rediscovery R^2
    if ncols == 3 and interp is not None:
        ax3 = axes[2]
        obs_labels, lin_r2s, wksl_r2s = [], [], []
        order_items = [
            ("ExactFiniteKoopman", "x1^2", "Exact: x1^2"),
            ("ExactFiniteKoopman", "x1^3", "Exact: x1^3"),
            ("ForcedDuffing", "q^3 (cubic restoring force)", "Duffing: q^3"),
            ("ForcedDuffing", "q^2 * v (1st Lie deriv of q^3)", "Duffing: q^2*v"),
            ("VanDerPol", "x1^2 * x2 (nonlinear damping)", "VdP: x1^2*x2"),
            ("InvertedPendulum", "sin(theta) (gravity torque)", "Pendulum: sin(th)"),
            ("InvertedPendulum", "cos(theta) * omega (1st Lie deriv)", "Pendulum: cos(th)*om"),
            ("BilinearDCMotor", "x1^2 (state nonlinearity)", "BiMotor: x1^2"),
        ]
        for bk, okey, short in order_items:
            if bk in interp and okey in interp[bk]["state_r2"]:
                obs_labels.append(short)
                lin_r2s.append(interp[bk]["state_r2"][okey]["linear_r2"])
                wksl_r2s.append(interp[bk]["state_r2"][okey]["wksl_r2"])
        if "BilinearDCMotor" in interp and "x1 (bilinear input gain g(x))" in interp["BilinearDCMotor"]["bil_r2"]:
            obs_labels.append("BiMotor: g(x)=x1 [BIL]")
            lin_r2s.append(0.0)
            wksl_r2s.append(interp["BilinearDCMotor"]["bil_r2"]["x1 (bilinear input gain g(x))"])

        y3 = np.arange(len(obs_labels))
        h = 0.36
        ax3.barh(y3 + h / 2, lin_r2s, height=h, color="#b2bec3", edgecolor="black", linewidth=0.5, label="Linear Basis [1, y]")
        ax3.barh(y3 - h / 2, wksl_r2s, height=h, color="#6c5ce7", edgecolor="black", linewidth=0.5, label="WKSL Auto-Lifted Basis")
        for idx, val in enumerate(wksl_r2s):
            ax3.text(min(1.01, val + 0.015), idx - h / 2, f"{val:.4f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#2d3436")
        ax3.set_yticks(y3)
        ax3.set_yticklabels(obs_labels)
        ax3.invert_yaxis()
        ax3.set_xlim(0, 1.18)
        ax3.set_xlabel("Subspace Reconstruction R^2 on Unseen Test States")
        ax3.set_title("C. Auto-Rediscovery of True Physical Lie Observables")
        ax3.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.95)

    out_path = os.path.join(out_dir, "fig3_discovery_and_certificate.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig4_noise_and_pareto(results: dict, ablation: dict | None, out_dir: str) -> None:
    ncols = 3 if (ablation and "sample_efficiency" in ablation) else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 5.0), constrained_layout=True)
    ax1 = axes[0]

    # Panel 1: Noise robustness on InvertedPendulum
    ns = results["noise_sweep"]
    sigmas = sorted(float(k) for k in ns.keys())
    methods_n = ["Linear DeePC", "Poly-deg3", "RBF-TPS(10)", "DeepKoopman-MLP(8)", "WKSL (Full)"]
    markers = ["o", "s", "^", "D", "*"]
    for m, mk in zip(methods_n, markers):
        vals = [ns[str(s)][m]["ol_nmse"] for s in sigmas]
        lw = 2.6 if m == "WKSL (Full)" else 1.7
        ms = 10 if m == "WKSL (Full)" else 6
        ax1.plot(sigmas, vals, color=COLORS[m], marker=mk, linewidth=lw, markersize=ms, label=m)

    ax1.set_yscale("log")
    ax1.set_xlabel("Measurement Noise Std (sigma_v)")
    ax1.set_ylabel("Unseen Clean Test Multi-Step NMSE (log)")
    ax1.set_title("A. Noise Robustness (InvertedPendulum)")
    ax1.legend(loc="best", frameon=True, framealpha=0.92)

    # Panel 2 (optional): Sample-Efficiency Scaling on InvertedPendulum
    if ncols == 3 and ablation is not None:
        ax_se = axes[1]
        se = ablation["sample_efficiency"]
        ntrajs = sorted(int(k) for k in se.keys())
        se_methods = ["Linear DeePC", "RBF-TPS(10)", "DeepKoopman-MLP(8)", "WKSL (Full)"]
        se_markers = ["o", "^", "D", "*"]
        for m, mk in zip(se_methods, se_markers):
            vals = [se[str(n)][m]["ol_nmse"] for n in ntrajs]
            lw = 2.6 if m == "WKSL (Full)" else 1.7
            ms = 10 if m == "WKSL (Full)" else 6
            ax_se.plot(ntrajs, vals, color=COLORS[m], marker=mk, linewidth=lw, markersize=ms, label=m)
        ax_se.set_yscale("log")
        ax_se.set_xlabel("Offline Training Trajectories (n_traj)")
        ax_se.set_ylabel("Unseen Test Multi-Step NMSE (log)")
        ax_se.set_title("B. Sample Efficiency (InvertedPendulum)")
        ax_se.set_xticks(ntrajs)
        ax_se.legend(loc="best", frameon=True, framealpha=0.92)

    # Last panel: Parsimony vs Accuracy Pareto Frontier
    ax2 = axes[-1]
    full_bkeys = ["ForcedDuffing", "VanDerPol", "InvertedPendulum", "BilinearDCMotor"]
    all_methods = [
        "Linear DeePC",
        "Poly-deg2",
        "Poly-deg3",
        "RBF-TPS(10)",
        "RBF-Gauss(10)",
        "Kernel-EDMD(8)",
        "DeepKoopman-MLP(8)",
        "WKSL (Stage 1-2)",
        "WKSL (Full)",
    ]
    # Explicit non-overlapping annotation offsets (dx_pts, dy_pts, ha, va)
    label_offsets = {
        "Linear DeePC": (8, -4, "left", "top"),
        "Poly-deg2": (8, 4, "left", "bottom"),
        "Poly-deg3": (-8, 6, "right", "bottom"),
        "Kernel-EDMD(8)": (-8, -4, "right", "top"),
        "RBF-Gauss(10)": (-8, 10, "right", "bottom"),
        "RBF-TPS(10)": (-8, -10, "right", "top"),
        "DeepKoopman-MLP(8)": (-8, 0, "right", "center"),
        "WKSL (Stage 1-2)": (10, -10, "left", "top"),
        "WKSL (Full)": (10, 10, "left", "bottom"),
    }
    for m in all_methods:
        avg_p = float(np.mean([results["benchmarks"][bk]["methods"][m]["p"] for bk in full_bkeys]))
        gm_ol = float(
            np.exp(
                np.mean(
                    [np.log(max(1e-12, results["benchmarks"][bk]["methods"][m]["ol_nmse"])) for bk in full_bkeys]
                )
            )
        )
        sz = 250 if m == "WKSL (Full)" else (160 if m == "WKSL (Stage 1-2)" else 95)
        mk = "*" if m == "WKSL (Full)" else ("P" if m == "WKSL (Stage 1-2)" else "o")
        ax2.scatter(avg_p, gm_ol, color=COLORS[m], s=sz, marker=mk, edgecolor="black", linewidth=0.9, zorder=5)
        dx, dy, ha, va = label_offsets[m]
        ax2.annotate(
            f"{m} (p={avg_p:.1f})",
            (avg_p, gm_ol),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.7,
            fontweight="bold" if "WKSL" in m else "normal",
            ha=ha,
            va=va,
            arrowprops={"arrowstyle": "-", "color": "#b2bec3", "lw": 0.6} if abs(dy) >= 8 else None,
        )

    ax2.set_yscale("log")
    ax2.set_xlim(-0.8, 11.2)
    ax2.set_ylim(3.5e-3, 2.2e-1)
    ax2.set_xlabel("Average Lifting Dimension p (Lower = Better PE)")
    ax2.set_ylabel("Geometric Mean Multi-Step NMSE (log)")
    ax2.set_title(f"{'C' if ncols == 3 else 'B'}. Parsimony vs. Accuracy Pareto Frontier")

    out_path = os.path.join(out_dir, "fig4_noise_and_pareto.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    with open("results/benchmark_results.json") as f:
        results = json.load(f)
    ablation = None
    if os.path.exists("results/ablation_results.json"):
        with open("results/ablation_results.json") as f:
            ablation = json.load(f)
    interp = None
    if os.path.exists("results/interpretability_results.json"):
        with open("results/interpretability_results.json") as f:
            interp = json.load(f)
    trajs = dict(np.load("results/trajectories.npz"))

    make_fig1_benchmark_bars(results, out_dir)
    make_fig2_closed_loop_trajectories(results, trajs, out_dir)
    make_fig3_discovery_and_certificate(results, interp, out_dir)
    make_fig4_noise_and_pareto(results, ablation, out_dir)
    print(f"Generated all 4 publication figures in {out_dir}/")


if __name__ == "__main__":
    main()
