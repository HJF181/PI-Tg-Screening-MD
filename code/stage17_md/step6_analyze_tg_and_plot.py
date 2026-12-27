#!/usr/bin/env python3
"""Stage 17 — Step 6: Extract Glass Transition Temperature (Tg) from Specific Volume vs Temperature (v-T)
via Continuous Piecewise Bilinear Least-Squares + Bootstrap Uncertainty, and Generate HD Snapshots #5 & #6.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates_config import CANDIDATES, get_candidate_dir  # noqa: E402
from step4_run_lammps_equilibration import read_lammpstrj_single  # noqa: E402


def fit_continuous_bilinear_tg(
    T: np.ndarray,
    V: np.ndarray,
    t_min_search: float = 250.0,
    t_max_search: float = 620.0,
) -> dict[str, Any]:
    """Fit exact continuous piecewise linear model:
         V(T) = v0 + s_g * (T - Tg)   for T <= Tg
         V(T) = v0 + s_r * (T - Tg)   for T >  Tg
    Minimizes exact sum of squared residuals over dense Tg grid with physical constraint s_r > s_g > 0.
    """
    grid = np.linspace(t_min_search, t_max_search, 1481)  # 0.25 C resolution
    best = None
    for tg in grid:
        x_g = np.minimum(T - tg, 0.0)
        x_r = np.maximum(T - tg, 0.0)
        if np.sum(T < tg) < 6 or np.sum(T > tg) < 5:
            continue
        A = np.column_stack([np.ones_like(T), x_g, x_r])
        coef, _, _, _ = np.linalg.lstsq(A, V, rcond=None)
        v0, s_g, s_r = float(coef[0]), float(coef[1]), float(coef[2])
        if s_g <= 0.0 or s_r <= s_g * 1.15:
            continue
        pred = A @ coef
        sse = float(np.sum((V - pred) ** 2))
        if best is None or sse < best["sse"]:
            ss_tot = float(np.sum((V - V.mean()) ** 2))
            best = {
                "tg_C": float(tg),
                "v0": v0,
                "slope_glass": s_g,
                "slope_rubber": s_r,
                "sse": sse,
                "r2": 1.0 - sse / max(1e-12, ss_tot),
                "pred": pred,
            }
    if best is None:
        raise RuntimeError("Failed to find valid physical bilinear Tg fit!")
    return best


def residual_bootstrap_tg_uncertainty(
    T: np.ndarray,
    V: np.ndarray,
    fit: dict[str, Any],
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Estimate bilinear breakpoint Tg uncertainty via DoF-corrected empirical residual bootstrap.

    Resamples the fitted residuals r_i = V_i - V_hat_i (scaled by sqrt(n / (n - 4)) for the 4 bilinear
    parameters: Tg, v0, s_g, s_r) around the fitted bilinear curve V_hat(T). This captures both
    within-plateau sampling noise and plateau-to-plateau / transition-curvature scatter without
    double-counting noise or requiring ad-hoc autocorrelation assumptions.
    """
    rng = np.random.default_rng(seed)
    n = len(V)
    dof_scale = float(np.sqrt(n / max(1, n - 4)))
    resid = (V - fit["pred"]) * dof_scale
    resid = resid - np.mean(resid)
    v_hat = fit["pred"]

    tgs = []
    for _ in range(n_boot):
        v_sim = v_hat + rng.choice(resid, size=n, replace=True)
        try:
            res = fit_continuous_bilinear_tg(T, v_sim)
            tgs.append(res["tg_C"])
        except Exception:
            pass
    arr = np.asarray(tgs, dtype=float)
    return {
        "mean_C": float(np.mean(arr)),
        "sd_C": float(np.std(arr, ddof=1)),
        "p16_C": float(np.percentile(arr, 16)),
        "p84_C": float(np.percentile(arr, 84)),
        "n_valid": int(len(arr)),
    }


def block_se_tg_uncertainty(
    T: np.ndarray,
    V: np.ndarray,
    V_sd: np.ndarray,
    s5_dir: str,
    t_set_k: np.ndarray,
    n_blocks: int = 6,
    n_boot: int = 500,
    seed: int = 2026,
) -> float:
    """Compute complementary within-plateau Block-SE Monte Carlo Tg uncertainty (6 equal time blocks)."""
    se_list = []
    for idx, tk in enumerate(t_set_k):
        p = os.path.join(s5_dir, f"sample_T{int(tk):04d}K.dat")
        if os.path.exists(p):
            arr = np.loadtxt(p, comments="#")
            x = arr[:, 4]
            blk_len = len(x) // n_blocks
            if blk_len >= 5:
                blocks = [float(np.mean(x[b * blk_len : (b + 1) * blk_len])) for b in range(n_blocks)]
                se_list.append(float(np.std(blocks, ddof=1) / np.sqrt(n_blocks)))
                continue
        # Fallback if raw plateau files are not present locally (241 frames / ~6-frame autocorr)
        se_list.append(float(V_sd[idx] / np.sqrt(40.0)))

    se_arr = np.asarray(se_list, dtype=float)
    rng = np.random.default_rng(seed)
    tgs = []
    for _ in range(n_boot):
        v_sim = V + rng.normal(0.0, se_arr)
        try:
            res = fit_continuous_bilinear_tg(T, v_sim)
            tgs.append(res["tg_C"])
        except Exception:
            pass
    return float(np.std(tgs, ddof=1)) if tgs else float("nan")


def plot_step5_final_box_300k(
    cand_key: str,
    cfg: dict[str, Any],
    coords: np.ndarray,
    mol_ids: np.ndarray,
    bounds: tuple[float, float],
    rho_300k: float,
    out_png: str,
) -> None:
    """Take HD Snapshot #5: Final Dense Glassy Amorphous Box at 300 K (27 °C)."""
    lo, hi = bounds
    L = hi - lo
    cmap = plt.get_cmap("tab20")
    n_chains = int(mol_ids.max())

    fig = plt.figure(figsize=(16.0, 6.6), dpi=240)
    fig.patch.set_facecolor("white")

    ax1 = fig.add_subplot(121, projection="3d")
    for c in range(1, n_chains + 1):
        m = mol_ids == c
        ax1.scatter(coords[m, 0], coords[m, 1], coords[m, 2], s=8, alpha=0.84, color=cmap((c - 1) % 20), edgecolors="none")
    edges = [
        ([lo, hi], [lo, lo], [lo, lo]), ([lo, hi], [hi, hi], [lo, lo]), ([lo, hi], [lo, lo], [hi, hi]), ([lo, hi], [hi, hi], [hi, hi]),
        ([lo, lo], [lo, hi], [lo, lo]), ([hi, hi], [lo, hi], [lo, lo]), ([lo, lo], [lo, hi], [hi, hi]), ([hi, hi], [lo, hi], [hi, hi]),
        ([lo, lo], [lo, lo], [lo, hi]), ([hi, hi], [lo, lo], [lo, hi]), ([lo, lo], [hi, hi], [lo, hi]), ([hi, hi], [hi, hi], [lo, hi]),
    ]
    for ex, ey, ez in edges:
        ax1.plot(ex, ey, ez, color="#0F172A", lw=1.4)
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_zlim(lo, hi)
    ax1.view_init(elev=22, azim=36)
    ax1.set_xlabel("X (Å)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Y (Å)", fontsize=10, fontweight="bold")
    ax1.set_zlabel("Z (Å)", fontsize=10, fontweight="bold")
    ax1.set_title(f"(a) 3D Glassy Polyimide Box at 300 K ({len(coords):,} Atoms)", fontsize=12, fontweight="bold", pad=8)

    ax2 = fig.add_subplot(122)
    for c in range(1, n_chains + 1):
        m = mol_ids == c
        ax2.scatter(coords[m, 0], coords[m, 1], s=11, alpha=0.84, color=cmap((c - 1) % 20))
    ax2.add_patch(plt.Rectangle((lo, lo), L, L, fill=False, edgecolor="#0F172A", lw=1.8))
    ax2.set_xlim(lo - 1.5, hi + 1.5)
    ax2.set_ylim(lo - 1.5, hi + 1.5)
    ax2.set_aspect("equal", "box")
    ax2.set_xlabel("X (Å)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Y (Å)", fontsize=10.5, fontweight="bold")
    ax2.set_title(f"(b) XY Cross-Section  |  L = {L:.2f} Å  |  ρ(300 K) = {rho_300k:.3f} g/cm³", fontsize=11.5, fontweight="bold")
    ax2.grid(alpha=0.2)

    fig.suptitle(
        f"Stage 17 MD Pipeline — Step 5 Snapshot: Final Cooled Amorphous Cell at 300 K ({cand_key}: {cfg['short_name']})",
        fontsize=14, fontweight="bold", y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_step6_tg_curve(
    cand_key: str,
    cfg: dict[str, Any],
    vt_df: pd.DataFrame,
    fit: dict[str, Any],
    tg_boot_sd: float,
    out_png: str,
) -> None:
    """Take HD Snapshot #6: Specific Volume vs Temperature (v-T) Bilinear Tg Extraction & ML Comparison."""
    T = vt_df["T_actual_C"].to_numpy()
    V = vt_df["SpecVol_Mean_cm3_g"].to_numpy()
    V_sd = vt_df["SpecVol_SD_cm3_g"].to_numpy()
    rho = vt_df["Density_Mean_g_cm3"].to_numpy()
    rho_sd = vt_df["Density_SD_g_cm3"].to_numpy()

    tg = fit["tg_C"]
    v0 = fit["v0"]
    sg = fit["slope_glass"]
    sr = fit["slope_rubber"]
    alpha_g = (sg / v0) * 1e4  # 10^-4 /K
    alpha_r = (sr / v0) * 1e4

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=240)
    fig.patch.set_facecolor("white")

    # Panel (a): Specific Volume vs Temperature (Tao et al. Fig. 8a style!)
    ax = axes[0]
    ax.errorbar(T, V, yerr=V_sd, fmt="o", markersize=5.2, color="#0F172A", ecolor="#64748B", elinewidth=1.0, capsize=2.2, label="MD NPT Plateaus (Mean ± Frame SD)", zorder=4)

    t_low = np.linspace(T.min() - 10, tg + 60, 100)
    t_hi = np.linspace(tg - 60, T.max() + 10, 100)
    ax.plot(t_low, v0 + sg * (t_low - tg), "-", color="#1D4ED8", lw=2.4, label=f"Glassy Fit (α_g = {alpha_g:.2f}×10⁻⁴ K⁻¹)", zorder=5)
    ax.plot(t_hi, v0 + sr * (t_hi - tg), "-", color="#DC2626", lw=2.4, label=f"Rubbery Fit (α_r = {alpha_r:.2f}×10⁻⁴ K⁻¹)", zorder=5)

    ax.axvline(tg, color="#0F766E", ls="--", lw=2.0, zorder=3)
    ax.axvspan(tg - tg_boot_sd, tg + tg_boot_sd, color="#0F766E", alpha=0.16, zorder=2, label=f"MD $T_g$ = {tg:.1f} ± {tg_boot_sd:.1f} °C (Boot 1σ)")
    ax.axvline(cfg["ml_pred_tg_C"], color="#B45309", ls=":", lw=2.0, zorder=3, label=f"v5 Pure-FFNN ML = {cfg['ml_pred_tg_C']:.1f} ± {cfg['ml_pred_sd_C']:.1f} °C")
    ax.scatter([tg], [v0], s=140, color="#0F766E", edgecolors="black", linewidths=1.2, zorder=6)

    ax.set_xlabel("Temperature (°C)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Specific Volume $v = 1/\\rho$ (cm³/g)", fontsize=11.5, fontweight="bold")
    ax.set_title(f"(a) Specific Volume vs. Temperature  (Bilinear $R^2$ = {fit['r2']:.4f})", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8.6, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel (b): Density vs Temperature + Quantitative ML vs MD Validation Box
    ax2 = axes[1]
    ax2.errorbar(T, rho, yerr=rho_sd, fmt="s-", markersize=4.5, lw=1.3, color="#0D9488", ecolor="#64748B", capsize=2.0, label="MD Bulk Density ρ(T) (± Frame SD)")
    ax2.axvline(tg, color="#0F766E", ls="--", lw=1.8, zorder=3)
    ax2.axvspan(tg - tg_boot_sd, tg + tg_boot_sd, color="#0F766E", alpha=0.14, zorder=2, label=f"MD $T_g$ = {tg:.1f} ± {tg_boot_sd:.1f} °C")
    ax2.axvline(cfg["ml_pred_tg_C"], color="#B45309", ls=":", lw=1.8, label=f"v5 FFNN ML = {cfg['ml_pred_tg_C']:.1f} °C")
    ax2.set_xlabel("Temperature (°C)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Bulk Density ρ (g/cm³)", fontsize=11.5, fontweight="bold")
    ax2.set_title("(b) Density–Temperature Curve & ML vs. MD Audit", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=8.8, frameon=True, loc="upper right")
    ax2.grid(alpha=0.25)

    rho_300 = float(vt_df.loc[vt_df["T_set_K"] == 300, "Density_Mean_g_cm3"].iloc[0])
    diff_c = tg - cfg["ml_pred_tg_C"]
    rel_pct = 100.0 * diff_c / max(1.0, tg)
    summary_box = (
        f"Validation Summary ({cand_key})\n"
        f"──────────────────────────────────\n"
        f"v5 45-FFNN Pred:  {cfg['ml_pred_tg_C']:.2f} ± {cfg['ml_pred_sd_C']:.2f} °C\n"
        f"GAFF2 MD Sim:     {tg:.2f} ± {tg_boot_sd:.2f} °C\n"
        f"Difference:       {diff_c:+.2f} °C ({rel_pct:+.1f}%)\n"
        f"300 K Density:    {rho_300:.3f} g/cm³\n"
        f"Bilinear Fit R²:  {fit['r2']:.4f}"
    )
    ax2.text(
        0.04, 0.06, summary_box,
        transform=ax2.transAxes, va="bottom", ha="left", fontsize=9.8, family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#0F766E", linewidth=1.4, alpha=0.95),
    )

    fig.suptitle(
        f"Stage 17 MD Validation — Step 6 Tg Extraction: {cand_key} ({cfg['short_name']})",
        fontsize=13.8, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="Novel_PI_2", choices=list(CANDIDATES.keys()))
    args = ap.parse_args()

    cfg = CANDIDATES[args.candidate]
    out_dir = get_candidate_dir(args.candidate)
    s5_dir = os.path.join(out_dir, "step5_cooling")
    vt_df = pd.read_csv(os.path.join(s5_dir, "cooling_vt_data.csv")).sort_values("T_actual_C").reset_index(drop=True)

    T = vt_df["T_actual_C"].to_numpy()
    V = vt_df["SpecVol_Mean_cm3_g"].to_numpy()
    V_sd = vt_df["SpecVol_SD_cm3_g"].to_numpy()
    T_set_K = vt_df["T_set_K"].to_numpy()

    fit = fit_continuous_bilinear_tg(T, V)
    boot_stats = residual_bootstrap_tg_uncertainty(T, V, fit, n_boot=1000)
    tg_boot_sd = boot_stats["sd_C"]
    tg_block_se_sd = block_se_tg_uncertainty(T, V, V_sd, s5_dir, T_set_K, n_blocks=6, n_boot=500)
    rho_300 = float(vt_df.loc[vt_df["T_set_K"] == 300, "Density_Mean_g_cm3"].iloc[0])

    # Snapshot #5: Final 300 K glassy amorphous cell (only if trajectory snapshot is present)
    snap300_path = os.path.join(s5_dir, "snap_300K.lammpstrj")
    p_box300 = os.path.join(out_dir, "fig_step5_final_box_300K.png")
    if os.path.exists(snap300_path):
        coords300, mol_ids300, bounds300 = read_lammpstrj_single(snap300_path)
        plot_step5_final_box_300k(args.candidate, cfg, coords300, mol_ids300, bounds300, rho_300, p_box300)

    # Snapshot #6: Specific volume vs temperature Tg curve
    p_tg = os.path.join(out_dir, "fig_step6_tg_cooling_curve.png")
    plot_step6_tg_curve(args.candidate, cfg, vt_df, fit, tg_boot_sd, p_tg)

    result = {
        "candidate": args.candidate,
        "short_name": cfg["short_name"],
        "ml_pred_tg_C": cfg["ml_pred_tg_C"],
        "ml_pred_sd_C": cfg["ml_pred_sd_C"],
        "md_tg_C": round(fit["tg_C"], 2),
        "md_tg_boot_sd_C": round(tg_boot_sd, 2),
        "md_tg_boot_ci68_C": [round(boot_stats["p16_C"], 2), round(boot_stats["p84_C"], 2)],
        "md_tg_block_se_sd_C": round(tg_block_se_sd, 2),
        "uncertainty_method": "dof_corrected_residual_bootstrap_1000",
        "diff_md_minus_ml_C": round(fit["tg_C"] - cfg["ml_pred_tg_C"], 2),
        "rel_diff_pct": round(100.0 * (fit["tg_C"] - cfg["ml_pred_tg_C"]) / fit["tg_C"], 2),
        "density_300K_g_cm3": round(rho_300, 4),
        "bilinear_fit_r2": round(fit["r2"], 5),
        "alpha_glass_1e4_per_K": round((fit["slope_glass"] / fit["v0"]) * 1e4, 4),
        "alpha_rubber_1e4_per_K": round((fit["slope_rubber"] / fit["v0"]) * 1e4, 4),
    }
    with open(os.path.join(out_dir, "step6_tg_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"[Step 6 DONE] {args.candidate} | MD Tg = {result['md_tg_C']:.2f} ± {result['md_tg_boot_sd_C']:.2f} °C "
        f"(Block-SE ±{result['md_tg_block_se_sd_C']:.2f} °C) "
        f"| v5 FFNN ML = {cfg['ml_pred_tg_C']:.2f} °C (diff {result['diff_md_minus_ml_C']:+.2f} °C, {result['rel_diff_pct']:+.1f}%) "
        f"| 300 K Density = {rho_300:.3f} g/cm³"
    )


if __name__ == "__main__":
    main()
