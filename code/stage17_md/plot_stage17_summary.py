#!/usr/bin/env python3
"""Stage 17 — Combined 3-Candidate All-Atom MD vs. Pure-FFNN ML Validation Summary Figure."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates_config import CANDIDATES, STAGE17_ROOT  # noqa: E402


def main() -> None:
    keys = ["Novel_PI_1", "Novel_PI_2", "Novel_PI_3"]
    labels = [
        "Novel_PI_1\n(2,3,6,7-NTDA +\np-Quaterphenyl)",
        "Novel_PI_2\n(1,2,5,6-NTDA +\n2,7-DAN)",
        "Novel_PI_3\n(Fluorenone_DA +\np-Terphenyl)",
    ]
    colors = ["#2563EB", "#0F766E", "#DC2626"]

    results = []
    vt_dfs = {}
    for k in keys:
        cdir = os.path.join(STAGE17_ROOT, k)
        with open(os.path.join(cdir, "step6_tg_result.json"), "r", encoding="utf-8") as f:
            results.append(json.load(f))
        vt_dfs[k] = pd.read_csv(os.path.join(cdir, "step5_cooling", "cooling_vt_data.csv")).sort_values("T_actual_C")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.9), dpi=260)
    fig.patch.set_facecolor("white")

    # -------------------------------------------------------------------------
    # Panel (a): Grouped Bar Comparison — v5 Pure-FFNN ML vs. GAFF2 MD Tg
    # -------------------------------------------------------------------------
    ax = axes[0]
    x = np.arange(len(keys))
    w = 0.34
    ml_tg = [r["ml_pred_tg_C"] for r in results]
    ml_sd = [r["ml_pred_sd_C"] for r in results]
    md_tg = [r["md_tg_C"] for r in results]
    md_sd = [r["md_tg_boot_sd_C"] for r in results]

    b1 = ax.bar(x - w / 2, ml_tg, w, yerr=ml_sd, capsize=4, color="#D97706", alpha=0.88, edgecolor="#78350F", lw=1.1, label="v5 Pure-FFNN ML (45-Ensemble ± SD)")
    b2 = ax.bar(x + w / 2, md_tg, w, yerr=md_sd, capsize=4, color="#0F766E", alpha=0.88, edgecolor="#134E4A", lw=1.1, label="GAFF2 All-Atom MD (Boot 1σ)")

    for i, r in enumerate(results):
        ax.text(x[i] - w / 2, ml_tg[i] + ml_sd[i] + 5, f"{ml_tg[i]:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#92400E")
        ax.text(x[i] + w / 2, md_tg[i] + md_sd[i] + 5, f"{md_tg[i]:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F766E")
        ax.text(
            x[i], 362,
            f"Δ = {r['diff_md_minus_ml_C']:+.1f} °C\n({r['rel_diff_pct']:+.1f}%)",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylim(350, 545)
    ax.set_ylabel("Glass Transition Temperature $T_g$ (°C)", fontsize=11, fontweight="bold")
    ax.set_title("(a) ML Prediction vs. All-Atom MD $T_g$", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel (b): Normalized Specific Volume Cooling Curves v(T)/v(300 K)
    # -------------------------------------------------------------------------
    ax2 = axes[1]
    for k, r, col in zip(keys, results, colors):
        df = vt_dfs[k]
        T = df["T_actual_C"].to_numpy()
        V = df["SpecVol_Mean_cm3_g"].to_numpy()
        v300 = float(df.loc[df["T_set_K"] == 300, "SpecVol_Mean_cm3_g"].iloc[0])
        vn = V / v300
        ax2.plot(T, vn, "o-", ms=3.8, lw=1.5, color=col, alpha=0.9, label=f"{k} ($T_g$={r['md_tg_C']:.1f} °C, $R^2$={r['bilinear_fit_r2']:.4f})")
        # Mark Tg on normalized curve
        vn_tg = float(np.interp(r["md_tg_C"], T, vn))
        ax2.scatter([r["md_tg_C"]], [vn_tg], s=110, color=col, edgecolors="black", linewidths=1.2, zorder=6)
        ax2.axvline(r["md_tg_C"], color=col, ls="--", lw=1.1, alpha=0.55)

    ax2.set_xlabel("Temperature (°C)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Normalized Specific Volume $v(T) / v(300\\ \\mathrm{K})$", fontsize=11, fontweight="bold")
    ax2.set_title("(b) Stepwise NPT Cooling Curves (1000 → 200 K)", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=8.4, frameon=True, loc="upper left")
    ax2.grid(alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel (c): Thermal Expansion Jump (alpha_g vs alpha_r) & Error Benchmark
    # -------------------------------------------------------------------------
    ax3 = axes[2]
    ag = [r["alpha_glass_1e4_per_K"] for r in results]
    ar = [r["alpha_rubber_1e4_per_K"] for r in results]
    ax3.bar(x - w / 2, ag, w, color="#3B82F6", alpha=0.88, edgecolor="#1E3A8A", lw=1.1, label=r"Glassy $\alpha_g$ ($10^{-4}\ \mathrm{K}^{-1}$)")
    ax3.bar(x + w / 2, ar, w, color="#EF4444", alpha=0.88, edgecolor="#7F1D1D", lw=1.1, label=r"Rubbery $\alpha_r$ ($10^{-4}\ \mathrm{K}^{-1}$)")

    for i, r in enumerate(results):
        ratio = ar[i] / ag[i]
        ax3.text(x[i] - w / 2, ag[i] + 0.08, f"{ag[i]:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E40AF")
        ax3.text(x[i] + w / 2, ar[i] + 0.08, f"{ar[i]:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#991B1B")
        ax3.text(
            x[i], max(ag[i], ar[i]) + 0.45,
            f"ρ(300K)={r['density_300K_g_cm3']:.3f}\nα_r/α_g = {ratio:.2f}×",
            ha="center", va="bottom", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.85),
        )

    mape = float(np.mean([abs(r["rel_diff_pct"]) for r in results]))
    mae = float(np.mean([abs(r["diff_md_minus_ml_C"]) for r in results]))
    ax3.text(
        0.50, 0.96,
        f"3-PI Mean |ΔTg| = {mae:.1f} °C  |  MAPE = {mape:.2f}%\n(CEJ 2023 Table 2 Benchmark: 6.1% – 11.1%)",
        transform=ax3.transAxes, ha="center", va="top", fontsize=8.6, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#0F766E", lw=1.2),
    )

    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{k}\n({CANDIDATES[k]['dp']}×{CANDIDATES[k]['n_chains']} ch)" for k in keys], fontsize=8.8, fontweight="bold")
    ax3.set_ylim(0, 7.5)
    ax3.set_ylabel(r"Volumetric Thermal Expansion $\alpha$ ($10^{-4}\ \mathrm{K}^{-1}$)", fontsize=11, fontweight="bold")
    ax3.set_title("(c) Glassy–Rubbery Expansion Jump & 300 K Density", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=8.3, frameon=True, loc="upper center", bbox_to_anchor=(0.50, 0.86), ncol=2)
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Stage 17 All-Atom LAMMPS MD Validation (GAFF2 + AM1-BCC, ~20,000 Atoms) vs. v5 Pure-FFNN Screening",
        fontsize=14.2, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out_png = os.path.join(STAGE17_ROOT, "fig_stage17_3pi_md_vs_ml_summary.png")
    fig.savefig(out_png, dpi=260, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[Stage 17 Summary DONE] Saved: {out_png} | MAE={mae:.2f} C | MAPE={mape:.2f}%")


if __name__ == "__main__":
    main()
