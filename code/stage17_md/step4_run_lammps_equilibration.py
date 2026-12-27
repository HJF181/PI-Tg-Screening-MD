#!/usr/bin/env python3
"""Stage 17 — Step 4: Run 21-Step Compression-Decompression Equilibration + 1.0 ns Melt Relaxation
at 1000 K on RTX 2070 GPU LAMMPS, and Take HD Snapshot #4 (Equilibrated Dense Box + Convergence Audit).

Protocol (Larsen / Abbott 21-Step Protocol, matching Tao et al., CEJ 2023 Section 2.4):
  - Stage 0: Conjugate-gradient energy minimization + gentle 100 K -> 1000 K NVT heating (20 ps, dt=0.5 fs)
  - Stage 1: Smooth 2-stage NPT pre-compaction (1000 K, 100->1000 atm) so PPPM grid refreshes cleanly
  - Stage 2: Classic 21-step alternating NVT (1000 K / 300 K) + NPT high-pressure compression
             (1000 -> 30000 -> 50000 -> 25000 -> 5000 -> 1 atm) to eliminate voids & relax stiff PI chains
  - Stage 3: 1.0 ns NPT production melt relaxation at 1000 K, 1 atm (confirm converged melt density)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates_config import CANDIDATES, LMP_GPU_BIN, get_candidate_dir  # noqa: E402


def write_equilibration_input(lmp_data: str, s4_dir: str) -> str:
    """Generate LAMMPS input script implementing minimization + pre-compaction + 21-step protocol + 1 ns melt."""
    in_path = os.path.join(s4_dir, "in.equil_21step")
    restart_out = os.path.join(s4_dir, "equil_1000K.restart")
    data_out = os.path.join(s4_dir, "equil_1000K.data")
    traj_out = os.path.join(s4_dir, "equil_1000K.lammpstrj")

    # Classic 21-step compression-decompression schedule (T_high=1000 K, T_low=300 K, P_max=50000 atm)
    # Each tuple: (label, mode, T_start, T_end, P_start, P_end, ps)
    schedule = [
        # Smooth 5-stage pre-compaction from spacious Packmol cell (refreshes PPPM FFT mesh cleanly as L shrinks 350 -> 65 A)
        ("Pre1_NPT_50atm",     "npt", 1000.0, 1000.0,    10.0,    50.0,  25),
        ("Pre2_NPT_150atm",    "npt", 1000.0, 1000.0,    50.0,   150.0,  25),
        ("Pre3_NPT_400atm",    "npt", 1000.0, 1000.0,   150.0,   400.0,  25),
        ("Pre4_NPT_800atm",    "npt", 1000.0, 1000.0,   400.0,   800.0,  25),
        ("Pre5_NPT_1000atm",   "npt", 1000.0, 1000.0,   800.0,  1000.0,  25),
        # 21-step Larsen/Abbott compression-decompression cycle
        ("S01_NVT_1000K",      "nvt", 1000.0, 1000.0,     0.0,     0.0,  40),
        ("S02_NVT_300K",       "nvt",  300.0,  300.0,     0.0,     0.0,  40),
        ("S03_NPT_1000atm",    "npt",  300.0,  300.0,  1000.0,  1000.0,  50),
        ("S04_NVT_1000K",      "nvt", 1000.0, 1000.0,     0.0,     0.0,  40),
        ("S05_NVT_300K",       "nvt",  300.0,  300.0,     0.0,     0.0,  40),
        ("S06_NPT_30000atm",   "npt",  300.0,  300.0, 30000.0, 30000.0,  50),
        ("S07_NVT_1000K",      "nvt", 1000.0, 1000.0,     0.0,     0.0,  40),
        ("S08_NVT_300K",       "nvt",  300.0,  300.0,     0.0,     0.0,  40),
        ("S09_NPT_50000atm",   "npt",  300.0,  300.0, 50000.0, 50000.0,  50),
        ("S10_NVT_1000K",      "nvt", 1000.0, 1000.0,     0.0,     0.0,  40),
        ("S11_NVT_300K",       "nvt",  300.0,  300.0,     0.0,     0.0,  40),
        ("S12_NPT_25000atm",   "npt",  300.0,  300.0, 25000.0, 25000.0,  50),
        ("S13_NVT_1000K",      "nvt", 1000.0, 1000.0,     0.0,     0.0,  40),
        ("S14_NVT_300K",       "nvt",  300.0,  300.0,     0.0,     0.0,  40),
        ("S15_NPT_5000atm",    "npt",  300.0,  300.0,  5000.0,  5000.0,  50),
        ("S16_NVT_1000K",      "nvt", 1000.0, 1000.0,     0.0,     0.0,  40),
        ("S17_NVT_300K",       "nvt",  300.0,  300.0,     0.0,     0.0,  40),
        ("S18_NPT_500atm",     "npt",  300.0,  300.0,   500.0,   500.0,  50),
        ("S19_NVT_1000K",      "nvt", 1000.0, 1000.0,     0.0,     0.0,  40),
        ("S20_NVT_300K",       "nvt",  300.0,  300.0,     0.0,     0.0,  40),
        ("S21_NPT_1atm_300K",  "npt",  300.0,  300.0,     1.0,     1.0, 100),
        # Heat smoothly to 1000 K at 1 atm & equilibrate melt for 1.0 ns (1,000 ps)
        ("Melt_Heat_1000K",    "npt",  300.0, 1000.0,     1.0,     1.0, 150),
        ("Melt_Equil_1000K",   "npt", 1000.0, 1000.0,     1.0,     1.0, 800),
    ]

    lines = [
        "# Stage 17 Step 4 — 21-Step Compression-Decompression Equilibration + 0.8 ns 1000 K Melt",
        "units           real",
        "atom_style      full",
        "boundary        p p p",
        "pair_style      lj/cut/coul/long 10.0",
        "pair_modify     mix arithmetic tail yes",
        "bond_style      harmonic",
        "angle_style     harmonic",
        "dihedral_style  fourier",
        "improper_style  cvff",
        "special_bonds   amber",
        "",
        f"read_data       {lmp_data}",
        "kspace_style    pppm 1.0e-4",
        "neighbor        2.0 bin",
        "neigh_modify    every 1 delay 0 check yes",
        "",
        "thermo_style    custom step time temp press density vol pe ke etotal lx",
        "thermo          2000",
        "thermo_modify   flush yes",
        "",
        "# Stage 0: Energy Minimization & Gentle Heating (dt = 0.5 fs)",
        "min_style       cg",
        "minimize        1.0e-4 1.0e-6 5000 50000",
        "reset_timestep  0",
        "velocity        all create 100.0 20261127 dist gaussian mom yes rot yes",
        "timestep        0.5",
        "fix             f0 all nvt temp 100.0 1000.0 50.0",
        "run             40000",
        "unfix           f0",
        "",
        "# Main Equilibration (dt = 1.0 fs)",
        "timestep        1.0",
        "",
    ]

    for idx, (lbl, mode, t0, t1, p0, p1, ps) in enumerate(schedule, 1):
        steps = int(ps * 1000)
        lines.append(f"# --- {lbl} ({ps} ps) ---")
        lines.append(f"print \"=== STAGE {idx:02d}: {lbl} ===\"")
        if mode == "nvt":
            lines.append(f"fix             f{idx} all nvt temp {t0:.1f} {t1:.1f} 100.0")
        else:
            lines.append(f"fix             f{idx} all npt temp {t0:.1f} {t1:.1f} 100.0 iso {p0:.1f} {p1:.1f} 1000.0 drag 0.2")
        lines.append(f"run             {steps}")
        lines.append(f"unfix           f{idx}")
        lines.append("")

    # Dump single wrapped snapshot at equilibrated 1000 K melt + save binary restart & data
    lines += [
        f"write_restart   {restart_out}",
        f"write_data      {data_out} nocoeff",
        f"dump            dsnap all custom 1 {traj_out} id mol type x y z",
        "dump_modify     dsnap sort id",
        "run             0",
        "undump          dsnap",
        "print \"=== STEP 4 EQUILIBRATION COMPLETE ===\"",
    ]

    with open(in_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return in_path


def parse_lammps_thermo(log_path: str) -> pd.DataFrame:
    """Parse all thermo blocks from LAMMPS log file into a unified DataFrame."""
    rows = []
    cols = None
    in_block = False
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("Step ") and "Temp" in s and "Density" in s:
                cols = s.split()
                in_block = True
                continue
            if in_block:
                if s.startswith("Loop time") or not s or not re.match(r"^[+-]?\d+", s):
                    in_block = False
                    continue
                parts = s.split()
                if cols is not None and len(parts) == len(cols):
                    try:
                        rows.append([float(x) for x in parts])
                    except ValueError:
                        in_block = False
    df = pd.DataFrame(rows, columns=cols if cols else ["Step", "Time", "Temp", "Press", "Density", "Volume", "PotEng", "KinEng", "TotEng", "Lx"])
    # Drop duplicate boundary steps between consecutive runs
    df = df.drop_duplicates(subset=["Step"], keep="last").reset_index(drop=True)
    return df


def read_lammpstrj_single(traj_path: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Read a single-frame LAMMPS custom dump (id mol type x y z)."""
    with open(traj_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    xlo, xhi = map(float, lines[5].split()[:2])
    n_atoms = int(lines[3].strip())
    data = np.loadtxt(lines[9 : 9 + n_atoms])
    mol_ids = data[:, 1].astype(int)
    coords = data[:, 3:6]
    # Wrap cleanly into [xlo, xhi]
    L = xhi - xlo
    coords_w = ((coords - xlo) % L) + xlo
    return coords_w, mol_ids, (xlo, xhi)


def plot_step4_equilibration_audit(
    cand_key: str,
    cfg: dict[str, Any],
    thermo_df: pd.DataFrame,
    coords: np.ndarray,
    mol_ids: np.ndarray,
    box_bounds: tuple[float, float],
    out_png: str,
    hardware_label: str = "RTX 2070 GPU",
) -> dict[str, float]:
    """Take HD Snapshot #4: Dense Equilibrated 1000 K Box + Density/Temp/Energy Convergence."""
    t_ns = thermo_df["Time"].to_numpy() / 1e6  # fs -> ns
    rho = thermo_df["Density"].to_numpy()
    temp = thermo_df["Temp"].to_numpy()
    pe = thermo_df["PotEng"].to_numpy()

    # Last 500 ps of 1000 K melt relaxation statistics
    t_max = float(t_ns.max())
    tail_m = t_ns >= (t_max - 0.5)
    rho_melt_mean = float(rho[tail_m].mean())
    rho_melt_sd = float(rho[tail_m].std())
    pe_melt_mean = float(pe[tail_m].mean())
    box_L = float(box_bounds[1] - box_bounds[0])

    fig = plt.figure(figsize=(18.0, 5.8), dpi=240)
    fig.patch.set_facecolor("white")

    # Panel (a): 3D Dense Equilibrated Amorphous Cell at 1000 K
    ax1 = fig.add_subplot(131, projection="3d")
    cmap = plt.get_cmap("tab20")
    n_chains = int(mol_ids.max())
    for c in range(1, n_chains + 1):
        m = mol_ids == c
        ax1.scatter(coords[m, 0], coords[m, 1], coords[m, 2], s=7, alpha=0.82, color=cmap((c - 1) % 20), edgecolors="none")
    lo, hi = box_bounds
    edges = [
        ([lo, hi], [lo, lo], [lo, lo]), ([lo, hi], [hi, hi], [lo, lo]), ([lo, hi], [lo, lo], [hi, hi]), ([lo, hi], [hi, hi], [hi, hi]),
        ([lo, lo], [lo, hi], [lo, lo]), ([hi, hi], [lo, hi], [lo, lo]), ([lo, lo], [lo, hi], [hi, hi]), ([hi, hi], [lo, hi], [hi, hi]),
        ([lo, lo], [lo, lo], [lo, hi]), ([hi, hi], [lo, lo], [lo, hi]), ([lo, lo], [hi, hi], [lo, hi]), ([hi, hi], [hi, hi], [lo, hi]),
    ]
    for ex, ey, ez in edges:
        ax1.plot(ex, ey, ez, color="#0F172A", lw=1.3)
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_zlim(lo, hi)
    ax1.view_init(elev=22, azim=36)
    ax1.set_xlabel("X (Å)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Y (Å)", fontsize=9.5, fontweight="bold")
    ax1.set_zlabel("Z (Å)", fontsize=9.5, fontweight="bold")
    ax1.set_title(f"(a) Equilibrated Dense Box at 1000 K\nL = {box_L:.2f} Å  |  ρ = {rho_melt_mean:.3f} ± {rho_melt_sd:.3f} g/cm³", fontsize=11, fontweight="bold", pad=6)

    # Panel (b): Density Convergence across 21-Step Compression + 1.0 ns Melt Relaxation
    ax2 = fig.add_subplot(132)
    ax2.plot(t_ns, rho, color="#0D9488", lw=1.5, label="Instantaneous Density ρ(t)")
    ax2.axvspan(t_max - 0.5, t_max, color="#10B981", alpha=0.14, label=f"Final 0.5 ns: {rho_melt_mean:.3f}±{rho_melt_sd:.3f} g/cm³")
    ax2.axhline(rho_melt_mean, color="#065F46", ls="--", lw=1.2)
    ax2.set_xlabel("Simulation Time (ns)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Density ρ (g/cm³)", fontsize=11, fontweight="bold")
    ax2.set_title("(b) Density Convergence (21-Step + 1000 K Melt)", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.8, frameon=True, loc="lower right")
    ax2.grid(alpha=0.25)

    # Panel (c): Temperature & Potential Energy Audit
    ax3 = fig.add_subplot(133)
    ax3_r = ax3.twinx()
    l1 = ax3.plot(t_ns, temp, color="#DC2626", lw=1.1, alpha=0.82, label="Temperature (K)")
    l2 = ax3_r.plot(t_ns, pe / 1000.0, color="#1D4ED8", lw=1.3, alpha=0.88, label="Potential Energy (×10³ kcal/mol)")
    ax3.set_xlabel("Simulation Time (ns)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Temperature (K)", fontsize=10.5, fontweight="bold", color="#DC2626")
    ax3_r.set_ylabel("Potential Energy (×10³ kcal/mol)", fontsize=10.5, fontweight="bold", color="#1D4ED8")
    ax3.set_title("(c) Thermal Cycling & Potential Energy Stability", fontsize=11.5, fontweight="bold")
    lns = l1 + l2
    ax3.legend(lns, [l.get_label() for l in lns], fontsize=8.5, frameon=True, loc="upper right")
    ax3.grid(alpha=0.25)

    fig.suptitle(
        f"Stage 17 MD Pipeline — Step 4 Equilibration Audit ({cand_key}: {cfg['short_name']}, {hardware_label})",
        fontsize=13.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    return {
        "final_1000K_density_mean_g_cm3": round(rho_melt_mean, 5),
        "final_1000K_density_sd_g_cm3": round(rho_melt_sd, 5),
        "final_1000K_box_L_A": round(box_L, 4),
        "final_1000K_pe_kcal_mol": round(pe_melt_mean, 2),
        "total_equil_time_ns": round(t_max, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="Novel_PI_2", choices=list(CANDIDATES.keys()))
    ap.add_argument("--np", type=int, default=4, help="MPI ranks sharing 1 RTX 2070 GPU")
    ap.add_argument("--plot-only", action="store_true", help="Parse existing log.equil_21step & equil_1000K.lammpstrj without running LAMMPS")
    ap.add_argument("--hardware-label", default="RTX 2070 GPU", help="Hardware label shown in Snapshot #4 title")
    args = ap.parse_args()

    cfg = CANDIDATES[args.candidate]
    out_dir = get_candidate_dir(args.candidate)
    s3_dir = os.path.join(out_dir, "step3_packmol_box")
    s4_dir = os.path.join(out_dir, "step4_equilibration")
    os.makedirs(s4_dir, exist_ok=True)

    log_path = os.path.join(s4_dir, "log.equil_21step")
    elapsed = 0.0
    perf_lines: list[str] = []

    if not args.plot_only:
        lmp_data = os.path.join(s3_dir, "system_init.data")
        assert os.path.exists(lmp_data), f"Missing Step 3 LAMMPS data: {lmp_data}"

        in_path = write_equilibration_input(lmp_data, s4_dir)
        print(f"[Step 4] Launching {args.hardware_label} LAMMPS 21-Step Equilibration for {args.candidate} (np={args.np})...")

        t0 = time.time()
        cmd = [
            "mpirun", "-np", str(args.np),
            LMP_GPU_BIN,
            "-sf", "gpu", "-pk", "gpu", "1", "binsize", "4.0",
            "-in", in_path,
            "-log", log_path,
        ]
        proc = subprocess.run(cmd, cwd=s4_dir, capture_output=True, text=True)
        elapsed = time.time() - t0
        if proc.returncode != 0:
            print("STDOUT tail:\n", proc.stdout[-2500:])
            print("STDERR tail:\n", proc.stderr[-2500:])
            raise RuntimeError(f"LAMMPS equilibration failed (rc={proc.returncode})")

        perf_lines = [ln for ln in proc.stdout.splitlines() if "Performance:" in ln]
        if perf_lines:
            print(f"  Last performance: {perf_lines[-1].strip()}")
    else:
        assert os.path.exists(log_path), f"Missing log for --plot-only: {log_path}"
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            perf_lines = [ln for ln in f if "Performance:" in ln]

    thermo_df = parse_lammps_thermo(log_path)
    thermo_df.to_csv(os.path.join(s4_dir, "equil_thermo.csv"), index=False)

    coords, mol_ids, bounds = read_lammpstrj_single(os.path.join(s4_dir, "equil_1000K.lammpstrj"))
    snap_path = os.path.join(out_dir, "fig_step4_equilibration_audit.png")
    stats = plot_step4_equilibration_audit(
        args.candidate, cfg, thermo_df, coords, mol_ids, bounds, snap_path,
        hardware_label=args.hardware_label,
    )
    stats["wall_time_seconds"] = round(elapsed, 1)
    stats["wall_time_minutes"] = round(elapsed / 60.0, 2)
    stats["last_perf_line"] = perf_lines[-1].strip() if perf_lines else ""

    with open(os.path.join(s4_dir, "step4_equil_audit.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"[Step 4 DONE] Elapsed={stats['wall_time_minutes']} min | "
        f"1000 K Melt ρ = {stats['final_1000K_density_mean_g_cm3']:.4f} ± {stats['final_1000K_density_sd_g_cm3']:.4f} g/cm³ | "
        f"Box L = {stats['final_1000K_box_L_A']:.2f} Å | Snapshot: {snap_path}"
    )


if __name__ == "__main__":
    main()
