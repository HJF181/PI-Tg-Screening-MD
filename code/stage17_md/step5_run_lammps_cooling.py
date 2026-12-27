#!/usr/bin/env python3
"""Stage 17 — Step 5: Stepwise NPT Cooling Simulation (1000 K -> 200 K, ΔT = 25 K) on RTX 2070 GPU.

Protocol (matching Tao et al., CEJ 2023 Fig. 8):
  - Starts directly from equilibrated 1000 K melt (`step4_equilibration/equil_1000K.restart`).
  - 33 temperature plateaus: 1000, 975, 950, ..., 225, 200 K (726.85 °C -> -73.15 °C).
  - Each plateau: 100 ps NPT equilibration + 150 ps NPT sampling (250 ps / 25 K = 100 K/ns cooling rate,
    total 8.25 ns, P = 1 atm, dt = 1.0 fs).
  - Samples density ρ(T), specific volume v(T) = 1/ρ(T), and potential energy every 0.5 ps during the
    150 ps production window of every plateau -> clean `cooling_vt_data.csv`.
  - Dumps dense room-temperature snapshot at 300 K (`snap_300K.lammpstrj`) & final 200 K state.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates_config import CANDIDATES, LMP_GPU_BIN, get_candidate_dir  # noqa: E402


def write_cooling_input(
    restart_in: str,
    s5_dir: str,
    t_start: int = 1000,
    t_end: int = 200,
    dt_step: int = 25,
    equil_ps: int = 100,
    prod_ps: int = 150,
) -> tuple[str, list[int]]:
    in_path = os.path.join(s5_dir, "in.cooling_npt")
    temps = list(range(t_start, t_end - 1, -dt_step))
    equil_steps = equil_ps * 1000
    prod_steps = prod_ps * 1000

    lines = [
        f"# Stage 17 Step 5 — Stepwise NPT Cooling ({t_start} K -> {t_end} K, dT={dt_step} K, {equil_ps}+{prod_ps} ps/step)",
        f"read_restart    {restart_in}",
        "pair_style      lj/cut/coul/long 10.0",
        "pair_modify     mix arithmetic tail yes",
        "kspace_style    pppm 1.0e-4",
        "special_bonds   amber",
        "neighbor        2.0 bin",
        "neigh_modify    every 1 delay 0 check yes",
        "timestep        1.0",
        "",
        "thermo_style    custom step time temp press density vol pe etotal lx",
        "thermo          5000",
        "thermo_modify   flush yes",
        "",
        "variable        myT equal temp",
        "variable        myP equal press",
        "variable        myRho equal density",
        "variable        myVsp equal 1.0/density",
        "variable        myPE equal pe",
        "variable        myLx equal lx",
        "",
    ]

    for i, T in enumerate(temps):
        T_prev = temps[i - 1] if i > 0 else T
        sample_file = os.path.join(s5_dir, f"sample_T{T:04d}K.dat")
        lines.append(f"# === Plateau {i+1:02d}/{len(temps)}: T = {T} K ({T - 273.15:.2f} C) ===")
        lines.append(f"print \"=== COOLING PLATEAU T = {T} K ===\"")
        # Equilibration phase (ramp from T_prev -> T over first 20 ps if i > 0, then hold at T)
        if i > 0:
            lines.append(f"fix             fc_ramp all npt temp {T_prev:.1f} {T:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2")
            lines.append("run             20000")
            lines.append("unfix           fc_ramp")
            rem_eq = max(10000, equil_steps - 20000)
        else:
            rem_eq = equil_steps
        lines.append(f"fix             fc_eq all npt temp {T:.1f} {T:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2")
        lines.append(f"run             {rem_eq}")
        # Production sampling phase: sample instantaneous T, P, rho, v_sp, PE, Lx every 500 fs (300 frames/plateau)
        lines.append(
            f"fix             fsamp all ave/time 1 1 500 v_myT v_myP v_myRho v_myVsp v_myPE v_myLx "
            f"file {sample_file}"
        )
        lines.append(f"run             {prod_steps}")
        lines.append("unfix           fsamp")
        lines.append("unfix           fc_eq")

        # Save room-temperature 300 K snapshot & restart cleanly
        if T == 300:
            snap300 = os.path.join(s5_dir, "snap_300K.lammpstrj")
            lines += [
                f"write_restart   {os.path.join(s5_dir, 'cooled_300K.restart')}",
                f"dump            d300 all custom 1 {snap300} id mol type x y z",
                "dump_modify     d300 sort id",
                "run             0",
                "undump          d300",
            ]
        lines.append("")

    lines += [
        f"write_restart   {os.path.join(s5_dir, f'cooled_{t_end}K.restart')}",
        f"write_data      {os.path.join(s5_dir, f'cooled_{t_end}K.data')} nocoeff",
        "print \"=== STEP 5 COOLING COMPLETE ===\"",
    ]

    with open(in_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return in_path, temps


def aggregate_cooling_samples(s5_dir: str, temps: list[int]) -> pd.DataFrame:
    rows = []
    for T in temps:
        p = os.path.join(s5_dir, f"sample_T{T:04d}K.dat")
        arr = np.loadtxt(p, comments="#")
        # Columns: Step, T, P, Rho, Vsp, PE, Lx
        t_mean = float(arr[:, 1].mean())
        rho_mean = float(arr[:, 3].mean())
        rho_sd = float(arr[:, 3].std())
        vsp_mean = float(arr[:, 4].mean())
        vsp_sd = float(arr[:, 4].std())
        pe_mean = float(arr[:, 5].mean())
        lx_mean = float(arr[:, 6].mean())
        rows.append({
            "T_set_K": T,
            "T_set_C": round(T - 273.15, 2),
            "T_actual_K": round(t_mean, 3),
            "T_actual_C": round(t_mean - 273.15, 3),
            "Density_Mean_g_cm3": round(rho_mean, 6),
            "Density_SD_g_cm3": round(rho_sd, 6),
            "SpecVol_Mean_cm3_g": round(vsp_mean, 6),
            "SpecVol_SD_cm3_g": round(vsp_sd, 6),
            "PotEng_Mean_kcal_mol": round(pe_mean, 2),
            "Box_L_Mean_A": round(lx_mean, 4),
            "N_Samples": int(len(arr)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="Novel_PI_2", choices=list(CANDIDATES.keys()))
    ap.add_argument("--np", type=int, default=4, help="MPI ranks sharing 1 RTX 2070 GPU")
    ap.add_argument("--equil-ps", type=int, default=80)
    ap.add_argument("--prod-ps", type=int, default=120)
    ap.add_argument("--aggregate-only", action="store_true", help="Aggregate existing sample_T*.dat files without running LAMMPS")
    args = ap.parse_args()

    out_dir = get_candidate_dir(args.candidate)
    s4_dir = os.path.join(out_dir, "step4_equilibration")
    s5_dir = os.path.join(out_dir, "step5_cooling")
    os.makedirs(s5_dir, exist_ok=True)

    temps = list(range(1000, 200 - 1, -25))
    total_ns = len(temps) * (args.equil_ps + args.prod_ps) / 1000.0
    elapsed = 0.0

    if not args.aggregate_only:
        restart_in = os.path.join(s4_dir, "equil_1000K.restart")
        assert os.path.exists(restart_in), f"Missing Step 4 restart: {restart_in}"

        in_path, temps = write_cooling_input(
            restart_in, s5_dir,
            t_start=1000, t_end=200, dt_step=25,
            equil_ps=args.equil_ps, prod_ps=args.prod_ps,
        )
        log_path = os.path.join(s5_dir, "log.cooling_npt")
        print(f"[Step 5] Launching RTX 2070 GPU NPT Cooling for {args.candidate}: 1000 K -> 200 K ({len(temps)} plateaus, {total_ns:.2f} ns)...")

        t0 = time.time()
        cmd = [
            "mpirun", "-np", str(args.np),
            LMP_GPU_BIN,
            "-sf", "gpu", "-pk", "gpu", "1",
            "-in", in_path,
            "-log", log_path,
        ]
        proc = subprocess.run(cmd, cwd=s5_dir, capture_output=True, text=True)
        elapsed = time.time() - t0
        if proc.returncode != 0:
            print("STDOUT tail:\n", proc.stdout[-2500:])
            print("STDERR tail:\n", proc.stderr[-2500:])
            raise RuntimeError(f"LAMMPS cooling failed (rc={proc.returncode})")

    vt_df = aggregate_cooling_samples(s5_dir, temps)
    vt_csv = os.path.join(s5_dir, "cooling_vt_data.csv")
    vt_df.to_csv(vt_csv, index=False, encoding="utf-8-sig")

    rho_300 = float(vt_df.loc[vt_df["T_set_K"] == 300, "Density_Mean_g_cm3"].iloc[0])
    meta = {
        "candidate": args.candidate,
        "t_start_K": 1000,
        "t_end_K": 200,
        "dt_K": 25,
        "equil_ps_per_plateau": args.equil_ps,
        "prod_ps_per_plateau": args.prod_ps,
        "cooling_rate_K_per_ns": round(25.0 / ((args.equil_ps + args.prod_ps) / 1000.0), 2),
        "total_cooling_ns": round(total_ns, 3),
        "wall_time_seconds": round(elapsed, 1),
        "wall_time_minutes": round(elapsed / 60.0, 2),
        "density_300K_g_cm3": round(rho_300, 4),
    }
    with open(os.path.join(s5_dir, "step5_cooling_audit.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[Step 5 DONE] Elapsed={meta['wall_time_minutes']} min | 300 K Density = {rho_300:.4f} g/cm³ | Saved: {vt_csv}")


if __name__ == "__main__":
    main()
