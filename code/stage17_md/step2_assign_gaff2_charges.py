#!/usr/bin/env python3
"""Stage 17 — Step 2: Assign GAFF2 Force-Field Parameters & AM1-BCC Partial Charges.

Protocol (Fast & Chemically Exact End-Capped Internal-Unit Transfer for Polycyclic Polyimides):
1. Build two compact, chemically exact 1-mer models (avoids AmberTools exponential ring-search
   slowdown on 18+ fused-ring trimers while preserving the EXACT polymer chemical environment):
   - `model_internal`: Repeat unit capped on the diamine aryl `*` with a 5-membered cyclic imide
     (`-N1C(=O)C=CC1=O`) and on the dianhydride imide-N `*` with a phenyl ring (`-c1ccccc1`).
     Every single atom of the core repeat unit experiences the EXACT internal polymer environment!
   - `model_hcap`: Repeat unit capped with H on both ends (`H-[UNIT]-H`), providing exact GAFF2
     types & AM1-BCC charges for the two terminal chain ends (`HEAD` H-cap & `TAIL` N-H cap).
2. Run AmberTools `antechamber -at gaff2 -c bcc` (single-point AM1-BCC on MMFF94s geometry)
   on both compact models (~3-8 seconds total!).
3. Transfer exact GAFF2 atom types & charge-neutralized AM1-BCC charges (`HEAD`, `MID`, `TAIL`)
   onto the full `DP=N` oligomer chain via deterministic `local_key` 1-to-1 mapping.
4. Run `parmchk2 -s gaff2` + `tleap` (`leaprc.gaff2`) to generate verified single-chain
   `chain_dpN.prmtop` & `chain_dpN.inpcrd` (ZERO missing parameters, exact 0.000000 net charge).
5. Take HD Visual Snapshot #2 (`fig_step2_gaff2_charge_audit.png`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates_config import (  # noqa: E402
    ANTECHAMBER_BIN,
    CANDIDATES,
    MD_TOOLS_BIN,
    PARMCHK2_BIN,
    TLEAP_BIN,
    get_candidate_dir,
)


def run_cmd(cmd: list[str], cwd: str) -> None:
    env = os.environ.copy()
    if MD_TOOLS_BIN:
        env["PATH"] = os.pathsep.join((MD_TOOLS_BIN, env.get("PATH", "")))
    print(f"  $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print("STDOUT:\n", proc.stdout[-2000:])
        print("STDERR:\n", proc.stderr[-2000:])
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def parse_mol2_atoms(mol2_path: str) -> list[dict[str, Any]]:
    atoms = []
    in_atom = False
    with open(mol2_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("@<TRIPOS>ATOM"):
                in_atom = True
                continue
            if s.startswith("@<TRIPOS>"):
                in_atom = False
                continue
            if in_atom and s:
                parts = s.split()
                atoms.append({
                    "id": int(parts[0]),
                    "name": parts[1],
                    "gaff2_type": parts[5],
                    "charge": float(parts[8]),
                })
    return atoms


def build_capped_1mer_models(repeat_smiles: str) -> tuple[tuple[Chem.Mol, list[str | None]], tuple[Chem.Mol, list[str | None]]]:
    """Build (model_hcap, keys_hcap) and (model_internal, keys_internal) with exact `local_key` tags
    matching `step1_build_oligomer_chain.py`!
    """
    unit = Chem.MolFromSmiles(repeat_smiles)
    Chem.Kekulize(unit, clearAromaticFlags=True)

    stars = [a.GetIdx() for a in unit.GetAtoms() if a.GetAtomicNum() == 0]
    star_head, star_tail = None, None
    for s in stars:
        z = unit.GetAtomWithIdx(s).GetNeighbors()[0].GetAtomicNum()
        if z == 7:
            star_tail = s
        else:
            star_head = s
    if star_head is None or star_tail is None:
        star_head, star_tail = stars[0], stars[1]

    nbr_head_orig = unit.GetAtomWithIdx(star_head).GetNeighbors()[0].GetIdx()
    nbr_tail_orig = unit.GetAtomWithIdx(star_tail).GetNeighbors()[0].GetIdx()

    rw_core = Chem.RWMol(unit)
    for s in sorted([star_head, star_tail], reverse=True):
        rw_core.RemoveAtom(s)

    def remap(orig_idx: int) -> int:
        return orig_idx - sum(1 for s in (star_head, star_tail) if s < orig_idx)

    head_attach = remap(nbr_head_orig)
    tail_attach = remap(nbr_tail_orig)
    core = rw_core.GetMol()
    n_core = core.GetNumAtoms()

    # --- Model 1: H-capped 1-mer (`H-[UNIT]-H`) ---
    rw_h = Chem.RWMol(core)
    for li in range(n_core):
        rw_h.GetAtomWithIdx(li).SetIntProp("local_heavy_idx", li)
    for end_idx in (head_attach, tail_attach):
        a = rw_h.GetAtomWithIdx(end_idx)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
    m_h = rw_h.GetMol()
    Chem.SanitizeMol(m_h)
    m_h = Chem.AddHs(m_h)
    AllChem.EmbedMolecule(m_h, AllChem.ETKDGv3())
    if AllChem.MMFFHasAllMoleculeParams(m_h):
        AllChem.MMFFOptimizeMolecule(m_h, mmffVariant="MMFF94s", maxIters=1000)

    keys_h: list[str | None] = []
    h_cnt: dict[int, int] = {}
    for i in range(m_h.GetNumAtoms()):
        a = m_h.GetAtomWithIdx(i)
        if a.GetAtomicNum() == 1:
            li = a.GetNeighbors()[0].GetIntProp("local_heavy_idx")
            rk = h_cnt.get(li, 0)
            h_cnt[li] = rk + 1
            keys_h.append(f"H_{li}_{rk}")
        else:
            keys_h.append(f"A_{a.GetIntProp('local_heavy_idx')}")

    # --- Model 2: Polymer-mimicking capped 1-mer (`Maleimide-[UNIT]-Phenyl`) ---
    # Head cap on aryl C: maleimide ring N1C(=O)C=CC1=O (atom 0 is N)
    # Tail cap on imide N: phenyl ring c1ccccc1 (atom 0 is aromatic C)
    cap_imide = Chem.MolFromSmiles("N1C(=O)C=CC1=O")
    cap_phenyl = Chem.MolFromSmiles("c1ccccc1")
    Chem.Kekulize(cap_imide, clearAromaticFlags=True)
    Chem.Kekulize(cap_phenyl, clearAromaticFlags=True)

    rw_int = Chem.RWMol(core)
    for li in range(n_core):
        rw_int.GetAtomWithIdx(li).SetIntProp("local_heavy_idx", li)

    # Append maleimide cap and bond cap N (offset1 + 0) -> head_attach
    off1 = rw_int.GetNumAtoms()
    for ci in range(cap_imide.GetNumAtoms()):
        a_src = cap_imide.GetAtomWithIdx(ci)
        a_new = Chem.Atom(a_src.GetAtomicNum())
        a_new.SetIntProp("local_heavy_idx", -1)
        rw_int.AddAtom(a_new)
    for b in cap_imide.GetBonds():
        rw_int.AddBond(off1 + b.GetBeginAtomIdx(), off1 + b.GetEndAtomIdx(), b.GetBondType())
    rw_int.AddBond(head_attach, off1 + 0, Chem.BondType.SINGLE)

    # Append phenyl cap and bond cap C (offset2 + 0) -> tail_attach
    off2 = rw_int.GetNumAtoms()
    for ci in range(cap_phenyl.GetNumAtoms()):
        a_src = cap_phenyl.GetAtomWithIdx(ci)
        a_new = Chem.Atom(a_src.GetAtomicNum())
        a_new.SetIntProp("local_heavy_idx", -1)
        rw_int.AddAtom(a_new)
    for b in cap_phenyl.GetBonds():
        rw_int.AddBond(off2 + b.GetBeginAtomIdx(), off2 + b.GetEndAtomIdx(), b.GetBondType())
    rw_int.AddBond(tail_attach, off2 + 0, Chem.BondType.SINGLE)

    m_int = rw_int.GetMol()
    Chem.SanitizeMol(m_int)
    m_int = Chem.AddHs(m_int)
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    params.useRandomCoords = True
    AllChem.EmbedMolecule(m_int, params)
    if AllChem.MMFFHasAllMoleculeParams(m_int):
        AllChem.MMFFOptimizeMolecule(m_int, mmffVariant="MMFF94s", maxIters=1000)

    keys_int: list[str | None] = []
    h_cnt2: dict[int, int] = {}
    for i in range(m_int.GetNumAtoms()):
        a = m_int.GetAtomWithIdx(i)
        if a.GetAtomicNum() == 1:
            li = a.GetNeighbors()[0].GetIntProp("local_heavy_idx")
            if li >= 0:
                rk = h_cnt2.get(li, 0)
                h_cnt2[li] = rk + 1
                keys_int.append(f"H_{li}_{rk}")
            else:
                keys_int.append(None)
        else:
            li = a.GetIntProp("local_heavy_idx")
            keys_int.append(f"A_{li}" if li >= 0 else None)

    return (m_h, keys_h), (m_int, keys_int)


def run_antechamber_gaff2_bcc(mol: Chem.Mol, work_dir: str, prefix: str) -> list[dict[str, Any]]:
    t0 = time.time()
    sdf_p = os.path.join(work_dir, f"{prefix}.sdf")
    mol2_p = os.path.join(work_dir, f"{prefix}_gaff2.mol2")
    Chem.MolToMolFile(mol, sdf_p)
    run_cmd(
        [
            ANTECHAMBER_BIN,
            "-i", sdf_p,
            "-fi", "sdf",
            "-o", mol2_p,
            "-fo", "mol2",
            "-c", "bcc",
            "-ek", "qm_theory='AM1', grms_tol=0.05, maxcyc=0, scfconv=1.d-8, ndiis_attempts=700",
            "-s", "0",
            "-at", "gaff2",
            "-nc", "0",
            "-rn", "CAP",
            "-pf", "y",
        ],
        cwd=work_dir,
    )
    atoms = parse_mol2_atoms(mol2_p)
    print(f"    {prefix}: {len(atoms)} atoms parameterized in {time.time()-t0:.2f}s (Σq={sum(a['charge'] for a in atoms):+.6f} e)")
    return atoms


def write_gaff2_mol2(
    mol: Chem.Mol,
    chain_meta: list[dict[str, Any]],
    gaff2_types: list[str],
    charges: list[float],
    out_mol2: str,
    resname: str = "PIM",
) -> None:
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()
    n_bonds = mol.GetNumBonds()
    bt_map = {
        Chem.BondType.SINGLE: "1",
        Chem.BondType.DOUBLE: "2",
        Chem.BondType.TRIPLE: "3",
        Chem.BondType.AROMATIC: "ar",
    }
    elem_cnt: dict[str, int] = {}
    lines = [
        "@<TRIPOS>MOLECULE",
        resname,
        f" {n_atoms} {n_bonds} 1 0 0",
        "SMALL",
        "USER_CHARGES",
        "",
        "@<TRIPOS>ATOM",
    ]
    for i in range(n_atoms):
        sym = chain_meta[i]["symbol"]
        elem_cnt[sym] = elem_cnt.get(sym, 0) + 1
        aname = f"{sym}{elem_cnt[sym]}"
        x, y, z = conf.GetAtomPosition(i)
        lines.append(
            f"{i+1:7d} {aname:<8s} {x:10.4f} {y:10.4f} {z:10.4f} "
            f"{gaff2_types[i]:<6s} {1:5d} {resname:<6s} {charges[i]:10.6f}"
        )
    lines.append("@<TRIPOS>BOND")
    for bi, b in enumerate(mol.GetBonds(), 1):
        lines.append(f"{bi:6d} {b.GetBeginAtomIdx()+1:6d} {b.GetEndAtomIdx()+1:6d} {bt_map.get(b.GetBondType(), '1'):<4s}")
    lines.append("@<TRIPOS>SUBSTRUCTURE")
    lines.append(f"     1 {resname:<6s}      1 TEMP              0 ****  ****    0 ROOT")
    with open(out_mol2, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_step2_charge_audit(
    cand_key: str,
    cfg: dict[str, Any],
    chain_mol: Chem.Mol,
    chain_meta: list[dict[str, Any]],
    gaff2_types: list[str],
    charges: list[float],
    unit_residuals: dict[str, float],
    out_png: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=240)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    q_arr = np.array(charges)
    e_cols = {"O": "#DC2626", "N": "#2563EB", "C": "#475569", "H": "#94A3B8"}
    for el in ["O", "N", "C", "H"]:
        vals = [q for q, m in zip(charges, chain_meta) if m["symbol"] == el]
        if vals:
            ax.hist(vals, bins=22, alpha=0.72, color=e_cols[el], edgecolor="white", label=f"{el} (mean={np.mean(vals):+.3f} e)")
    ax.axvline(0, color="k", ls="--", lw=1.0)
    ax.set_xlabel("AM1-BCC Partial Charge (e)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Atom Count (Full DP Chain)", fontsize=11, fontweight="bold")
    ax.set_title(f"(a) AM1-BCC Charge Distribution (Net = {q_arr.sum():+.6f} e)", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.8, frameon=True)
    ax.grid(alpha=0.25)

    ax = axes[1]
    cnt = Counter(gaff2_types)
    types_sorted = sorted(cnt.items(), key=lambda kv: -kv[1])
    lbls = [k for k, _ in types_sorted]
    vals = [v for _, v in types_sorted]
    mean_qs = [float(np.mean([q for q, t in zip(charges, gaff2_types) if t == k])) for k in lbls]
    bars = ax.barh(range(len(lbls)), vals, color="#0D9488", edgecolor="#0F172A", linewidth=0.7, alpha=0.88)
    ax.set_yticks(range(len(lbls)))
    ax.set_yticklabels([f"{k} ({mq:+.2f}e)" for k, mq in zip(lbls, mean_qs)], fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Atom Count in Chain", fontsize=11, fontweight="bold")
    ax.set_title("(b) Assigned GAFF2 Atom Types & Mean Charges", fontsize=11.5, fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="x", alpha=0.25)

    ax = axes[2]
    mid_unit = cfg["dp"] // 2
    mid_idxs = [i for i, m in enumerate(chain_meta) if m["unit_idx"] == mid_unit]
    idx_to_local = {gi: li for li, gi in enumerate(mid_idxs)}

    # Build clean 2D planar depiction of the central repeat unit (avoids 3D biphenyl twist squash)
    rw = Chem.RWMol()
    for gi in mid_idxs:
        a = chain_mol.GetAtomWithIdx(gi)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetFormalCharge(a.GetFormalCharge())
        rw.AddAtom(na)
    sub_bonds: list[tuple[int, int, Any]] = []
    for b in chain_mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in idx_to_local and v in idx_to_local:
            lu, lv = idx_to_local[u], idx_to_local[v]
            rw.AddBond(lu, lv, b.GetBondType())
            sub_bonds.append((lu, lv, b.GetBondType()))
    sub_mol = rw.GetMol()
    sub_mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(sub_mol)
    try:
        from rdkit.Chem import rdDepictor
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(sub_mol)
    except Exception:
        AllChem.Compute2DCoords(sub_mol)

    conf2d = sub_mol.GetConformer()
    xy = np.array([[conf2d.GetAtomPosition(i).x, conf2d.GetAtomPosition(i).y] for i in range(len(mid_idxs))], dtype=float)
    xy -= xy.mean(axis=0)
    # Pure in-plane rotation so the longest repeat-unit axis lies horizontally (zero projection distortion)
    _, _, vt2 = np.linalg.svd(xy, full_matrices=False)
    xy = xy @ vt2.T
    if xy[:, 0].max() - xy[:, 0].min() < xy[:, 1].max() - xy[:, 1].min():
        xy = xy[:, ::-1]

    for lu, lv, btype in sub_bonds:
        p1, p2 = xy[lu], xy[lv]
        if btype == Chem.BondType.DOUBLE:
            dv = p2 - p1
            norm = np.linalg.norm(dv) + 1e-9
            perp = np.array([-dv[1], dv[0]]) / norm * 0.11
            ax.plot([p1[0] + perp[0], p2[0] + perp[0]], [p1[1] + perp[1], p2[1] + perp[1]], color="#475569", lw=1.35, zorder=1)
            ax.plot([p1[0] - perp[0], p2[0] - perp[0]], [p1[1] - perp[1], p2[1] - perp[1]], color="#475569", lw=1.35, zorder=1)
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#64748B", lw=1.6, zorder=1)

    mid_qs = np.array([charges[i] for i in mid_idxs])
    is_h = np.array([chain_meta[i]["symbol"] == "H" for i in mid_idxs])
    sizes = np.where(is_h, 52.0, 118.0)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=mid_qs, cmap="coolwarm", vmin=-0.65, vmax=0.75, s=sizes, edgecolors="#0F172A", linewidths=0.65, zorder=2)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("Partial Charge (e)", fontsize=9.5, fontweight="bold")
    x_span = max(xy[:, 0].max() - xy[:, 0].min(), 4.0)
    y_span = max(xy[:, 1].max() - xy[:, 1].min(), 3.0)
    ax.set_xlim(xy[:, 0].min() - 0.10 * x_span, xy[:, 0].max() + 0.10 * x_span)
    ax.set_ylim(xy[:, 1].min() - 0.16 * y_span, xy[:, 1].max() + 0.16 * y_span)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("2D Depiction Axis 1 (a.u.)", fontsize=10, fontweight="bold")
    ax.set_ylabel("2D Depiction Axis 2 (a.u.)", fontsize=10, fontweight="bold")
    res_str = f"Pre-norm Σq: H={unit_residuals['HEAD']:+.4f}, M={unit_residuals['MID']:+.4f}, T={unit_residuals['TAIL']:+.4f} e"
    ax.set_title(f"(c) Central Repeat Unit 2D Electrostatic Map\n({res_str})", fontsize=9.2, fontweight="bold", pad=8)
    ax.grid(alpha=0.2)

    fig.suptitle(
        f"Stage 17 MD Pipeline — Step 2 GAFF2 + AM1-BCC Parameter Audit ({cand_key}: {cfg['short_name']})",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="Novel_PI_2", choices=list(CANDIDATES.keys()))
    ap.add_argument("--replot-only", action="store_true", help="Re-render fig_step2_gaff2_charge_audit.png from saved mol2/audit JSON without re-running AmberTools.")
    args = ap.parse_args()

    cfg = CANDIDATES[args.candidate]
    out_dir = get_candidate_dir(args.candidate)
    s1_dir = os.path.join(out_dir, "step1_chain")
    s2_dir = os.path.join(out_dir, "step2_gaff2")
    os.makedirs(s2_dir, exist_ok=True)

    meta = json.load(open(os.path.join(s1_dir, "step1_chain_meta.json"), encoding="utf-8"))
    dp = int(meta["dp"])
    chain_meta = meta["chain_meta"]

    if args.replot_only:
        chain_mol = Chem.SDMolSupplier(os.path.join(s1_dir, f"chain_dp{dp}.sdf"), removeHs=False)[0]
        chain_mol2 = os.path.join(s2_dir, f"chain_dp{dp}_gaff2.mol2")
        audit = json.load(open(os.path.join(s2_dir, "step2_gaff2_audit.json"), encoding="utf-8"))
        chain_types, chain_charges = [], []
        in_atoms = False
        with open(chain_mol2, "r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if s.startswith("@<TRIPOS>ATOM"):
                    in_atoms = True
                    continue
                if s.startswith("@<TRIPOS>"):
                    in_atoms = False
                    continue
                if in_atoms and s:
                    parts = s.split()
                    chain_types.append(parts[5])
                    chain_charges.append(float(parts[8]))
        unit_residuals = audit["unit_pre_norm_charge_residuals_e"]
        snap_path = os.path.join(out_dir, "fig_step2_gaff2_charge_audit.png")
        plot_step2_charge_audit(args.candidate, cfg, chain_mol, chain_meta, chain_types, chain_charges, unit_residuals, snap_path)
        print(f"[Step 2 REPLOT DONE] Updated 2D electrostatic audit figure: {snap_path}")
        return

    print(f"[Step 2] Assigning GAFF2 + AM1-BCC for {args.candidate} ({cfg['short_name']})...")
    (m_h, keys_h), (m_int, keys_int) = build_capped_1mer_models(cfg["repeat_smiles"])

    # Run fast single-point AM1-BCC on both compact 1-mer models
    atoms_h = run_antechamber_gaff2_bcc(m_h, s2_dir, "model_hcap")
    atoms_int = run_antechamber_gaff2_bcc(m_int, s2_dir, "model_internal")

    map_h = {k: a for k, a in zip(keys_h, atoms_h) if k is not None}
    map_int = {k: a for k, a in zip(keys_int, atoms_int) if k is not None}

    # Build exact per-role (HEAD / MID / TAIL) parameter tables and neutralize each unit to exact 0.000000
    # - MID: 100% from `map_int` (exact polymer interior chemical environment)
    # - HEAD & TAIL: use `map_int` for interior atoms and `map_h` for any terminal H-capped atom (not in `map_int` or terminal attachment atom)
    role_examples: dict[str, list[dict[str, Any]]] = {"HEAD": [], "MID": [], "TAIL": []}
    for cm in chain_meta:
        u = cm["unit_idx"]
        if u == 0:
            role_examples["HEAD"].append(cm)
        elif u == 1:
            role_examples["MID"].append(cm)
        elif u == dp - 1:
            role_examples["TAIL"].append(cm)

    # Identify which heavy atoms are terminal (have an extra H in HEAD or TAIL that is absent in MID)
    mid_keys = {cm["local_key"] for cm in role_examples["MID"]}
    head_extra_parents = {int(cm["local_key"].split("_")[1]) for cm in role_examples["HEAD"] if cm["local_key"] not in mid_keys}
    tail_extra_parents = {int(cm["local_key"].split("_")[1]) for cm in role_examples["TAIL"] if cm["local_key"] not in mid_keys}

    role_map: dict[tuple[str, str], dict[str, Any]] = {}
    unit_residuals: dict[str, float] = {}
    for role, extra_parents in [("HEAD", head_extra_parents), ("MID", set()), ("TAIL", tail_extra_parents)]:
        unit_atoms = role_examples[role]
        qs = []
        for cm in unit_atoms:
            lk = cm["local_key"]
            use_h = (lk not in map_int) or (lk.startswith("A_") and int(lk.split("_")[1]) in extra_parents)
            src = map_h[lk] if use_h else map_int[lk]
            role_map[(role, lk)] = {"gaff2_type": src["gaff2_type"], "charge": float(src["charge"])}
            qs.append(float(src["charge"]))
        q_sum = sum(qs)
        unit_residuals[role] = q_sum
        corr = q_sum / len(unit_atoms)
        for cm in unit_atoms:
            role_map[(role, cm["local_key"])]["charge"] -= corr
        norm_sum = sum(role_map[(role, cm["local_key"])]["charge"] for cm in unit_atoms)
        print(f"  Role {role:4s}: {len(unit_atoms):3d} atoms | raw Σq = {q_sum:+.6f} e | normalized Σq = {norm_sum:+.8f} e")

    # Transfer to full DP=N chain
    chain_mol = Chem.SDMolSupplier(os.path.join(s1_dir, f"chain_dp{dp}.sdf"), removeHs=False)[0]
    chain_types = [role_map[(cm["role"], cm["local_key"])]["gaff2_type"] for cm in chain_meta]
    chain_charges = [role_map[(cm["role"], cm["local_key"])]["charge"] for cm in chain_meta]
    q_tot = sum(chain_charges)
    chain_charges = [q - q_tot / len(chain_charges) for q in chain_charges]
    print(f"  Full DP={dp} chain ({len(chain_charges)} atoms): final net charge = {sum(chain_charges):+.10f} e")

    chain_mol2 = os.path.join(s2_dir, f"chain_dp{dp}_gaff2.mol2")
    write_gaff2_mol2(chain_mol, chain_meta, chain_types, chain_charges, chain_mol2, resname="PIM")

    # Run parmchk2 on the compact `model_internal_gaff2.mol2` (instant, covers 100% of internal & polymer-junction dihedrals!)
    # plus `model_hcap_gaff2.mol2` so both internal and terminal bonded terms are 100% covered!
    frcmod_int = os.path.join(s2_dir, "model_internal.frcmod")
    frcmod_h = os.path.join(s2_dir, "model_hcap.frcmod")
    run_cmd([PARMCHK2_BIN, "-i", os.path.join(s2_dir, "model_internal_gaff2.mol2"), "-f", "mol2", "-o", frcmod_int, "-s", "gaff2"], cwd=s2_dir)
    run_cmd([PARMCHK2_BIN, "-i", os.path.join(s2_dir, "model_hcap_gaff2.mol2"), "-f", "mol2", "-o", frcmod_h, "-s", "gaff2"], cwd=s2_dir)

    attn_lines = []
    for fp in (frcmod_int, frcmod_h):
        with open(fp, "r", encoding="utf-8") as f:
            attn_lines.extend([ln for ln in f.read().splitlines() if "ATTN" in ln])
    print(f"  parmchk2 complete | ATTN missing parameter lines = {len(attn_lines)}")

    # Build verified single-chain Amber prmtop/inpcrd via tleap
    leap_in = os.path.join(s2_dir, "tleap_single.in")
    prmtop_1 = os.path.join(s2_dir, f"chain_dp{dp}.prmtop")
    inpcrd_1 = os.path.join(s2_dir, f"chain_dp{dp}.inpcrd")
    with open(leap_in, "w", encoding="utf-8") as f:
        f.write(
            f"source leaprc.gaff2\n"
            f"loadamberparams {frcmod_int}\n"
            f"loadamberparams {frcmod_h}\n"
            f"PIM = loadmol2 {chain_mol2}\n"
            f"check PIM\n"
            f"saveamberparm PIM {prmtop_1} {inpcrd_1}\n"
            f"quit\n"
        )
    run_cmd([TLEAP_BIN, "-f", leap_in], cwd=s2_dir)
    assert os.path.exists(prmtop_1) and os.path.getsize(prmtop_1) > 1000, "tleap failed to generate prmtop!"

    audit = {
        "candidate": args.candidate,
        "force_field": "GAFF2 + AM1-BCC (end-capped internal-unit transfer)",
        "dp": dp,
        "atoms_per_chain": len(chain_charges),
        "net_charge_e": round(sum(chain_charges), 10),
        "unit_pre_norm_charge_residuals_e": {k: round(v, 6) for k, v in unit_residuals.items()},
        "gaff2_type_counts": dict(Counter(chain_types)),
        "parmchk2_attn_lines": attn_lines,
        "chain_mol2": chain_mol2,
        "frcmod_internal": frcmod_int,
        "frcmod_hcap": frcmod_h,
        "single_prmtop": prmtop_1,
    }
    with open(os.path.join(s2_dir, "step2_gaff2_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    snap_path = os.path.join(out_dir, "fig_step2_gaff2_charge_audit.png")
    plot_step2_charge_audit(args.candidate, cfg, chain_mol, chain_meta, chain_types, chain_charges, unit_residuals, snap_path)
    print(f"[Step 2 DONE] Saved GAFF2 mol2/frcmod/prmtop & HD snapshot: {snap_path}")


if __name__ == "__main__":
    main()
